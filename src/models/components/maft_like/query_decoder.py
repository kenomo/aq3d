import torch
import torch.nn.functional as F
import torch.nn as nn
from functools import partial
from torch_scatter import scatter_mean

from src.models.components.maft_like.modules import MLP, CrossAttentionLayer, SelfAttentionLayer
from src.models.components.modules import FFN, AbsolutePositionalEncoder


class QueryDecoder(nn.Module):

    def __init__(
        self,
        num_layer=6,
        num_query=100,
        num_class=18,
        in_channel=32,
        d_model=256,
        query_init="zero",
        cross_attention_layer=partial(CrossAttentionLayer),
        self_attention_layer=partial(SelfAttentionLayer),
        ffn_layer=partial(FFN),
        pos_encoder=partial(AbsolutePositionalEncoder),
        activation_fn=nn.ReLU,
    ):
        super().__init__()
        
        self.num_layer = num_layer
        self.num_query = num_query
        self.d_model = d_model
        
        assert query_init in ["zero", "learned"], "Unknown query initialization"
        
        # input projections
        self.feat_proj = nn.Sequential(nn.Linear(in_channel, d_model), nn.LayerNorm(d_model), activation_fn())
        self.mask_proj = nn.Sequential(nn.Linear(in_channel, d_model), activation_fn(), nn.Linear(d_model, d_model))
        
        # queries
        self.query_init = query_init
        if query_init == "learned":
            self.query = nn.Embedding(num_query, d_model)
        self.query_pos = nn.Embedding(num_query, 3)
        
        # layers
        self.cross_attn_layers = nn.ModuleList([])
        self.self_attn_layers = nn.ModuleList([])
        self.ffn_layers = nn.ModuleList([])
        
        for _ in range(num_layer):
            self.self_attn_layers.append(self_attention_layer(d_model=d_model))
            self.ffn_layers.append(ffn_layer(d_model=d_model))
            self.cross_attn_layers.append(cross_attention_layer(d_model=d_model))
        
        self.pos_encoder_kv = pos_encoder(out_channel=d_model)
        self.pos_encoder_query_pos = pos_encoder(out_channel=d_model)
        self.pos_encoding_proj = MLP(input_dim=d_model, hidden_dim=d_model, output_dim=d_model, num_layers=2)
        
        self.query_pos_delta_head = MLP(input_dim=d_model, hidden_dim=d_model, output_dim=3, num_layers=3)
        self.query_pos_extra_layer = nn.Linear(d_model, d_model)
        
        # out projections
        self.out_norm = nn.LayerNorm(d_model)
        self.out_cls = nn.Sequential(nn.Linear(d_model, d_model), activation_fn(), nn.Linear(d_model, num_class + 1))
        self.out_score = nn.Sequential(nn.Linear(d_model, d_model), activation_fn(), nn.Linear(d_model, 1))
        self.out_center = nn.Sequential(nn.Linear(d_model, d_model), activation_fn(), nn.Linear(d_model, 3))
        
        #
        self._reset_parameters()
    
    def _reset_parameters(self):
        for n, p in self.named_parameters():
            if "ffn_layers" in n or "rel_pos_q_table" in n or "rel_pos_k_table" in n or "rel_pos_v_table" in n:
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        nn.init.constant_(self.out_center[-1].weight.data, 0)
        nn.init.constant_(self.out_center[-1].bias.data, 0)
        nn.init.constant_(self.query_pos_delta_head.layers[-1].weight.data, 0)
        nn.init.constant_(self.query_pos_delta_head.layers[-1].bias.data, 0)

    def get_mask(self, query, mask_feats, batch_offsets):
        pred_masks = []
        for i in range(len(batch_offsets) - 1):
            start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
            mask_feat = mask_feats[start_id:end_id]
            pred_mask = torch.einsum('nd,md->nm', query[i], mask_feat)
            pred_masks.append(pred_mask)

        return pred_masks

    def prediction_head(self, query, query_pos, mask_feats, batch_offsets, scene_ranges):
        pred_labels = self.out_cls(query)
        pred_scores = self.out_score(query)
        pred_spatials = self.out_center(query)
        
        pred_masks = self.get_mask(query, mask_feats, batch_offsets)
        
        for i, scene_range in enumerate(scene_ranges):
            min_xyz_i, max_xyz_i = scene_range
            pred_spatials[i] = query_pos[i] * (max_xyz_i - min_xyz_i) + min_xyz_i + pred_spatials[i]
        
        return pred_labels, pred_scores, pred_spatials, pred_masks

    def forward(self, x, batch):
        
        prediction_labels = []
        prediction_masks = []
        prediction_scores = []
        prediction_spatials = []
        
        batch_offsets = F.pad(batch["batched_superpoint_offset"], (1, 0))
        B = len(batch_offsets) - 1
        
        # positions
        coord_batch_key = next((k for k in batch.keys() if "coord_full" in k), None)
        kv_pos_xyz = scatter_mean(batch[coord_batch_key], batch["batched_superpoint"], dim=0)
        kv_pos_embedd = self.pos_encoder_kv(kv_pos_xyz, batch_offsets, normalize=True)
        
        # queries
        if self.query_init == "zero":
            query = torch.zeros(B, self.num_query, self.d_model, device=x.device, dtype=x.dtype)
        else:
            query = self.query.weight.unsqueeze(0).repeat(B, 1, 1) # (b, n, d_model)
        query_pos = self.query_pos.weight.unsqueeze(0).repeat(B, 1, 1) # (b, n, 3)
        # initial normalized query pos
        query_pos_norm = query_pos.sigmoid()
    
        # project instances
        inst_feats = self.feat_proj(x)
        mask_feats = self.mask_proj(x)
                    
        ##
        max_len = batch["superpoint_len"].max()
        device = inst_feats.device
        
        # key padding mask
        key_padding_mask = torch.ones(B, max_len, dtype=torch.bool, device=device)
        for i in range(B):
            key_padding_mask[i, :batch["superpoint_len"][i]] = False
        
        # batched key, value, pos
        kv_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=inst_feats.dtype)
        kv_pos_embedd_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=query.dtype)
        kv_pos_xyz_batched = torch.zeros(B, max_len, 3, device=device, dtype=query.dtype)
        scene_ranges = []
        scene_ranges_min = []
        scene_ranges_max = []
        for i in range(B):
            start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
            kv_batched[i, :end_id - start_id] = inst_feats[start_id:end_id]
            kv_pos_embedd_batched[i, :end_id - start_id] = kv_pos_embedd[start_id:end_id]
            kv_pos_xyz_batched[i, :end_id - start_id] = kv_pos_xyz[start_id:end_id]
            
            scene_ranges.append([
                kv_pos_xyz[start_id:end_id].min(0).values,
                kv_pos_xyz[start_id:end_id].max(0).values
            ])
            scene_ranges_min.append(kv_pos_xyz[start_id:end_id].min(0).values)
            scene_ranges_max.append(kv_pos_xyz[start_id:end_id].max(0).values)
        scene_ranges_min = torch.stack(scene_ranges_min, dim=0).unsqueeze(0).permute(1, 0, 2)
        scene_ranges_max = torch.stack(scene_ranges_max, dim=0).unsqueeze(0).permute(1, 0, 2)
                    
        ##
        pred_masks = None
        query_pos_norms = [query_pos_norm]
        intermediates = []
        
        ##        
        for i in range(self.num_layer):
            pass
                        
            # get query pos in xyz
            # attention geometry uses detached version (except for first layer)
            query_pos_xyz = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min
            
            # embedd query pos
            query_pos_norm_embedd = self.pos_encoder_query_pos(query_pos_norm, normalize=False)
            query_pos_norm_embedd_proj = self.pos_encoding_proj(query_pos_norm_embedd)
            
            query = self.self_attn_layers[i](
                q_c=query, q_p=query_pos_norm_embedd_proj  
            )
            
            tmp = None
            if i == 0:
                tmp = self.query_pos_extra_layer(query_pos_norm_embedd_proj)
            
            query = self.cross_attn_layers[i](
                q_c=query, q_p=query_pos_norm_embedd,
                k_c=kv_batched, k_p=kv_pos_embedd_batched,
                v=kv_batched,
                key_padding_mask=key_padding_mask,
                q_coords=query_pos_xyz, kv_coords=kv_pos_xyz_batched,
                pred_masks=pred_masks,
                B=B, batch_offsets=batch_offsets, batch=batch,
                use_attn_mask=i > 0,
                is_first_layer=i==0,
                extra_ultra_add=tmp,
            )
            
            query = self.ffn_layers[i](query)
            query_norm = self.out_norm(query)
            
            if i < self.num_layer - 1:
                # pred masks
                pred_masks = self.get_mask(query_norm, mask_feats, batch_offsets)
                
                # update query pos
                query_pos_delta = self.query_pos_delta_head(query_norm)
                new_query_pos = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min + query_pos_delta
                new_query_pos_norm = (new_query_pos - scene_ranges_min) / (scene_ranges_max - scene_ranges_min)
                
                query_pos_norms.append(new_query_pos_norm)
                # for next layer
                query_pos_norm = new_query_pos_norm.detach()
                
            intermediates.append(query_norm)
        
        for layer_i, (query_norm, query_pos_norm) in enumerate(zip(intermediates, query_pos_norms)):
            if not self.training and layer_i < self.num_layer - 1:
                continue
            pred_labels, pred_scores, pred_spatials, pred_masks = self.prediction_head(
                query_norm, query_pos_norm, 
                mask_feats, batch_offsets, scene_ranges
            )
            prediction_labels.append(pred_labels)
            prediction_scores.append(pred_scores)
            prediction_masks.append(pred_masks)
            prediction_spatials.append(pred_spatials)
            
        # collect
        return {
            'labels': pred_labels,
            'masks': pred_masks,
            'scores': pred_scores,
            'spatials': pred_spatials,
            'aux_outputs': [{
                'labels': a,
                'masks': b,
                'scores': c,
                'spatials': d,
            } for a, b, c, d in zip(
                prediction_labels[:-1],
                prediction_masks[:-1],
                prediction_scores[:-1],
                prediction_spatials[:-1],
            )],
        }