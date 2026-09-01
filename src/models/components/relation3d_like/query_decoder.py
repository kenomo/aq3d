import torch
import torch.nn.functional as F
import torch.nn as nn
from functools import partial
from torch_scatter import scatter_mean

from src.models.components.maft_like.modules import MLP
from src.models.components.relation3d_like.modules import SelfAttentionLayer, CrossAttentionLayer
from src.models.components.modules import FFN, AbsolutePositionalEncoder


class QueryDecoder(nn.Module):

    def __init__(
        self,
        num_layer=6,
        num_query=100,
        num_query_ratio=0.6,
        num_class=18,
        in_channel=32,
        d_model=256,
        
        query_init="zero",
        
        refinement_cross_attention_bug=False,
        refinement_cross_attention_layer_indices=[1, 3, 5],
        
        cross_attention_layer=partial(CrossAttentionLayer),
        self_attention_layer=partial(SelfAttentionLayer),
        ffn_layer=partial(FFN),
        pos_encoder=partial(AbsolutePositionalEncoder),
        activation_fn=nn.ReLU,
    ):
        super().__init__()
        
        self.num_layer = num_layer
        self.num_query = num_query
        self.num_query_ratio = num_query_ratio
        self.d_model = d_model
        
        assert query_init in ["zero", "learned"], "Unknown query initialization"
        
        # input projections
        self.feat_proj = nn.Sequential(nn.Linear(in_channel, d_model), nn.LayerNorm(d_model), activation_fn())
        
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
            self.cross_attn_layers.append(cross_attention_layer(d_model=d_model, rel_pos_dim=3))
        
        self.refinement_cross_attention_bug = refinement_cross_attention_bug
        self.refinement_cross_attention_layer_indices = refinement_cross_attention_layer_indices
        self.refinement_cross_attn_layers = nn.ModuleList([])
        self.refinement_ffn_layers = nn.ModuleList([])
        if self.refinement_cross_attention_bug:
            # bug in original code -> one layers_cross is shared accross all layers
            self.refinement_cross_attn_layers.append(cross_attention_layer(d_model=d_model, rel_pos_dim=3))
            self.refinement_ffn_layers.append(ffn_layer(d_model=d_model))
        else:
            for _ in refinement_cross_attention_layer_indices:
                self.refinement_cross_attn_layers.append(cross_attention_layer(d_model=d_model, rel_pos_dim=3))
                self.refinement_ffn_layers.append(ffn_layer(d_model=d_model))
        
        # pos encodings
        self.pos_encoder_kv = pos_encoder(out_channel=d_model)
        self.pos_encoder_query_pos = pos_encoder(out_channel=d_model)
        self.pos_encoder_proj = MLP(input_dim=d_model, hidden_dim=d_model, output_dim=d_model, num_layers=2)
                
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
            if "out_cls" in n or "out_score" in n or "out_center" in n or "feat_proj" in n or "query_pos.weight" in n:
                continue
            if "rel_pos_q_table" in n or "rel_pos_k_table" in n or "rel_pos_v_table" in n:
                nn.init.xavier_uniform_(p, gain=1.1)
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.constant_(self.query_pos_delta_head.layers[-1].weight.data, 0)
        nn.init.constant_(self.query_pos_delta_head.layers[-1].bias.data, 0)
        nn.init.constant_(self.out_center[-1].weight.data, 0)
        nn.init.constant_(self.out_center[-1].bias.data, 0)

    def get_mask(self, query, mask_feats, batch_offsets):
        pred_masks = []
        for i in range(len(batch_offsets) - 1):
            start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
            mask_feat = mask_feats[start_id:end_id]
            pred_mask = torch.einsum('nd,md->nm', query[i], mask_feat)
            pred_masks.append(pred_mask)

        return pred_masks

    def prediction_head(self, query, query_pos, mask_feats, batch_offsets, scene_ranges_max, scene_ranges_min):
        pred_masks = self.get_mask(query, mask_feats, batch_offsets)
        pred_labels = self.out_cls(query)
        pred_scores = self.out_score(query)
        pred_spatials = self.out_center(query)
        
        pred_spatials = query_pos * (scene_ranges_max - scene_ranges_min) + scene_ranges_min + pred_spatials
        
        return pred_labels, pred_scores, pred_masks, pred_spatials

    def forward(self, x, batch):
        
        #
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
        else:
            dtype = x.dtype
        device = x.device
        
        #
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
    
        # input projections
        inst_feats = self.feat_proj(x)
        
        ##
        max_len = batch["superpoint_len"].max()
        device = inst_feats.device
        
        # key padding mask
        key_padding_mask = torch.ones(B, max_len, dtype=torch.bool, device=device)
        for i in range(B):
            key_padding_mask[i, :batch["superpoint_len"][i]] = False
        
        # batched key, value, pos, etc.
        kv_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=dtype)
        kv_pos_embedd_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=dtype)
        kv_pos_xyz_batched = torch.zeros(B, max_len, 3, device=device, dtype=dtype)
        scene_ranges_min = []
        scene_ranges_max = []
        for b in range(B):
            start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
            kv_batched[b, :end_id - start_id] = inst_feats[start_id:end_id]
            kv_pos_embedd_batched[b, :end_id - start_id] = kv_pos_embedd[start_id:end_id]
            kv_pos_xyz_batched[b, :end_id - start_id] = kv_pos_xyz[start_id:end_id]
            scene_ranges_min.append(kv_pos_xyz[start_id:end_id].min(0).values)
            scene_ranges_max.append(kv_pos_xyz[start_id:end_id].max(0).values)
        scene_ranges_min = torch.stack(scene_ranges_min, dim=0).unsqueeze(0).permute(1, 0, 2)
        scene_ranges_max = torch.stack(scene_ranges_max, dim=0).unsqueeze(0).permute(1, 0, 2)

        ##
        pred_masks = None
        query_pos_norm_i = [None, query_pos_norm]
        query_norm_i = [None]
        feats_batched_i = [kv_batched]
        
        ##        
        for layer_i in range(self.num_layer):
            
            # get query pos in xyz
            # attention geometry uses detached version (except for first layer)
            query_pos_xyz = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min
            
            # embedd query pos
            query_pos_norm_embedd = self.pos_encoder_query_pos(query_pos_norm, normalize=False)
            query_pos_norm_embedd_proj = self.pos_encoder_proj(query_pos_norm_embedd)
            
            query = self.self_attn_layers[layer_i](
                q_c=query, q_p=query_pos_norm_embedd_proj,
                q_coords=query_pos_xyz, spp_coords=kv_pos_xyz_batched,
                pred_masks=pred_masks,
                B=B, batch_offsets=batch_offsets, batch=batch,
            )
            
            tmp = None
            if layer_i == 0:
                tmp = self.query_pos_extra_layer(query_pos_norm_embedd_proj)
                
            query = self.cross_attn_layers[layer_i](
                q_c=query, q_p=query_pos_norm_embedd,
                k_c=kv_batched, k_p=kv_pos_embedd_batched,
                v=kv_batched,
                key_padding_mask=key_padding_mask,
                q_coords=query_pos_xyz, kv_coords=kv_pos_xyz_batched,
                pred_masks=pred_masks,
                B=B, batch_offsets=batch_offsets, batch=batch,
                use_attn_mask=layer_i > 0,
                is_first_layer=layer_i == 0,
                extra_ultra_add=tmp,
            )
            
            query = self.ffn_layers[layer_i](query)
            
            if layer_i in self.refinement_cross_attention_layer_indices:
                if self.refinement_cross_attention_bug:
                # [0] reference implementation has a bug
                    refinement_cross_attn_layer_i = 0
                else:
                    refinement_cross_attn_layer_i = self.refinement_cross_attention_layer_indices.index(layer_i)
                kv_batched = self.refinement_cross_attn_layers[refinement_cross_attn_layer_i](
                    q_c=kv_batched, q_p=kv_pos_embedd_batched,
                    k_c=query, k_p=query_pos_norm_embedd,
                    v=query,
                    key_padding_mask=None,
                    q_coords=kv_pos_xyz_batched, kv_coords=query_pos_xyz,
                    use_attn_mask=False, pred_masks=None, 
                    B=B, batch_offsets=batch_offsets, batch=batch,
                )
                # [0] reference implementation has a bug
                kv_batched = self.refinement_ffn_layers[refinement_cross_attn_layer_i](kv_batched)
            feats_batched_i.append(kv_batched)
            
            query_norm = self.out_norm(query)
            
            if layer_i < self.num_layer - 1:
                
                if layer_i in self.refinement_cross_attention_layer_indices:
                    mask_feats = []
                    for b in range(B):
                        mask_feat = kv_batched[b, :batch["superpoint_len"][b]]
                        mask_feats.append(mask_feat)
                    mask_feats = torch.cat(mask_feats, dim=0)
                
                # pred masks
                pred_masks = self.get_mask(query_norm, mask_feats, batch_offsets)
                
                # update query pos
                query_pos_delta = self.query_pos_delta_head(query_norm)
                new_query_pos = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min + query_pos_delta
                new_query_pos_norm = (new_query_pos - scene_ranges_min) / (scene_ranges_max - scene_ranges_min)
                
                query_pos_norm_i.append(new_query_pos_norm)
                # for next layer
                query_pos_norm = new_query_pos_norm.detach()
            
            query_norm_i.append(query_norm)
        
        #
        layers_pred_labels = []
        layers_pred_masks = []
        layers_pred_scores = []
        layers_pred_spatials = []
        layers_pred_feats = []
        
        for layer_i, (feats_batched, query_norm, query_pos_norm) in enumerate(zip(feats_batched_i, query_norm_i, query_pos_norm_i)):
            
            if not self.training and layer_i < self.num_layer - 1:
                continue
            
            feats = []
            for b in range(B):
                feat = feats_batched[b, :batch["superpoint_len"][b]]
                feats.append(feat)
            feats = torch.cat(feats, dim=0)
            
            if layer_i == 0:
                layers_pred_feats.append(feats)
                layers_pred_labels.append(None)
                layers_pred_scores.append(None)
                layers_pred_masks.append(None)
                layers_pred_spatials.append(None)
                continue
            
            pred_labels, pred_scores, pred_masks, pred_spatials = self.prediction_head(
                query_norm, query_pos_norm, 
                feats, 
                batch_offsets, scene_ranges_max, scene_ranges_min
            )
            
            layers_pred_feats.append(feats)
            layers_pred_labels.append(pred_labels)
            layers_pred_scores.append(pred_scores)
            layers_pred_masks.append(pred_masks)
            layers_pred_spatials.append(pred_spatials)

        # collect
        return {
            'labels': layers_pred_labels[-1],
            'scores': layers_pred_scores[-1],
            'masks': layers_pred_masks[-1],
            'spatials': layers_pred_spatials[-1],
            'feats': layers_pred_feats[-1],
            'aux_outputs': [{
                'labels': a,
                'scores': b,
                'masks': c,
                'spatials': d,
                'feats': e,
            } for a, b, c, d, e in zip(
                layers_pred_labels[:-1],
                layers_pred_scores[:-1],
                layers_pred_masks[:-1],
                layers_pred_spatials[:-1],
                layers_pred_feats[:-1],
            )],
        }