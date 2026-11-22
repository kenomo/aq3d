from pathlib import Path

import torch
import torch.nn.functional as F
import torch.nn as nn
from functools import partial
from torch_scatter import scatter_mean, scatter_max
from torch_geometric.nn.pool import fps
from pointcept.datasets.transform import GridSample
import numpy as np
from lightning.pytorch.utilities.rank_zero import rank_zero_warn

from src.models.components.modules import CosineClassifier    


class QueryDecoder(nn.Module):

    def __init__(
        self,
        num_layer=6,
        
        num_query=100,
        num_query_ratio=0.6,
        max_query=True,
        val_max_query=False,
        
        num_class=18,
        in_channel=32,
        d_model=256,
        
        dropout_head=0.0,
        dropout_layer=0.0,
        
        query_init="feat",
        query_pos_init="adaptive",
        
        classifier=partial(nn.Linear),
        
        refinement_cross_attention=True,
        refinement_cross_attention_layer_indices=[1, 3, 5],
        refinement_cross_attention_layer=None,
        
        detach_query_pos=True,
        
        cross_attention_layer=None,
        self_attention_layer=None,
        ffn_layer=None,
        abs_pos_encoder=None,
        activation_fn=nn.ReLU,
    ):
        super().__init__()
        
        self.num_layer = num_layer
        self.d_model = d_model
        
        self.num_query = num_query
        self.num_query_ratio = num_query_ratio
        self.max_query = max_query
        self.val_max_query = val_max_query
        
        self.dropout_layer = torch.linspace(0, dropout_layer, num_layer).tolist()[::-1]
        
        self.refinement_cross_attention = refinement_cross_attention
        self.detach_query_pos = detach_query_pos
        
        assert query_init in ["zero", "feat"], "Unknown query initialization"
        assert query_pos_init in ["fps", "adaptive"], "Unknown query pos initialization"
        
        if query_init == "feat":
            self.query_feat_proj = nn.Sequential(nn.Linear(in_channel, d_model), nn.LayerNorm(d_model), activation_fn())
                
        # input projections
        self.feat_proj = nn.Sequential(nn.Linear(in_channel, d_model), nn.LayerNorm(d_model), activation_fn())
        self.mask_proj = nn.Sequential(nn.Linear(in_channel, d_model), activation_fn(), nn.Linear(d_model, d_model))
        
        # queries
        self.query_init = query_init
        self.query_pos_init = query_pos_init
        
        # layers
        self.cross_attn_layers = nn.ModuleList([])
        self.self_attn_layers = nn.ModuleList([])
        self.ffn_layers = nn.ModuleList([])
        
        for _ in range(num_layer):
            self.self_attn_layers.append(self_attention_layer(d_model=d_model))
            self.cross_attn_layers.append(cross_attention_layer(d_model=d_model))
            self.ffn_layers.append(ffn_layer(d_model=d_model))
        
        self.refinement_cross_attention_layer_indices = refinement_cross_attention_layer_indices
        if refinement_cross_attention:
            self.refinement_cross_attention_layer_indices = refinement_cross_attention_layer_indices
            self.refinement_cross_attn_layers = nn.ModuleList([])
            self.refinement_ffn_layers = nn.ModuleList([])
            for _ in range(len(refinement_cross_attention_layer_indices)):
                self.refinement_cross_attn_layers.append(refinement_cross_attention_layer(d_model=d_model))
                self.refinement_ffn_layers.append(ffn_layer(d_model=d_model))        
        
        # pos encodings
        if abs_pos_encoder is not None:
            self.abs_pos_encoder = abs_pos_encoder(out_channel=d_model)
            self.abs_pos_encoder_proj = nn.Sequential(nn.Linear(d_model, d_model), activation_fn())
        else:
            self.abs_pos_encoder = None
            self.abs_pos_encoder_proj = None
        
        self.query_pos_delta_head = nn.Sequential(
            nn.Linear(d_model, d_model), 
            activation_fn(), 
            nn.Linear(d_model, d_model), 
            activation_fn(), 
            nn.Dropout(dropout_head),
            nn.Linear(d_model, 3)
        )
        
        # out projections
        if classifier is None:
            classifier = nn.Linear
        self.out_norm = nn.LayerNorm(d_model)
        self.out_cls = nn.Sequential(
            nn.Linear(d_model, d_model), 
            activation_fn(), 
            nn.Dropout(dropout_head),
            classifier(d_model, num_class + 1)
        )
        self.out_score = nn.Sequential(
            nn.Linear(d_model, d_model), 
            activation_fn(), 
            nn.Dropout(dropout_head),
            nn.Linear(d_model, 1)
        )
        self.out_center = nn.Sequential(
            nn.Linear(d_model, d_model),
            activation_fn(), 
            nn.Dropout(dropout_head),
            nn.Linear(d_model, 3)
        )
        
        #
        self._reset_parameters()
    
    def _reset_parameters(self):
        nn.init.constant_(self.query_pos_delta_head[-1].weight.data, 0)
        nn.init.constant_(self.query_pos_delta_head[-1].bias.data, 0)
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


    def get_query(self, B, batch_offsets, batch, device, dtype, kv_pos_xyz, query_feats=None):
        if self.query_pos_init == "adaptive":
            if (not self.training and self.val_max_query) or self.max_query:
                num_queris = (batch["superpoint_len"].to(device) * self.num_query_ratio).int()
            else:
                num_queris = (batch["superpoint_len"].to(device) * self.num_query_ratio).int().minimum(torch.tensor([self.num_query for _ in range(B)], device=device))
        elif self.query_pos_init == "fps":
            num_queris = torch.tensor([self.num_query for _ in range(B)], device=device)
        
        max_num_query = num_queris.max().item()
        
        query = torch.zeros(B, max_num_query, self.d_model, device=device, dtype=dtype)
        query_padding_mask = torch.ones(B, max_num_query, dtype=torch.bool, device=device)
        query_init_indices = torch.zeros((B, max_num_query, batch["superpoint_len"].max()), dtype=torch.long, device=device)
        query_pos_norm = ((torch.randn(B, max_num_query, 3, device=device, dtype=dtype) + 0.5) * 0.5).clamp(0, 1)
        
        for b in range(B):
            start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
            sp_xyz = kv_pos_xyz[start_id:end_id]
            ratio = torch.clamp(num_queris[b] / sp_xyz.size(0), max=0.99).item()
            fps_idx = fps(sp_xyz, ratio=ratio, random_start=True)
            query_pos_norm_b = (sp_xyz[fps_idx] - sp_xyz.min(0).values) / (sp_xyz.max(0).values - sp_xyz.min(0).values)
            len_b = min(num_queris[b].item(), query_pos_norm_b.size(0))
            
            query_pos_norm_b = query_pos_norm_b[:len_b]
            query_padding_mask[b, :len_b] = False
            query_init_indices[b, torch.arange(len_b), fps_idx[:len_b]] = 1
            
            if self.query_init == "feat":
                query[b, :len_b] = query_feats[start_id:end_id][fps_idx][:len_b]
            
            query_pos_norm[b, :len_b] = query_pos_norm_b
        
        return query, query_pos_norm, query_padding_mask, query_init_indices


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
        
        # input projections
        inst_feats = self.feat_proj(x)
        mask_feats = self.mask_proj(x)
        query_feats = None
        if self.query_init == "feat":
            query_feats = self.query_feat_proj(x)
        
        # positions
        coord_batch_key = next((k for k in batch.keys() if "coord_full" in k), None)
        kv_pos_xyz = scatter_mean(batch[coord_batch_key], batch["batched_superpoint"], dim=0)
        if self.abs_pos_encoder is not None:
            kv_pos_embedd = self.abs_pos_encoder(kv_pos_xyz, batch_offsets, normalize=True)
            kv_pos_embedd = self.abs_pos_encoder_proj(kv_pos_embedd)
        else:
            kv_pos_embedd = None
        
        # queries
        query, query_pos_norm, query_padding_mask, query_init_indices = self.get_query(
            B, batch_offsets, batch, 
            device, dtype, 
            kv_pos_xyz, 
            query_feats
        )
        assert query.shape[1] == query_pos_norm.shape[1], "Query and query pos shape mismatch"
        
        ##
        max_len = batch["superpoint_len"].max()
        
        # key padding mask
        key_padding_mask = torch.ones(B, max_len, dtype=torch.bool, device=device)
        for i in range(B):
            key_padding_mask[i, :batch["superpoint_len"][i]] = False
        
        # batched key, value, pos, etc.
        kv_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=dtype)
        mask_feats_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=dtype)
        kv_pos_embedd_batched = torch.zeros(B, max_len, self.d_model, device=device, dtype=dtype)
        kv_pos_xyz_batched = torch.zeros(B, max_len, 3, device=device, dtype=dtype)
        scene_ranges_min = []
        scene_ranges_max = []
        for b in range(B):
            start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
            kv_batched[b, :end_id - start_id] = inst_feats[start_id:end_id]
            mask_feats_batched[b, :end_id - start_id] = mask_feats[start_id:end_id]
            if kv_pos_embedd is not None:
                kv_pos_embedd_batched[b, :end_id - start_id] = kv_pos_embedd[start_id:end_id]
            kv_pos_xyz_batched[b, :end_id - start_id] = kv_pos_xyz[start_id:end_id]
            scene_ranges_min.append(kv_pos_xyz[start_id:end_id].min(0).values)
            scene_ranges_max.append(kv_pos_xyz[start_id:end_id].max(0).values)
        scene_ranges_min = torch.stack(scene_ranges_min, dim=0).unsqueeze(0).permute(1, 0, 2)
        scene_ranges_max = torch.stack(scene_ranges_max, dim=0).unsqueeze(0).permute(1, 0, 2)

        ##
        pred_masks = None
        
        query_pos_norm_i = [query_pos_norm]
        query_norm_i = []
        query_padding_mask_i = []
        query_init_indices_i = []
        mask_feats_batched_i = []
        
        ##        
        for layer_i in range(self.num_layer):
            
            # get query pos in xyz
            # attention geometry uses detached version (except for first layer)
            query_pos_xyz = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min
            
            # embedd query pos
            if self.abs_pos_encoder is not None:
                query_pos_norm_embedd = self.abs_pos_encoder(query_pos_norm, normalize=False)
                query_pos_norm_embedd = self.abs_pos_encoder_proj(query_pos_norm_embedd)
            else:
                query_pos_norm_embedd = None
            
            ##
            if self.training:
                drop = torch.rand(1).item() < self.dropout_layer[layer_i]
            else:
                drop = False
                
            if not drop:
                query = self.self_attn_layers[layer_i](
                    q_c=query, 
                    q_coords=query_pos_xyz, 
                    B=B, batch_offsets=batch_offsets, batch=batch,
                    key_padding_mask=query_padding_mask,
                    scene_ranges_min=scene_ranges_min, scene_ranges_max=scene_ranges_max,
                )
                
                query = self.cross_attn_layers[layer_i](
                    q_c=query, q_p=query_pos_norm_embedd,
                    k_c=kv_batched, k_p=kv_pos_embedd_batched,
                    v=kv_batched,
                    key_padding_mask=key_padding_mask,
                    q_coords=query_pos_xyz, kv_coords=kv_pos_xyz_batched,
                    pred_masks=pred_masks,
                    B=B, batch_offsets=batch_offsets, batch=batch,
                    scene_ranges_min=scene_ranges_min, scene_ranges_max=scene_ranges_max,
                )
                
                query = self.ffn_layers[layer_i](query)
                
                if self.refinement_cross_attention and layer_i in self.refinement_cross_attention_layer_indices:
                    refinement_layer_i = self.refinement_cross_attention_layer_indices.index(layer_i)
                    
                    mask_feats_batched = self.refinement_cross_attn_layers[refinement_layer_i](
                        q_c=mask_feats_batched, q_p=None,
                        k_c=query, k_p=None,
                        v=query,
                        key_padding_mask=query_padding_mask,
                        q_coords=kv_pos_xyz_batched, kv_coords=query_pos_xyz,
                        pred_masks=None,
                        B=B, batch_offsets=batch_offsets, batch=batch,
                        scene_ranges_min=scene_ranges_min, scene_ranges_max=scene_ranges_max,
                    )
                    mask_feats_batched = self.refinement_ffn_layers[refinement_layer_i](mask_feats_batched)
            
            mask_feats_batched_i.append(mask_feats_batched)
            query_norm = self.out_norm(query)
            
            ##
            if layer_i < self.num_layer - 1:
                
                if self.refinement_cross_attention and layer_i in self.refinement_cross_attention_layer_indices:
                    # update mask_feats
                    mask_feats = []
                    for b in range(B):
                        start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
                        mask_feats.append(mask_feats_batched[b, :end_id - start_id])
                    mask_feats = torch.cat(mask_feats, dim=0)
                
                # pred masks
                pred_masks = self.get_mask(query_norm, mask_feats, batch_offsets)
                    
                # update query pos
                query_pos_delta = self.query_pos_delta_head(query_norm)
                new_query_pos = query_pos_norm * (scene_ranges_max - scene_ranges_min) + scene_ranges_min + query_pos_delta
                new_query_pos_norm = (new_query_pos - scene_ranges_min) / (scene_ranges_max - scene_ranges_min)
                    
                query_pos_norm_i.append(new_query_pos_norm)
                # for next layer
                if self.detach_query_pos:
                    query_pos_norm = new_query_pos_norm.detach()
                else:
                    query_pos_norm = new_query_pos_norm
            
            ##
            query_norm_i.append(query_norm)
            query_padding_mask_i.append(query_padding_mask.clone())
            query_init_indices_i.append(query_init_indices.clone())
            
            ######
        
        #
        layers_pred_labels = []
        layers_pred_masks = []
        layers_pred_scores = []
        layers_pred_spatials = []
        layers_query_init_indices = []
            
        for layer_i, \
            query_norm, \
            mask_feats_batched, \
            query_pos_norm, query_padding_mask, query_init_indices \
        in zip(
            range(self.num_layer), 
            query_norm_i, 
            mask_feats_batched_i,
            query_pos_norm_i, query_padding_mask_i, query_init_indices_i,
        ):
            
            if not self.training and layer_i < self.num_layer - 1:
                continue
            
            if self.refinement_cross_attention:
                # update mask_feats
                mask_feats = []
                for b in range(B):
                    start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
                    mask_feat = mask_feats_batched_i[layer_i][b, :end_id - start_id]
                    mask_feats.append(mask_feat)
                mask_feats = torch.cat(mask_feats, dim=0)
            
            pred_labels, pred_scores, pred_masks, pred_spatials = self.prediction_head(
                query_norm, query_pos_norm, 
                mask_feats, 
                batch_offsets, scene_ranges_max, scene_ranges_min
            )
            
            pred_labels_list = []
            pred_scores_list = []
            pred_masks_list = []
            pred_spatials_list = []
            query_init_indices_list = []
            
            for b in range(B):
                pred_labels_list.append(pred_labels[b][~query_padding_mask[b]])
                pred_scores_list.append(pred_scores[b][~query_padding_mask[b]])
                pred_masks_list.append(pred_masks[b][~query_padding_mask[b]])
                pred_spatials_list.append(pred_spatials[b][~query_padding_mask[b]])
                query_init_indices_list.append(query_init_indices[b][~query_padding_mask[b]])

            layers_pred_labels.append(pred_labels_list)
            layers_pred_scores.append(pred_scores_list)
            layers_pred_masks.append(pred_masks_list)
            layers_pred_spatials.append(pred_spatials_list)
            layers_query_init_indices.append(query_init_indices_list)
        
        return {
            'labels': layers_pred_labels[-1],
            'scores': layers_pred_scores[-1],
            'masks': layers_pred_masks[-1],
            'spatials': layers_pred_spatials[-1],
            'query_init_indices': layers_query_init_indices[-1],
            'aux_outputs': [{
                'labels': a,
                'scores': b,
                'masks': c,
                'spatials': d,
                'query_init_indices': e,
            } for a, b, c, d, e in zip(
                layers_pred_labels[:-1],
                layers_pred_scores[:-1],
                layers_pred_masks[:-1],
                layers_pred_spatials[:-1],
                layers_query_init_indices[:-1],
            )],
        }