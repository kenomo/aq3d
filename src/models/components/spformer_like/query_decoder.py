import torch
import torch.nn.functional as F
import torch.nn as nn
from functools import partial

from .modules import CrossAttentionLayer, SelfAttentionLayer
from src.models.components.modules import FFN


class QueryDecoder(nn.Module):

    def __init__(
        self,
        num_layer=6,
        num_query=100,
        num_class=18,
        in_channel=32,
        d_model=256,
        cross_attention_layer=partial(CrossAttentionLayer),
        self_attention_layer=partial(SelfAttentionLayer),
        ffn_layer=partial(FFN),
    ):
        super().__init__()
        
        self.num_layer = num_layer
        self.num_query = num_query
        
        # input projection
        self.input_proj = nn.Sequential(nn.Linear(in_channel, d_model), nn.LayerNorm(d_model), nn.ReLU())
        self.x_mask = nn.Sequential(nn.Linear(in_channel, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        
        # queries
        self.query = nn.Embedding(num_query, d_model)
        
        # layers
        self.cross_attn_layers = nn.ModuleList([])
        self.self_attn_layers = nn.ModuleList([])
        self.ffn_layers = nn.ModuleList([])
        
        for _ in range(num_layer):
            self.self_attn_layers.append(self_attention_layer(d_model=d_model))
            self.ffn_layers.append(ffn_layer(d_model=d_model))
            self.cross_attn_layers.append(cross_attention_layer(d_model=d_model))
        
        # out projections
        self.out_norm = nn.LayerNorm(d_model)
        self.out_cls = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, num_class + 1))
        self.out_score = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))


    def get_mask(self, query, mask_feats, batch_offsets):
        pred_masks = []
        for i in range(len(batch_offsets) - 1):
            start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
            mask_feat = mask_feats[start_id:end_id]
            pred_mask = torch.einsum('nd,md->nm', query[i], mask_feat)
            pred_masks.append(pred_mask)

        return pred_masks


    def prediction_head(self, query, mask_feats, batch_offsets):
        query = self.out_norm(query)
        pred_labels = self.out_cls(query)
        pred_scores = self.out_score(query)
        pred_masks = self.get_mask(query, mask_feats, batch_offsets)
        return pred_labels, pred_scores, pred_masks


    def forward(self, x, batch):
        
        prediction_labels = []
        prediction_masks = []
        prediction_scores = []
        
        batch_offsets = F.pad(batch["batched_superpoint_offset"], (1, 0))
        
        # repeat queries
        B = len(batch_offsets) - 1
        query = self.query.weight.unsqueeze(0).repeat(B, 1, 1)  # (b, n, d_model)
    
        # project instances
        inst_feats = self.input_proj(x)
        mask_feats = self.x_mask(x)
                    
        ##
        pred_labels, pred_scores, pred_masks = self.prediction_head(query, mask_feats, batch_offsets)
        
        prediction_labels.append(pred_labels)
        prediction_scores.append(pred_scores)
        prediction_masks.append(pred_masks)
        
        ##
        for i in range(self.num_layer):
            query = self.cross_attn_layers[i](inst_feats, query, batch_offsets, pred_masks, batch)
            query = self.self_attn_layers[i](query)
            query = self.ffn_layers[i](query)
            
            pred_labels, pred_scores, pred_masks = self.prediction_head(query, mask_feats, batch_offsets)
            
            prediction_labels.append(pred_labels)
            prediction_scores.append(pred_scores)
            prediction_masks.append(pred_masks)
        
        # collect
        return {
            'labels':
            pred_labels,
            'masks':
            pred_masks,
            'scores':
            pred_scores,
            'aux_outputs': [{
                'labels': a,
                'masks': b,
                'scores': c
            } for a, b, c in zip(
                prediction_labels[:-1],
                prediction_masks[:-1],
                prediction_scores[:-1],
            )],
        }