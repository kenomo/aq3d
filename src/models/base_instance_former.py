from typing import Any
import torch
import torch.nn as nn
from functools import partial
from torch_scatter import scatter_max, scatter_mean, scatter_sum, scatter_softmax, scatter_std

from src.models.base_instance_prediction import BaseInstancePrediction


class BaseInstanceFormer(BaseInstancePrediction):

    def __init__(
        self,
        backbone,
        decoder: nn.Module,
        in_features: int,
        mid_features: int,
        pool: str = "mean",
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.in_features = in_features
        self.pool = pool
        
        self.backbone = backbone
        self.decoder = decoder
        
        if self.pool == "attn":
            self.pool_attn = nn.Sequential(
                nn.Linear(mid_features, mid_features),
                nn.LayerNorm(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, mid_features),
                nn.LayerNorm(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, mid_features)
            )
        elif self.pool == "adaptive":
            norm_fn = partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1)
            self.pool_attn_mean = nn.Sequential(
                nn.Linear(mid_features, mid_features),
                norm_fn(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, mid_features),
                norm_fn(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, 1)
            )
            self.pool_attn_max = nn.Sequential(
                nn.Linear(mid_features, mid_features),
                norm_fn(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, mid_features),
                norm_fn(mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, 1)
            )
            self.pool_mlp = nn.Sequential(
                nn.Linear(mid_features * 2, mid_features),
                nn.ReLU(),
                nn.Linear(mid_features, mid_features)
            )
            
    
    def forward(self, batch):

        # backbone forward
        feat = self.backbone(batch)
        # unroll to original point size -> weighted pooling
        feat = feat[batch["batched_inverse"]]
        
        # pool to superpoint level
        if self.pool == "max":
            feat, _ = scatter_max(feat, batch["batched_superpoint"], dim=0)
        elif self.pool == "mean":
            feat = scatter_mean(feat, batch["batched_superpoint"], dim=0)
        elif self.pool == "attn":
            scores = self.pool_attn(feat)
            weights = scatter_softmax(scores, batch["batched_superpoint"], dim=0)
            feat = scatter_sum(feat * weights, batch["batched_superpoint"], dim=0)
        elif self.pool == "adaptive":
            feat_orig = feat.clone()
            
            feat_mean = scatter_mean(feat_orig, batch["batched_superpoint"], dim=0)
            attn_feat_mean = self.pool_attn_mean(feat_mean[batch["batched_superpoint"]] - feat_orig)
            feat_mean = scatter_sum(
                scatter_softmax(attn_feat_mean, batch["batched_superpoint"], dim=0) * (feat_orig), 
                batch["batched_superpoint"], dim=0) 
            
            feat_max, _ = scatter_max(feat_orig, batch["batched_superpoint"], dim=0)
            attn_feat_max = self.pool_attn_max(feat_max[batch["batched_superpoint"]] - feat_orig)
            feat_max = scatter_sum(
                scatter_softmax(attn_feat_max, batch["batched_superpoint"], dim=0) * (feat_orig), 
                batch["batched_superpoint"], dim=0)
            
            feat = self.pool_mlp(torch.cat([feat_mean, feat_max], dim=-1))
        elif self.pool == "std":
            feat_orig = feat.clone()
            
            feat_mean = scatter_mean(feat_orig, batch["batched_superpoint"], dim=0)
            scores = self.pool_attn(feat)
            weights = scatter_softmax(scores, batch["batched_superpoint"], dim=0)
            feat_weighted = scatter_sum(feat * weights, batch["batched_superpoint"], dim=0)
                        
            feat_std = scatter_std(feat, batch["batched_superpoint"], dim=0)
            
            feat = torch.cat([feat_mean, feat_weighted, feat_std], dim=-1)
        else:
            raise ValueError(f"Unknown pool type: {self.pool}")
        
        
        # decoder forward
        # batch["current_epoch"] = self.current_epoch
        out = self.decoder(feat, batch)
        
        return out
        
        
    def model_step(self, batch, mode="loss"):
        
        out = self.forward(batch)
        if mode == "loss":
            loss, loss_dict = self.criterion(out, batch, self.current_epoch)
            return loss, loss_dict, out
        else:
            return out