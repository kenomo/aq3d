from typing import Any, Dict
import torch
import torch.nn as nn
from torch_scatter import scatter_max, scatter_mean, scatter_sum, scatter_softmax

from src.models.base_module_semantic import BaseModuleSemantic


class SemanticSegmentation(BaseModuleSemantic):

    def __init__(
        self,
        backbone: nn.Module,
        pool: str = "mean",
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.backbone = backbone
        self.seg_head = nn.Linear(self.out_features, self.num_classes)
        
        self.pool = pool

        if self.pool == "attn":
            self.pool_attn = nn.Sequential(
                nn.Linear(self.out_features, self.out_features),
                nn.LayerNorm(self.out_features),
                nn.ReLU(),
                nn.Linear(self.out_features, self.out_features),
                nn.LayerNorm(self.out_features),
                nn.ReLU(),
                nn.Linear(self.out_features, self.out_features)
            )
            
    def forward(self, batch):

        out = self.backbone(batch)
        if isinstance(out, Dict):
            out = out["feat"]
        
        return out

    def superpoint_majority_labels(self, labels, superpoints, num_superpoints):
        # majority vote of the point labels per superpoint
        num_bins = self.num_classes + 1
        valid = (labels >= 0) & (labels < self.num_classes)
        bins = torch.where(valid, labels, torch.full_like(labels, self.num_classes))
        votes = torch.bincount(superpoints * num_bins + bins, minlength=num_superpoints * num_bins)
        majority = votes.view(num_superpoints, num_bins).argmax(dim=1)
        majority[majority == self.num_classes] = self.ignore_label_idx
        return majority

    def model_step(self, batch):
        
        if "coord_grid" in batch:
            # to match pointcept convention
            batch["grid_coord"] = batch["coord_grid"]
        feat = self.forward(batch)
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
        else:
            raise ValueError(f"Unknown pool type: {self.pool}")
        
        # seg head
        logits = self.seg_head(feat)
        
        labels = self.superpoint_majority_labels(batch["label"].long(), batch["batched_superpoint"], logits.shape[0])
        preds = torch.argmax(logits, dim=1)
        loss = self.criterion(logits, labels)
        
        return loss, preds, labels