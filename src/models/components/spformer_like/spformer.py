from typing import Any
from torch_scatter import scatter_max, scatter_mean

from src.models.base_instance_prediction import BaseInstancePrediction
from .query_decoder import QueryDecoder


class SPFormer(BaseInstancePrediction):

    def __init__(
        self,
        backbone,
        decoder: QueryDecoder,
        in_features: int,
        pool: str = "mean",
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.in_features = in_features
        self.pool = pool
        
        self.backbone = backbone
        self.decoder = decoder
        
    
    def forward(self, batch):

        # backbone
        feat = self.backbone(batch)
        # unroll to original point size -> weighted pooling
        feat = feat[batch["batched_inverse"]]
    
        # pool to superpoint level
        if self.pool == "max":
            feat, _ = scatter_max(feat, batch["batched_superpoint"], dim=0)
        elif self.pool == "mean":
            feat = scatter_mean(feat, batch["batched_superpoint"], dim=0)
        else:
            raise ValueError(f"Unknown pool type: {self.pool}")
        
        # decoder
        out = self.decoder(feat, batch)
        
        return out
        
        
    def model_step(self, batch, mode="loss"):
        
        out = self.forward(batch)
        if mode == "loss":
            loss, loss_dict = self.criterion(out, batch, self.current_epoch)
            return loss, loss_dict, out
        else:
            return out