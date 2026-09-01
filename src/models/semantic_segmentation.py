from typing import Any, Dict
import torch
import torch.nn as nn
from torch.nn import Linear

from src.models.base_module_semantic import BaseModuleSemantic


class SemanticSegmentation(BaseModuleSemantic):

    def __init__(
        self,
        backbone: nn.Module,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.backbone = backbone
        
        self.seg_head = Linear(self.out_features, self.num_classes)

    def forward(self, batch):

        out = self.backbone(batch)
        if isinstance(out, Dict):
            out = out["feat"]
        
        logits = self.seg_head(out)
        
        return logits

    def model_step(self, batch):
        
        logits = self.forward(batch)
        
        labels = batch["label"].long()
        logits = logits[batch["batched_inverse"]]
        preds = torch.argmax(logits, dim=1)
        loss = self.criterion(logits, labels)

        return loss, preds, labels