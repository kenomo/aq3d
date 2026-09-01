from typing import Any
from abc import ABC
import torch
from torchmetrics import MaxMetric, JaccardIndex
from torchmetrics.classification.accuracy import Accuracy
from src.models.base_module import BaseModule


class BaseModuleSemantic(BaseModule, ABC):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_classes: int,
        criterion: torch.nn.CrossEntropyLoss,
        optimizer: torch.optim.SGD,
        scheduler: torch.optim.lr_scheduler.LinearLR,
        ignore_label_idx: int = -1,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        self.in_features = in_features
        self.out_features = out_features
        self.num_classes = num_classes
        self.criterion = criterion
        
        self.acc = Accuracy(task="multiclass", num_classes=self.num_classes, ignore_index=ignore_label_idx, average="macro")
        self.miou = JaccardIndex(task="multiclass", num_classes=self.num_classes, ignore_index=ignore_label_idx, average="macro")
        self.miou_max = MaxMetric()
        
    def on_train_start(self):
        self.criterion.to(self.device)
        
    def on_validation_start(self):
        self.acc.reset()
        self.miou.reset()


    def training_step(self, batch):
        loss, _, _ = self.model_step(batch)

        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["idx"]), sync_dist=True)

        return loss

    def validation_step(self, batch):

        with torch.autocast(device_type='cuda', enabled=False):
            loss, preds, labels = self.model_step(batch)

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["idx"]), sync_dist=True)
        self.acc.update(preds, labels)
        self.miou.update(preds, labels)
        
        return loss
        
    def test_step(self, batch):
        pass


    def on_train_epoch_end(self):
        torch.cuda.empty_cache()
        
    def on_validation_epoch_end(self):
        self.miou_max.update(self.miou.compute())
        self.log("val/miou", self.miou.compute(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/miou_max", self.miou_max.compute(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/acc", self.acc.compute(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        
        torch.cuda.empty_cache()
        
    def on_test_epoch_end(self):
        torch.cuda.empty_cache()