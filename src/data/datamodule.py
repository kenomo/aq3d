from typing import Any, Dict, Optional
from lightning import LightningDataModule
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from omegaconf import DictConfig
import hydra
import numpy as np


class DataModule(LightningDataModule):
    """
    A `LightningDataModule` implements 7 key methods:

    ```python
        def prepare_data(self):
        # Things to do on 1 GPU/TPU (not on every GPU/TPU in DDP).
        # Download data, pre-process, split, save to disk, etc...

        def setup(self, stage):
        # Things to do on every process in DDP.
        # Load data, set variables, etc...

        def train_dataloader(self):
        # return train dataloader

        def val_dataloader(self):
        # return validation dataloader

        def test_dataloader(self):
        # return test dataloader

        def predict_dataloader(self):
        # return predict dataloader

        def teardown(self, stage):
        # Called on every process in DDP.
        # Clean up after fit or test.
    ```

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://lightning.ai/docs/pytorch/latest/data/datamodule.html
    """

    def __init__(
        self,

        train_dataset: DictConfig,
        val_dataset: DictConfig,
        test_dataset: DictConfig,

        train_collation: DictConfig,
        val_collation: DictConfig,
        test_collation: DictConfig,

        train_dataloader: DictConfig,
        val_dataloader: DictConfig,
        test_dataloader: DictConfig,
        
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self.train_dataset_cfg = train_dataset
        self.val_dataset_cfg = val_dataset
        self.test_dataset_cfg = test_dataset

        self.train_collation_cfg = train_collation
        self.val_collation_cfg = val_collation
        self.test_collation_cfg = test_collation
        
        self.train_dataloader_cfg = train_dataloader
        self.val_dataloader_cfg = val_dataloader
        self.test_dataloader_cfg = test_dataloader

    def prepare_data(self):
        # Things to do on 1 GPU/TPU (not on every GPU/TPU in DDP).
        # Download data, pre-process, split, save to disk, etc...

        hydra.utils.instantiate(self.train_dataset_cfg, split="train", prepare=True)
        hydra.utils.instantiate(self.val_dataset_cfg, split="val", prepare=True)
        hydra.utils.instantiate(self.test_dataset_cfg, split="test", prepare=True)

        pass

    def setup(self, stage: Optional[str] = None):
        # Things to do on every process in DDP.
        # Load data, set variables, etc...

        # stage fit is used for training and validation; or None specified
        if stage == "fit" or stage is None:

            # instantiate datasets
            self.train_dataset = hydra.utils.instantiate(self.train_dataset_cfg)
            self.val_dataset = hydra.utils.instantiate(self.val_dataset_cfg)

            # instantiate collations
            self.train_collation = hydra.utils.instantiate(self.train_collation_cfg)
            self.val_collation = hydra.utils.instantiate(self.val_collation_cfg)
            
        # stage test is used for testing; or None specified
        if stage == "test" or stage is None:

            # instantiate datasets
            self.test_dataset = hydra.utils.instantiate(self.test_dataset_cfg)

            # instantiate collations
            self.test_collation = hydra.utils.instantiate(self.test_collation_cfg)

    def train_dataloader(self):
        return hydra.utils.instantiate(self.train_dataloader_cfg, dataset=self.train_dataset, collate_fn=self.train_collation)

    def val_dataloader(self):
        return hydra.utils.instantiate(self.val_dataloader_cfg, dataset=self.val_dataset, collate_fn=self.val_collation)

    def test_dataloader(self):
        return hydra.utils.instantiate(self.test_dataloader_cfg, dataset=self.test_dataset, collate_fn=self.test_collation)
    
    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        
        to_cuda_keys = [
            "coord",
            "coord_rigid",
            "coord_full",
            "coord_grid",
            "feat",
            "offset",
            "offset_full",
            "batch_indices",
            "batch_superpoint_indices",
            "label",
            "batched_inverse",
            "batched_superpoint",
            "batched_superpoint_offset",
            "instance_data"
        ]
        
        for key in batch:
            if key in to_cuda_keys:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
                elif isinstance(batch[key], list):
                    batch[key] = [item.to(device) for item in batch[key]]
                
        return batch
    
    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and `trainer.predict()`.
        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.
        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule `state_dict()`.
        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass