from typing import Any, Dict
import numpy as np
import logging
import torch

from pointcept.datasets.transform import Collect
from .base_dataset import BaseDataset
from src.data.utils.transform import ToTensor, GridSample


class PointDataset(BaseDataset):

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        task: str = "semantic_segmentation",
        min_number_of_superpoints: int = 10,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            data_dir=data_dir, 
            split=split, 
            task=task,
            **kwargs
        )
        
        self.min_number_of_superpoints = min_number_of_superpoints
        assert self.task in ["semantic_segmentation", "instance_segmentation"], f"Task {self.task} not supported."        
        
    def __getitem__(self, index: int) -> Dict[str, Any]:
        # Ensure index is within bounds
        if index < 0:
            index += len(self.data)
        index = index % len(self.data)

        data = np.load(str(self.data_dir / self.data[index]["filepath_data"]), allow_pickle=True)
        data_dict = {}
        
        
        # Loading data
        data_dict["coord"] = data[:, :3]
        data_dict["color"] = data[:, 3:6] * 255.0
        data_dict["normal"] = data[:, 6:9]
        
        if set(self.keys) & set(["label", "instance_data"]):
            data_dict["label"]  = self._resolve_labels(data[:, 9].astype(np.int32))
            
        if set(self.keys) & set(["instance", "instance_data"]):
            data_dict["instance"]  = data[:, 10].astype(np.int32)
        
        if set(self.keys) & set(["superpoint"]) and self.data[index].get("filepath_spps") is not None:
            data_dict["superpoint"] = np.load(str(self.data_dir / self.data[index]["filepath_spps"]), allow_pickle=True).astype(np.int32)
        
        
        # Transform data
        # Set valid keys for index operations
        data_dict["index_valid_keys"] = self.index_valid_keys
        data_dict["grid_pool_mean_index_keys"] = self.grid_pool_mean_index_keys
        data_dict["grid_pool_majority_index_keys"] = self.grid_pool_majority_index_keys
        
        # Augment data
        data_dict = self.transform(data_dict)
                
        
        # Post augmentation processing
        if "superpoint" in data_dict:
            unique_superpoints, data_dict["superpoint"] = np.unique(data_dict["superpoint"], return_inverse=True)
            
            if self.train and len(unique_superpoints) <= self.min_number_of_superpoints:
                logging.warning(f"Scene {self.data[index]['name']} has only {len(unique_superpoints)} superpoints after augmentation.")
                return self.__getitem__(np.random.randint(len(self.data)))
                
        if self.task == "instance_segmentation" and set(self.keys) & set(["instance_data"]):
            data_dict["instance_data"] = self.get_instances(data_dict)

            if self.skip_empty_scenes and self.train:
                if len(data_dict["instance_data"]) == 0:
                    return self.__getitem__(np.random.randint(len(self.data)))
        
        
        # Convert and collect data
        # Grid sample
        offset_full = data_dict[self.feat_keys[0]].shape[0]
        data_dict["index_valid_keys"] = self.feat_keys # only index features in grid sampling, rest stays "full size"
        data_dict = GridSample(grid_size=self.grid_size, train=self.train)(data_dict)
        
        # As tensors
        data_dict = ToTensor()(data_dict)
        
        # Collect
        data_dict = Collect(
            offset_keys_dict=dict(offset=self.feat_keys[0]),
            keys=self.collect_keys,
            feat_keys=self.feat_keys,
        )(data_dict)
        
        # Add meta data
        data_dict["offset_full"] = torch.tensor([offset_full])
        data_dict["scene_id"] = self.data[index]["name"]
        data_dict["idx"] = index
        
        return data_dict
        
    def _resolve_label_database(self, label_database):
        new_label_database = {}
        
        # get only labels that are used for evaluation
        for k, label in label_database.items():
            if (self.task == "semantic_segmentation") and label["semantic"]:
                new_label_database[k] = label
            if (self.task == "instance_segmentation") and label["instance"]:
                new_label_database[k] = label

        for i, k in enumerate(new_label_database.keys()):
            new_label_database[k]["label"] = i
        
        return new_label_database

    def _resolve_labels(self, labels):
        labels = labels.copy()

        # ignore labels not in the database
        labels[~np.isin(labels, list(self._label_database.keys()))] = self.ignore_label_idx
        
        # map labels starting from 0
        new_labels = labels.copy()
        for i, k in enumerate(self._label_database.keys()):
            new_labels[labels == k] = i
        return new_labels
        
    def __len__(self) -> int:
        return len(self.data)