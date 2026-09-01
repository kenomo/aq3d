from typing import Any, Dict
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
import yaml
import logging
import torch
from torch_scatter import scatter_mean
from abc import ABC, abstractmethod
from omegaconf import ListConfig

from src.data.utils.instances import Instances


class BaseDataset(Dataset, ABC):

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        task: str = "semantic_segmentation",
        prepare: bool = False,
        ignore_label_idx: int = -1,
        load_keys: list = None,
        collect_keys: list = None,
        feat_keys: list = None,
        index_valid_keys: list = None,
        grid_pool_mean_index_keys: list = None,
        grid_pool_majority_index_keys: list = None,
        instance_keys: list = ["spatials", "spcentroidmask", "spgtindices"],
        grid_size: float = 0.02,
        skip_empty_scenes: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()

        self.data_dir = Path(data_dir)
        self.ignore_label_idx = ignore_label_idx
        self.grid_size = grid_size
        self.skip_empty_scenes = skip_empty_scenes
        
        if split not in ["train", "val", "train_val", "test"]:
            raise ValueError("Invalid split. Must be one of ['train', 'val', 'train_val', 'test']")
        self.split = split
        self.train = (split == "train") or (split == "train_val")
        
        self.task = task
        self.load_keys = load_keys
        self.collect_keys = collect_keys
        self.feat_keys = feat_keys
        self.index_valid_keys = index_valid_keys
        self.grid_pool_mean_index_keys = grid_pool_mean_index_keys
        self.grid_pool_majority_index_keys = grid_pool_majority_index_keys
        self.instance_keys = instance_keys
        
        assert self.collect_keys is not None, "collect_keys must be provided"
        assert self.feat_keys is not None, "feat_keys must be provided"
        
        self.keys = self.collect_keys + self.feat_keys
        self.keys += self.load_keys if self.load_keys is not None else []
        self.keys += self.index_valid_keys if self.index_valid_keys is not None else []
        self.keys += self.grid_pool_mean_index_keys if self.grid_pool_mean_index_keys is not None else []
        self.keys += self.grid_pool_majority_index_keys if self.grid_pool_majority_index_keys is not None else []
        self.keys = list(set(self.keys)) # unique keys
        
        self._data = []
        
        # load database for split
        if self.split == "train_val":
            # if split is train_val, load both train and val databases
            for s in ["train", "val"]:
                if not (self.data_dir / f"{s}_database.yaml").exists():
                    raise RuntimeError(f"Generate {self.data_dir}/{s}_database.yaml first")
                self._data.extend(self._load_yaml(self.data_dir / f"{s}_database.yaml"))
        else:
            if not (self.data_dir / f"{self.split}_database.yaml").exists():
                raise RuntimeError(f"Generate {self.data_dir}/{self.split}_database.yaml first")
            self._data.extend(self._load_yaml(self.data_dir / f"{self.split}_database.yaml"))

        # load label_database
        if not (self.data_dir / "label_database.yaml").exists():
            raise RuntimeError(f"Generate {self.data_dir}/label_database.yaml first")
        self._label_database = self._load_yaml(self.data_dir / "label_database.yaml")
        self._label_database = self._resolve_label_database(self._label_database)
                    
        # transforms
        if "transforms" in kwargs:
            self.transforms = kwargs["transforms"]
        else:
            logging.warning(f"No transforms provided for split {self.split}, using None")
            self.transforms = None

    @property
    def data(self):
        return self._data

    @property
    def label_database(self):
        return self._label_database
    
    @staticmethod
    def _load_yaml(filepath):
        with open(filepath, "r") as f:
            return yaml.load(f, Loader=yaml.FullLoader)       

    def get_instances(self, data_dict: Dict[str, Any]) -> Instances:
        # data_dict["coord*full"], data_dict["instance"], data_dict["label"], data_dict["superpoint"]
        
        coord_data_dict_key = next((k for k in data_dict.keys() if "coord_full" in k), None)
        unique_instances = np.unique(data_dict["instance"])
        
        num_points = len(data_dict["label"])
        num_spps = len(np.unique(data_dict["superpoint"]))
        # list of gt masks and labels
        # labels: label for each instance
        labels, spmasks, spatials, instance_ids = [], [], [], []
        instance_ids_mask = np.ones(num_points, dtype=np.int64) * self.ignore_label_idx
        
        if "spcentroidmask" in self.instance_keys:
            spcentroidmask = torch.ones((num_spps, 3), dtype=torch.float32) * float('inf')
            sp_centers = scatter_mean(torch.as_tensor(data_dict[coord_data_dict_key]), torch.as_tensor(data_dict["superpoint"]).unsqueeze(-1), dim=0)
        
        for i, inst in enumerate(unique_instances):
            # if instance is ignore label, skip
            if inst == self.ignore_label_idx:
                continue
            
            # instance indices
            indices = np.where(data_dict["instance"] == inst)[0]
            
            # if it is empty continue
            if len(indices) <= 0:
                continue
            
            # assert that labels of the instance are the same
            # assert len(np.unique(data_dict["label"][indices])) == 1
            # get the label of the instance
            label = data_dict["label"][indices][0]
            
            # if semantic is ignore label, skip
            if label == self.ignore_label_idx:
                continue
            
            # boolean gt mask over all points
            gt_mask = torch.zeros(num_points)
            gt_mask[indices] = 1
            
            # create spp mask
            gt_spmask = scatter_mean(gt_mask.float(), torch.as_tensor(data_dict["superpoint"].astype(np.int64).squeeze()), dim=-1)
            gt_spmask = (gt_spmask > 0.5).float()
            # remove instance if no spp belongs to it (i.e., all spp have < 50% of their points in the instance)
            if gt_spmask.sum() <= 0 and (self.split in ["train", "train_val"]):
                continue
            
            #
            # create spatial information
            if "spatials" in self.instance_keys:
                coord_data_dict_key = next((k for k in data_dict.keys() if "coord_full" in k), None)       
                xyz = torch.tensor(data_dict[coord_data_dict_key][indices])
                
                mean_xyz = xyz.mean(0)
                min_xyz = xyz.min(0)[0]
                max_xyz = xyz.max(0)[0]
                center_xyz = (min_xyz + max_xyz) / 2.0
                hwz = (max_xyz - min_xyz)
                gt_spatial = torch.cat([mean_xyz, center_xyz, hwz], dim=0)
            
            ###
            # label = label id
            # label * 1000 to space the instances apart
            # e.g., wall -> 1000, floor -> 2000, etc.
            # instance id -> i + 1 to avoid 0 instance id
            # e.g. 
            # first instance: wall -> 1000 + 1 = 1001
            # second instance: lamp -> 5000 + 2 = 5002
            # third instance: chair -> 3000 + 3 = 3003
            # fourth instance: wall -> 1000 + 4 = 1004
            # ignore_label_index (should be -1) corresponds to no instance
            encoded_instance_id = (label * 1000) + (i + 1)
            instance_ids_mask[indices] = encoded_instance_id
            
            # centroid mask for aux
            if "spcentroidmask" in self.instance_keys:
                spcentroidmask[gt_spmask > 0.5] = (mean_xyz - sp_centers[gt_spmask > 0.5]).float()
                     
            #
            labels.append(label)
            spmasks.append(gt_spmask)
            instance_ids.append(encoded_instance_id)
        
            if "spatials" in self.instance_keys:
                spatials.append(gt_spatial)


        instances_3d = Instances(num_points, len(labels))
        instances_3d.labels = torch.tensor(labels, dtype=torch.int64)
        instances_3d.spmasks = torch.stack(spmasks) if len(spmasks) > 0 else torch.tensor([])
        instances_3d.instance_ids = torch.tensor(instance_ids, dtype=torch.int64)
        instances_3d.instance_ids_mask = torch.tensor(instance_ids_mask, dtype=torch.int64)
        
        if "spatials" in self.instance_keys:
            instances_3d.spatials = torch.stack(spatials).to(dtype=torch.float32) if len(spatials) > 0 else torch.tensor([])
        if "spcentroidmask" in self.instance_keys:
            instances_3d.spcentroidmask = spcentroidmask
        if "spgtindices" in self.instance_keys:
            spgtindices = scatter_mean(
                torch.as_tensor(data_dict["instance"].astype(np.int64)).flatten(), 
                torch.as_tensor(data_dict["superpoint"].astype(np.int64)).flatten(), 
                dim=-1
            )
            if spgtindices.numel() > 0:
                spgtindices += 1
                assert spgtindices.min() >= 0
            _, spgtindices = torch.unique(spgtindices, return_inverse=True)
            instances_3d.spgtindices = spgtindices

        return instances_3d

    def transform(self, data_dict, index=None):
        if self.transforms is not None:
            # flatten or index sublist
            if any(isinstance(item, ListConfig) for item in self.transforms):
                if index is None:
                    transforms = [transform for sublist in self.transforms for transform in sublist]
                else:
                    transforms = self.transforms[index]
            else:
                transforms = self.transforms
            
            # actual transform
            for t in transforms:
                data_dict = t(data_dict)
        return data_dict
    
    @abstractmethod
    def _resolve_label_database(self, label_database):
        raise NotImplementedError("Subclasses must implement _resolve_label_database method")
    
    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Any]:
        raise NotImplementedError("Subclasses must implement __getitem__ method")