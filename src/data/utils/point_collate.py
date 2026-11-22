# Adapted from https://github.com/pointcept/pointcept

import numpy as np
import torch
from collections.abc import Mapping
from torch.utils.data.dataloader import default_collate
from typing import Any, Dict, Union

from pointcept.models.utils import offset2batch


def collate_fn(batch):
    if isinstance(batch[0], torch.Tensor):
        return torch.cat(list(batch))
    elif isinstance(batch[0], Mapping):
        batch = {
            key: _collate_by_key(key, batch)
            for key in batch[0]
        }
        return batch
    else:
        return default_collate(batch)

def _collate_by_key(key, batch):
    if "offset" in key:
        return torch.cumsum(
            collate_fn([d[key].diff(prepend=torch.tensor([0])) for d in batch]),
            dim=0,
        )
    elif isinstance(batch[0][key], (torch.Tensor, np.ndarray, int, float, str, list, tuple, dict)):
        # Handle standard collatable types
        return collate_fn([d[key] for d in batch])
    elif isinstance(batch[0][key], NotCollate):
        # Handle NotCollate objects
        return [d[key].data for d in batch]
    else:
        # Handle custom objects that can't be collated
        return [d[key] for d in batch]


class PointCollate:
    def __init__(
        self,
        ignore_label=-1,
        mode="train",
        mix_prob=0,
        ignore_label_idx=-1,
    ):
        self.ignore_label = ignore_label
        self.mode = mode
        self.mix_prob = mix_prob
        self.ignore_label_idx = ignore_label_idx

    def __call__(self, batch):
        
        def batch_collate_instances(key, generate_offset=False, generate_len=False, delete_key=False, replace=False):
            assert not (delete_key & replace), "Cannot both delete and replace the key."
            
            new_key = f"batched_{key}" if not replace else key
            
            bias = 0
            for i in range(len(batch)):
                if generate_offset:
                    batch[i][f"{new_key}_offset"] = torch.tensor([batch[i][key].max() + 1])
                if generate_len:
                    batch[i][f"{key}_len"] = torch.tensor([batch[i][key].max() + 1])
                    
                batch[i][new_key] = batch[i][key] + bias
                bias = batch[i][new_key].max() + 1
            
            if not replace and not delete_key:
                for i in range(len(batch)):
                    batch[i][key] = NotCollate(batch[i][key])
            
            if delete_key:
                for i in range(len(batch)):
                    del batch[i][key]

        if "superpoint" in batch[0]:
            batch_collate_instances("superpoint", generate_offset=True, generate_len=True)
                    
        if "inverse" in batch[0]:
            batch_collate_instances("inverse", generate_offset=False)

        batch = collate_fn(batch)
        
        if "offset" in batch:
            batch["batch_indices"] = offset2batch(batch["offset"])
        if "batched_superpoint_offset" in batch:
            batch["batch_superpoint_indices"] = offset2batch(batch["batched_superpoint_offset"])
        
        batch["idx"] = torch.arange(0, len(batch["offset"]))
        return batch


class NotCollate:
    
    def __init__(self, *args, **kwargs):
        self._data = args[0] if args else None
        
    def __getstate__(self) -> Dict[str, Any]:
        return {
            '_data': self._data
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self._data = state['_data']
    
    def to(self, *args, **kwargs):
        ret = NotCollate()
        if hasattr(self._data, 'to'):
            ret._data = self._data.to(*args, **kwargs)
        else:
            ret._data = self._data
        return ret
    
    def cuda(self, *args, **kwargs):
        return self.to("cuda", *args, **kwargs)

    def cpu(self, *args, **kwargs):
        return self.to("cpu", *args, **kwargs)
        
    def numpy(self, *args, **kwargs):
        ret = NotCollate()
        if hasattr(self._data, 'numpy'):
            ret._data = self._data.numpy(*args, **kwargs)
        else:
            ret._data = self._data
        return ret
    
    def tensor(self, *args, **kwargs):
        ret = NotCollate()
        if isinstance(self._data, np.ndarray):
            ret._data = torch.as_tensor(self._data, *args, **kwargs)
        else:
            ret._data = self._data
        return ret
    
    @property
    def data(self):
        return self._data
    
    def __getitem__(self, key: Union[int, slice]) -> Any:
        return self._data[key]
    
    def __len__(self) -> int:
        return len(self._data)
    
    def __iter__(self):
        raise NotImplementedError('Object is not iterable!')

    def __str__(self) -> str:
        s = self.__class__.__name__ + '('
        s += 'len(data)={}'.format(len(self))
        s += ')'
        return s

    __repr__ = __str__