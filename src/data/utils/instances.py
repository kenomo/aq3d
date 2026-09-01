import torch
from numpy import ndarray
from typing import Any, Dict, Union


class Instances:

    def __init__(self, num_points: int, num_instances: int, **kwargs: Any):
        """
        Args:
            num_points: number of points of the scene.
            num_instances: number of instances in the scene.
            kwargs: fields to add to this `Instances`.
        """
        self._num_points = num_points
        self._num_instances = num_instances
        
        self._points_fields: Dict[str, Any] = {}
        self._instances_fields: Dict[str, Any] = {}
        self._other_fields: Dict[str, Any] = {}
        
        for k, v in kwargs.items():
            self.set(k, v)

    @property
    def num_points(self) -> int:
        return self._num_points
    
    @property
    def num_instances(self) -> int:
        return self._num_instances

    def __getstate__(self) -> Dict[str, Any]:
        """
        Support for pickle serialization.
        Returns the object's state as a dictionary.
        """
        return {
            '_num_points': self._num_points,
            '_num_instances': self._num_instances,
            '_points_fields': self._points_fields,
            '_instances_fields': self._instances_fields,
            '_other_fields': self._other_fields            
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """
        Support for pickle deserialization.
        Restores the object's state from a dictionary.
        """
        self._num_points = state['_num_points']
        self._num_instances = state['_num_instances']
        self._points_fields = state['_points_fields']
        self._instances_fields = state['_instances_fields']
        self._other_fields = state['_other_fields']

    def __setattr__(self, name: str, val: Any) -> None:
        if name.startswith('_'):
            super().__setattr__(name, val)
        else:
            self.set(name, val)
    
    def __getattr__(self, name: str) -> Any:
        if hasattr(self, '_points_fields') and name in self._points_fields:
            return self._points_fields[name]
        if hasattr(self, '_instances_fields') and name in self._instances_fields:
            return self._instances_fields[name]
        if hasattr(self, '_other_fields') and name in self._other_fields:
            return self._other_fields[name]
        raise AttributeError("Cannot find field '{}'.".format(name))

    def set(self, name: str, value: Any) -> None:
        data_len = len(value)
        if data_len == self._num_points:
            self._points_fields[name] = value
        elif data_len == self._num_instances:
            self._instances_fields[name] = value
        else:
            self._other_fields[name] = value

    def has(self, name: str) -> bool:
        return name in self._points_fields or name in self._instances_fields or name in self._other_fields

    def remove(self, name: str) -> None:
        if name in self._points_fields:
            del self._points_fields[name]
        elif name in self._instances_fields:
            del self._instances_fields[name]
        elif name in self._other_fields:
            del self._other_fields[name]
        else:
            raise AttributeError("Cannot find field '{}'.".format(name))

    def get(self, name: str) -> Any:
        if name in self._points_fields:
            return self._points_fields[name]
        if name in self._instances_fields:
            return self._instances_fields[name]
        if name in self._other_fields:
            return self._other_fields[name]
        raise AttributeError("Cannot find field '{}'.".format(name))

    def get_points_fields(self) -> Dict[str, Any]:
        return self._points_fields
    
    def get_instances_fields(self) -> Dict[str, Any]:
        return self._instances_fields

    def get_other_fields(self) -> Dict[str, Any]:
        return self._other_fields

    # Tensor-like methods
    def to(self, *args: Any, **kwargs: Any) -> 'Instances':
        ret = Instances(self._num_points, self._num_instances)
        for k, v in self._points_fields.items():
            if hasattr(v, 'to'):
                v = v.to(*args, **kwargs)
            ret.set(k, v)
        for k, v in self._instances_fields.items():
            if hasattr(v, 'to'):
                v = v.to(*args, **kwargs)
            ret.set(k, v)
        for k, v in self._other_fields.items():
            if hasattr(v, 'to'):
                v = v.to(*args, **kwargs)
            ret.set(k, v)
        return ret

    def cuda(self, *args: Any, **kwargs: Any) -> 'Instances':
        return self.to("cuda", *args, **kwargs)

    def cpu(self, *args: Any, **kwargs: Any) -> 'Instances':
        return self.to("cpu", *args, **kwargs)
    
    def numpy(self, *args: Any, **kwargs: Any) -> 'Instances':
        ret = Instances(self._num_points, self._num_instances)
        for k, v in self._points_fields.items():
            if hasattr(v, 'numpy'):
                v = v.numpy(*args, **kwargs)
            ret.set(k, v)
        for k, v in self._instances_fields.items():
            if hasattr(v, 'numpy'):
                v = v.numpy(*args, **kwargs)
            ret.set(k, v)
        for k, v in self._other_fields.items():
            if hasattr(v, 'numpy'):
                v = v.numpy(*args, **kwargs)
            ret.set(k, v)
        return ret
    
    def tensor(self, *args: Any, **kwargs: Any) -> 'Instances':
        ret = Instances(self._num_points, self._num_instances)
        for k, v in self._points_fields.items():
            # v = torch.tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            # v = v.from_numpy(v) if isinstance(v, ndarray) else v
            v = torch.as_tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            ret.set(k, v)
        for k, v in self._instances_fields.items():
            # v = torch.tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            # v = v.from_numpy(v) if isinstance(v, ndarray) else v
            v = torch.as_tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            ret.set(k, v)
        for k, v in self._other_fields.items():
            # v = torch.tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            # v = v.from_numpy(v) if isinstance(v, ndarray) else v
            v = torch.as_tensor(v, *args, **kwargs) if isinstance(v, ndarray) else v
            ret.set(k, v)
        return ret
    
    def __getitem__(self, item: Union[int, slice, torch.BoolTensor]) -> 'Instances':
        if type(item) == int:
            if item >= len(self) or item < -len(self):
                raise IndexError('Instances index out of range!')
            else:
                item = slice(item, None, len(self))

        ret = Instances(self._num_points, self._num_instances)
        for k, v in self._instances_fields.items():
            ret.set(k, v[item])
        for k, v in self._points_fields.items():
            ret.set(k, v)
        for k, v in self._other_fields.items():
            ret.set(k, v)
        return ret

    def __len__(self) -> int:
        return self._num_instances

    def __iter__(self):
        raise NotImplementedError('Object is not iterable!')

    def __str__(self) -> str:
        s = self.__class__.__name__ + '('
        s += 'num_instances={}, '.format(len(self))
        s += 'num_points={}, '.format(self._num_points)
        s += 'instances fields=[{}], '.format(', '.join((f'{k}: {v.shape if hasattr(v, "shape") else len(v)}' for k, v in self._instances_fields.items())))
        s += 'points fields=[{}])'.format(', '.join((f'{k}: {v.shape if hasattr(v, "shape") else len(v)}' for k, v in self._points_fields.items())))
        s += 'other fields=[{}])'.format(', '.join((f'{k}: {v.shape if hasattr(v, "shape") else len(v)}' for k, v in self._other_fields.items())))
        return s

    __repr__ = __str__
