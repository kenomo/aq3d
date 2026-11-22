import numpy as np
import math

from pointcept.datasets.transform import index_operator


class CoordAugmentation(object):
    def __init__(self, jitter=True, flip=True, rot=True):
        self.jitter = jitter
        self.flip = flip
        self.rot = rot
        
    def __call__(self, data_dict):
        if "coord" in data_dict:
            m = np.eye(3)
            if self.jitter:
                m += np.random.randn(3, 3) * 0.1
            if self.flip:
                m[0][0] *= np.random.randint(0, 2) * 2 - 1  # flip x randomly
            if self.rot:
                theta = np.random.rand() * 2 * math.pi
                m = np.matmul(
                    m,
                    [[math.cos(theta), math.sin(theta), 0], [-math.sin(theta), math.cos(theta), 0], [0, 0, 1]] # rotation
                )
            data_dict["coord"] = np.matmul(data_dict["coord"], m)
            if "normal" in data_dict:
                data_dict["normal"] = np.matmul(data_dict["normal"], m)
        return data_dict


class Crop(object):
    def __init__(self, spatial_shape=10.0, point_max=250000):
        self.spatial_shape = spatial_shape
        self.point_max = point_max

    def __call__(self, data_dict):
        """Crop from (from point group, SPFormer)
        """
        
        xyz = data_dict["coord"].copy()
        shift_offset = xyz.min(0)
        xyz = xyz - shift_offset
        
        xyz_offset = xyz.copy()
        valid_idxs = xyz_offset.min(1) >= 0
        assert valid_idxs.sum() == xyz.shape[0]
        if valid_idxs.sum() <= self.point_max:
            return data_dict

        full_scale = np.array([self.spatial_shape] * 3)
        room_range = xyz.max(0) - xyz.min(0)
        while valid_idxs.sum() > self.point_max:
            offset = np.clip(full_scale - room_range + 0.001, None, 0) * np.random.rand(3)
            xyz_offset = xyz + offset
            valid_idxs = (xyz_offset.min(1) >= 0) * ((xyz_offset < full_scale).sum(1) == 3)
            full_scale[:2] -= 0.50
        
        data_dict["coord"] = xyz_offset + shift_offset
        data_dict = index_operator(data_dict, valid_idxs)
        return data_dict