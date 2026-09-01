import numpy as np
import math
import scipy.interpolate as interpolate
import scipy.ndimage as ndimage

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
    
    
class ElasticDistortion(object):
    def __init__(self, distortion_params=[6, 40], grid_size=0.0):
        self.distortion_params = distortion_params
        self.grid_size = grid_size

    def __call__(self, data_dict):
        """Elastic distortion (from point group, SPFormer)
        """
        
        xyz = data_dict["coord"].copy()
        xyz /= self.grid_size
        
        blur0 = np.ones((3, 1, 1)).astype('float32') / 3
        blur1 = np.ones((1, 3, 1)).astype('float32') / 3
        blur2 = np.ones((1, 1, 3)).astype('float32') / 3

        bb = (np.abs(xyz).max(0).astype(np.int32) // self.distortion_params[0] + 3).astype(np.int32)
        noise = [np.random.randn(bb[0], bb[1], bb[2]).astype('float32') for _ in range(3)]
        noise = [ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.filters.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        ax = [np.linspace(-(b - 1) * self.distortion_params[0], (b - 1) * self.distortion_params[0], b) for b in bb]
        interp = [interpolate.RegularGridInterpolator(ax, n, bounds_error=0, fill_value=0) for n in noise]

        def g(xyz_):
            return np.hstack([i(xyz_)[:, None] for i in interp])

        xyz = xyz + g(xyz) * self.distortion_params[1]

        data_dict["coord"] = xyz * self.grid_size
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