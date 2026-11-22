import torch
import numpy as np
from collections.abc import Mapping, Sequence
import pointcept
from src.data.utils.point_collate import NotCollate
from src.data.utils.instances import Instances
from pointcept.datasets.transform import index_operator
import torch_geometric
from torch_scatter import scatter_mean, scatter_add
import scipy.interpolate as interpolate
import scipy.ndimage as ndimage


# Adapted from https://github.com/pointcept/pointcept
class ToTensor(object):
    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, str):
            # note that str is also a kind of sequence, judgement should before sequence
            return data
        elif isinstance(data, int):
            return torch.LongTensor([data])
        elif isinstance(data, float):
            return torch.FloatTensor([data])
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, bool):
            return torch.from_numpy(data)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.int8):
            return torch.from_numpy(data).to(torch.int8)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.int16):
            return torch.from_numpy(data).to(torch.int16)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        elif isinstance(data, Mapping):
            result = {sub_key: self(item) for sub_key, item in data.items()}
            return result
        elif isinstance(data, Sequence):
            result = [self(item) for item in data]
            return result
        elif isinstance(data, NotCollate):
            return data.tensor()
        elif isinstance(data, Instances):
            return data.tensor()
        else:
            return data


class NormalizeCoord(object):
    def __init__(self, copy=True):
        self.copy = copy
        
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            coord_norm = data_dict["coord"] - data_dict["coord"].mean(0)
            m = np.max(np.linalg.norm(coord_norm, axis=1))
            coord_norm /= m
            if self.copy:
                data_dict["coord_norm"] = coord_norm
            else:
                data_dict["coord"] = coord_norm
        return data_dict


class MeanCoord(object):
    def __init__(self):
        pass
        
    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            data_dict["coord"] = data_dict["coord"] - data_dict["coord"].mean(0)
        return data_dict


class SkewCoord(object):
    def __init__(self, p=0.95, std=0.1):
        self.p = p
        self.std = std

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            if np.random.rand() < self.p:
                shear = np.random.randn(6) * self.std
                shear_matrix = np.array([[1, shear[0], shear[1]],
                                         [shear[2], 1, shear[3]],
                                         [shear[4], shear[5], 1]])
                data_dict["coord"] = np.matmul(data_dict["coord"], shear_matrix)

                if "normal" in data_dict:
                    data_dict["normal"] = np.matmul(data_dict["normal"], shear_matrix)
                    
        return data_dict
    
    
class ElasticDistortion(object):
    def __init__(self, distortion_params=[0.12, 0.8]):
        # distortion_params: [granularity, magnitude] in meters
        # granularity: spacing of the noise grid, magnitude: scale of the displacement
        self.granularity, self.magnitude = distortion_params
        assert self.granularity > 0, f"granularity must be > 0, got {self.granularity}"

    def __call__(self, data_dict):
        """Elastic distortion (from point group, SPFormer)

        Works directly on the metric "coord": the noise grid is built in meters.
        """

        xyz = data_dict["coord"]

        blur0 = np.ones((3, 1, 1)).astype('float32') / 3
        blur1 = np.ones((1, 3, 1)).astype('float32') / 3
        blur2 = np.ones((1, 1, 3)).astype('float32') / 3

        # number of noise grid nodes per axis
        bb = (np.abs(xyz).max(0) // self.granularity).astype(np.int32) + 3
        noise = [np.random.randn(bb[0], bb[1], bb[2]).astype('float32') for _ in range(3)]
        noise = [ndimage.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        noise = [ndimage.convolve(n, blur0, mode='constant', cval=0) for n in noise]
        noise = [ndimage.convolve(n, blur1, mode='constant', cval=0) for n in noise]
        noise = [ndimage.convolve(n, blur2, mode='constant', cval=0) for n in noise]
        ax = [np.linspace(-(b - 1) * self.granularity, (b - 1) * self.granularity, b) for b in bb]
        interp = [interpolate.RegularGridInterpolator(ax, n, bounds_error=0, fill_value=0) for n in noise]

        def g(xyz_):
            return np.hstack([i(xyz_)[:, None] for i in interp])

        data_dict["coord"] = xyz + g(xyz) * self.magnitude
        return data_dict


class Copy(object):
    def __init__(self, key, to=None):
        self.key = key
        self.to = to
    def __call__(self, data_dict):
        if self.key in data_dict.keys():
            to = self.to if self.to is not None else self.key + "_copy"
            data_dict[to] = data_dict[self.key].copy()
        return data_dict


class ScaleCoord(object):
    def __init__(self, scale=50):
        self.scale = scale
        
    def __call__(self, data_dict):
        if "coord" in data_dict:
            data_dict["coord"] = data_dict["coord"] * self.scale
        return data_dict
    

class SingleChromaticJitter(object):
    def __init__(self, std=0.1):
        self.std = std

    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            data_dict["color"] += np.random.randn(3) * self.std
        return data_dict

    
class NormalizeColor(object):
    def __init__(self, min=-1.0, max=1.0):
        self.min = min
        self.max = max

    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            if data_dict["color"].max() > 1.0:
                data_dict["color"] /= 255.0
            data_dict["color"] = data_dict["color"] * (self.max - self.min) + self.min
        return data_dict
    

# Adapted from https://github.com/pointcept/pointcept
class GridSample(pointcept.datasets.transform.GridSample):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        train=True,
        return_inverse=True,
        return_grid_coord=True
    ):
        super().__init__(
            grid_size=grid_size,
            hash_type=hash_type,
            mode="train" if train else "test",
            return_inverse=return_inverse,
            return_grid_coord=return_grid_coord,
        )
        self.train = train

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        # Still fullsize here
        # Inverse: p2v map but sorted!
        
        # Original points:     [p0, p1, p2, p3, p4]
        # After sorting:       [p2, p0, p4, p1, p3]  (grouped by voxel)
        #                       \_v0_/  \_v1_/ \v2/
        # idx_sort =           [ 2,  0,  4,  1,  3]   # maps sorted -> original
        # inverse (sorted):    [ 0,  0,  1,  1,  2]   # voxel ID for each sorted point
        #                      [ 0,  1,  0,  2,  1]
        
        if self.train:
            # Random sample one point in each voxel
            # and return the unique points' indices in original data
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            data_dict = index_operator(data_dict, idx_unique)
            
        if self.return_inverse:
            data_dict["inverse"] = np.zeros_like(inverse)
            data_dict["inverse"][idx_sort] = inverse
            
        if not self.train:
            # Scatter mean over each voxel
            if data_dict.get("grid_pool_mean_index_keys", []) is not None:
                for key in data_dict.get("grid_pool_mean_index_keys", []):
                    data_dict[key] = scatter_mean(torch.as_tensor(data_dict[key]), torch.as_tensor(data_dict["inverse"]), dim=0).numpy()
            
            # Scatter majority over each voxel
            if data_dict.get("grid_pool_majority_index_keys", []) is not None:
                inverse = data_dict["inverse"]
                inverse_t = torch.as_tensor(inverse, dtype=torch.long)
                for key in data_dict["grid_pool_majority_index_keys"]:
                    labels = data_dict[key]
                    
                    # Convert to tensors
                    labels_t = torch.as_tensor(labels, dtype=torch.long)
                    labels_bias = labels_t.min()
                    labels_t -= labels_bias
                    
                    num_cells = inverse_t.max() + 1
                    num_classes = labels_t.max() + 1
                    
                    # One-hot encode labels: (N,) -> (N, num_classes)
                    one_hot = torch_geometric.utils.one_hot(labels_t, num_classes=num_classes, dtype=torch.int16)
                    
                    # Sum votes per grid cell: (N, num_classes) -> (num_cells, num_classes)
                    vote_counts = scatter_add(one_hot, inverse_t, dim=0, dim_size=num_cells)
                    
                    # Majority label per grid cell: (num_cells,)
                    # Warning: if tie, return the first max label ("instance" <-> "label" alignment issues)
                    majority_labels = vote_counts.argmax(dim=1)
                    majority_labels += labels_bias
                    data_dict[key] = majority_labels.numpy()
            
            # get unique grid coord
            # first point in each voxel
            idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1])
            idx_unique = idx_sort[idx_select]
        
        if self.return_grid_coord:
            data_dict["coord_grid"] = grid_coord[idx_unique]
                    
        return data_dict
    
    
class GridSuperpoint(object):
    def __init__(self, patch_size=0.5, key="coord"):
        self.patch_size = patch_size
        self.key = key

    def __call__(self, data_dict):
        if self.key in data_dict.keys():
            grid_coord = np.floor(data_dict[self.key] / np.array(self.patch_size)).astype(int)
            hash_key = GridSample.ravel_hash_vec(grid_coord)
            _, data_dict["superpoint"] = np.unique(hash_key, return_inverse=True)
        return data_dict
