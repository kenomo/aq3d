# Adapted from https://github.com/pointcept/pointcept

import json
from pathlib import Path
import numpy as np
import pandas as pd
import fire
import open3d as o3d
from loguru import logger
from joblib import Parallel, delayed
from collections import OrderedDict

from datasets.base_preprocessing import BasePreprocessing
from datasets.utils import save_data


class Scannetpp3DPreprocessing(BasePreprocessing):
    
    def __init__(
        self,
        raw_dir: str = "./data/scannetpp/raw",
        processed_dir: str = "./data/scannetpp/processed",
        modes: tuple = ("train", "val", "test"),
        n_jobs: int = -1,
        max_samples: int = -1,
        ignore_index: int = -1,
    ):
        super().__init__(raw_dir, processed_dir, modes, n_jobs, max_samples)

        self.ignore_index = ignore_index
        self.create_label_database()
        
        for mode in self.modes:
            if mode == "train":
                split_file = "nvs_sem_train.txt"
            elif mode == "val":
                split_file = "nvs_sem_val.txt"
            else:
                split_file = "sem_test.txt"
                
            split_path = Path(self.raw_dir) / "splits" / split_file
            if split_path.exists():
                scenes = np.loadtxt(split_path, dtype=str)
                # store relative filepath to the scans folder
                self.files[mode] = [Path("data") / scene / "scans" for scene in scenes]
            else:
                self.files[mode] = []
            
            # limit number of samples if max_samples is set
            if self.max_samples > 0:
                self.files[mode] = self.files[mode][:self.max_samples]

    @logger.catch
    def preprocess(self):
        for mode in self.modes:
            database = []
            logger.info(f"Tasks for {mode}: {len(self.files[mode])}.")
            
            parallel_results = Parallel(n_jobs=self.n_jobs, verbose=10)(
                delayed(self.process_scene)(file, mode)
                for file in self.files[mode]
            )
            for sample in parallel_results:
                database.append(sample)
                
            database_path = self.processed_dir / f"{mode}_database.yaml"
            self._save_yaml(database_path, database)

    def create_label_database(self):
        semantic_class_list_path = Path(self.raw_dir) / "metadata" / "semantic_benchmark" / "top100.txt"
        if not semantic_class_list_path.exists():
            logger.warning(f"Could not find semantic class list: {semantic_class_list_path}")
            return {}
        
        instance_class_list_path = Path(self.raw_dir) / "metadata" / "semantic_benchmark" / "top100_instance.txt"
        if not instance_class_list_path.exists():
            logger.warning(f"Could not find instance class list: {instance_class_list_path}")
            return {}
            
        semantic_class_names = np.loadtxt(
            semantic_class_list_path,
            dtype=str,
            delimiter=".",
        )
        instance_class_names = np.loadtxt(
            instance_class_list_path,
            dtype=str,
            delimiter=".",
        )
        
        # label mapping from map_benchmark.csv
        map_benchmark_path = Path(self.raw_dir) / "metadata" / "semantic_benchmark" / "map_benchmark.csv"
        map_benchmark = pd.read_csv(map_benchmark_path)
        
        # create a dict with classes to be mapped
        # classes that don't have mapping are entered as x->x
        # otherwise x->y
        label_mapping = OrderedDict()

        for _, row in map_benchmark.iterrows():
            class_name = row["class"]
            map_target = row["semantic_map_to"]

            # map to None or some other label -> don't add this class to the label list
            try:
                if len(map_target) > 0:
                    # map to None -> don't use this class
                    if map_target == "None":
                        pass
                    else:
                        # map to something else -> use this class
                        label_mapping[class_name] = map_target
            except TypeError:
                # nan values -> no mapping, keep label as is
                if class_name not in label_mapping:
                    label_mapping[class_name] = class_name
        
        self.label_mapping = label_mapping
        self.class2idx = {class_name: idx for idx, class_name in enumerate(semantic_class_names)}
        
        # create label database
        label_database = {}
        for idx, class_name in enumerate(semantic_class_names):
            label_database[idx] = {
                "name": "_".join(class_name.item().split(" ")),
                "semantic": True,
                "instance": class_name in instance_class_names,
            }
        
        self._save_yaml(self.processed_dir / "label_database.yaml", label_database)
        return label_database

    def process_scene(self, filepath, mode):
        
        scene_name = filepath.parent.name
        sample = {
            "name": scene_name,
            "filepath_data": None,
            "filepath_faces": None,
            "length": -1,
        }

        scene_path = self.raw_dir / filepath
        mesh_path = scene_path / "mesh_aligned_0.05.ply"
        
        # load mesh vertices and colors
        try:
            mesh = o3d.io.read_triangle_mesh(str(mesh_path))
            mesh.compute_vertex_normals(normalized=True)
        except Exception as e:
            logger.error(f"Error loading mesh for scene {scene_name}: {e}")
            return sample
        
        coord = np.array(mesh.vertices).astype(np.float32)
        color = np.array(mesh.vertex_colors).astype(np.float32)
        normal = np.array(mesh.vertex_normals).astype(np.float32)
        
        sample["length"] = len(coord)
                
        # prepare for exporting
        processed_filepath = self.processed_dir / mode / sample["name"]
        processed_filepath.mkdir(parents=True, exist_ok=True)
        
        faces = np.asarray(mesh.triangles, dtype=np.uint32)
        sample = save_data(processed_filepath, sample, "faces", faces)
        
        # process ground truth data
        if mode in ["train", "val"]:
            segs_path = scene_path / "segments.json"
            anno_path = scene_path / "segments_anno.json"
            
            try:
                with open(segs_path) as f:
                    segments = json.load(f)
                with open(anno_path) as f:
                    anno = json.load(f)
            except Exception as e:
                logger.error(f"Error loading segments or annotations for scene {scene_name}: {e}")
                return sample
            
            seg_indices = np.array(segments["segIndices"], dtype=np.uint32)
            num_vertices = len(seg_indices)
            assert num_vertices == len(coord)
            
            semantic_gt = np.ones((num_vertices, 3), dtype=np.int16) * self.ignore_index
            instance_gt = np.ones((num_vertices, 3), dtype=np.int16) * self.ignore_index
            instance_size = np.ones((num_vertices, 3), dtype=np.float32) * np.inf
            labels_used = np.zeros(num_vertices, dtype=np.int16)

            for instance in anno["segGroups"]:
                label = instance["label"]
                # remap label
                mapped_label = self.label_mapping.get(label, None)
                label_index = self.class2idx.get(mapped_label, self.ignore_index)
                
                if label_index == self.ignore_index:
                    continue
                    
                mask = np.isin(seg_indices, instance["segments"]) & (labels_used < 3)
                size = mask.sum()
                if size == 0:
                    continue
                    
                label_position = labels_used[mask]
                semantic_gt[mask, label_position] = label_index
                instance_gt[mask, label_position] = instance["objectId"]
                instance_size[mask, label_position] = size
                labels_used[mask] += 1
                
            # major label is the label of smallest instance for each vertex
            mask = labels_used > 1
            if mask.sum() > 0:
                major_label_position = np.argmin(instance_size[mask], axis=1)
                
                major_semantic_label = semantic_gt[mask, major_label_position]
                semantic_gt[mask, major_label_position] = semantic_gt[:, 0][mask]
                semantic_gt[:, 0][mask] = major_semantic_label
                
                major_instance_label = instance_gt[mask, major_label_position]
                instance_gt[mask, major_label_position] = instance_gt[:, 0][mask]
                instance_gt[:, 0][mask] = major_instance_label
                
            # keep only the first (major) label
            data = np.hstack((coord, color, normal, semantic_gt[:, [0]], instance_gt[:, [0]]))

        else:
            data = np.hstack((coord, color, normal))

        sample = save_data(processed_filepath, sample, "data", data)
        return sample

if __name__ == "__main__":
    fire.Fire(Scannetpp3DPreprocessing)