# Adapted from https://github.com/jonasschult/mask3d

from pathlib import Path
import numpy as np
import pandas as pd
import fire
import open3d as o3d
from natsort import natsorted
from loguru import logger
from joblib import Parallel, delayed

from datasets.base_preprocessing import BasePreprocessing
from datasets.utils import save_data


class S3DIS3DPreprocessing(BasePreprocessing):

    def __init__(
        self,
        raw_dir: str = "./data/s3dis/raw/Stanford3dDataset_v1.2",
        processed_dir: str = "./data/s3dis/processed",
        areas: tuple = (1, 2, 3, 4, 5, 6),
        n_jobs: int = -1,
        max_samples: int = -1,
        normal_knn: int = 30,
    ):
        super().__init__(raw_dir, processed_dir, ("train", "val"), n_jobs, max_samples)

        if not isinstance(areas, (list, tuple)):
            areas = [areas]
        self.areas = [f"Area_{a}" for a in areas]
        self.normal_knn = normal_knn

        self.class_map = {
            "ceiling": 0,
            "floor": 1,
            "wall": 2,
            "beam": 3,
            "column": 4,
            "window": 5,
            "door": 6,
            "table": 7,
            "chair": 8,
            "sofa": 9,
            "bookcase": 10,
            "board": 11,
            "clutter": 12,
            "stairs": 12,  # stairs are also mapped to clutter
        }

        self.color_map = [
            [0, 255, 0],  # ceiling
            [0, 0, 255],  # floor
            [0, 255, 255],  # wall
            [255, 255, 0],  # beam
            [255, 0, 255],  # column
            [100, 100, 255],  # window
            [200, 200, 100],  # door
            [170, 120, 200],  # table
            [255, 0, 0],  # chair
            [200, 100, 100],  # sofa
            [10, 200, 100],  # bookcase
            [200, 200, 200],  # board
            [50, 50, 50],  # clutter
        ]

        self.create_label_database()

        self.files = {}
        for area in self.areas:
            # room folders, e.g. Area_1/office_1 (skips .DS_Store and alignment angle files)
            self.files[area] = natsorted(
                [p for p in (self.raw_dir / area).iterdir() if p.is_dir()],
                key=lambda p: p.name,
            )

            # limit number of samples if max_samples is set
            if self.max_samples > 0:
                self.files[area] = self.files[area][:self.max_samples]


    @logger.catch
    def preprocess(self):
        for area in self.areas:
            logger.info(f"Tasks for {area}: {len(self.files[area])}.")

            parallel_results = Parallel(n_jobs=self.n_jobs, verbose=10)(
                delayed(self.process_scene)(file, area)
                for file in self.files[area]
            )
            database = list(parallel_results)

            database_path = self.processed_dir / f"{area}_database.yaml"
            self._save_yaml(database_path, database)


    def create_label_database(self):
        label_database = {}
        for class_id, color in enumerate(self.color_map):
            # first class name mapped to this id (stairs -> clutter is skipped)
            class_name = next(k for k, v in self.class_map.items() if v == class_id)
            label_database[class_id] = {
                "color": color,
                "name": class_name,
                "semantic": True,
                "instance": True,
            }

        self._save_yaml(self.processed_dir / "label_database.yaml", label_database)
        return label_database


    def process_scene(self, filepath, area):
        room = filepath.name
        sample = {
            "name": f"{area}_{room}",
            "area": area,
            "filepath_data": None,
            "filepath_faces": None,
            "length": -1,
        }

        # each annotation file is one instance, e.g. Annotations/chair_3.txt
        coords, colors, labels, instances = [], [], [], []
        annotations = natsorted((filepath / "Annotations").glob("*.txt"), key=lambda p: p.name)
        for annotation in annotations:
            class_name = annotation.name.split("_")[0]
            if class_name not in self.class_map:
                logger.warning(f"Unknown class '{class_name}' in {annotation}, skipping.")
                continue

            points = self._read_points(annotation)
            instance_id = len(instances)
            coords.append(points[:, :3])
            colors.append(points[:, 3:6])
            labels.append(np.full(len(points), self.class_map[class_name], dtype=np.float32))
            instances.append(np.full(len(points), instance_id, dtype=np.float32))

        coords = np.concatenate(coords)
        colors = np.concatenate(colors) / 255.0
        labels = np.concatenate(labels)
        instances = np.concatenate(instances)
        sample["length"] = len(coords)

        # the annotations should cover all points of the room point cloud
        room_length = self._count_lines(filepath / f"{room}.txt")
        if room_length != len(coords):
            logger.warning(f"Number of points does not match for {area}/{room}: {len(coords)} (annotations) vs. {room_length} (room).")

        normals = self._estimate_normals(coords, self.normal_knn)

        # prepare for exporting
        processed_filepath = self.processed_dir / area / room
        processed_filepath.mkdir(parents=True, exist_ok=True)

        # coord, color, normal, label, instance
        data = np.hstack((coords, colors, normals, labels[:, np.newaxis], instances[:, np.newaxis])).astype(np.float32)
        sample = save_data(processed_filepath, sample, "data", data)
        return sample


    @staticmethod
    def _read_points(filepath):
        # X Y Z R G B per line, much faster than np.loadtxt
        points = pd.read_csv(filepath, sep=r"\s+", header=None, dtype=np.float32).to_numpy()
        if points.shape[1] != 6:
            raise ValueError(f"Expected 6 columns (XYZRGB) in {filepath}, got {points.shape[1]}.")
        return points


    @staticmethod
    def _estimate_normals(coords, knn):
        # estimate normals (requires open3d >= 0.19 with numpy 2.x) and orient them towards the room center
        coords = coords.astype(np.float64)
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(coords))
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=knn))
        pcd.orient_normals_towards_camera_location(coords.mean(axis=0))
        return np.asarray(pcd.normals, dtype=np.float32)


    @staticmethod
    def _count_lines(filepath):
        count = 0
        with open(filepath, "rb") as f:
            while chunk := f.read(2**20):
                count += chunk.count(b"\n")
        return count


if __name__ == "__main__":
    fire.Fire(S3DIS3DPreprocessing)