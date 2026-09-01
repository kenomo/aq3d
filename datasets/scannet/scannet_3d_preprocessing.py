# Adapted from https://github.com/jonasschult/mask3d

from pathlib import Path
import numpy as np
import pandas as pd
import fire
from natsort import natsorted
from loguru import logger
from joblib import Parallel, delayed
from pathlib import Path
import numpy as np

from datasets.base_preprocessing import BasePreprocessing
from datasets.utils import save_data, load_ply


class Scannet3DPreprocessing(BasePreprocessing):
    
    def __init__(
        self,
        raw_dir: str = "./data/scannet/raw",
        processed_dir: str = "./data/scannet/processed",
        modes: tuple = ("train", "val", "test"),
        n_jobs: int = -1,
        scannet200: bool = False,
        max_samples: int = -1,
    ):
        super().__init__(raw_dir, processed_dir, modes, n_jobs, max_samples)

        self.scannet200 = scannet200

        self.label_mapping = pd.read_csv(
            self.raw_dir / "scannetv2-labels.combined.tsv",
            sep="\t",
            header=0,
        )

        if self.scannet200:
            self.create_label_database_200()
        else:
            self.create_label_database_20()
        
        for mode in self.modes:
            with open(Path("datasets/scannet/ScanNet/Tasks/Benchmark") / (f"scannetv2_{mode}.txt")) as f:
                # -1 since last line is empty
                split_file = f.read().split("\n")[:-1]

            scans_folder = "scans_test" if mode == "test" else "scans"
            filepaths = []
            for scene in split_file:
                filepaths.append(Path(scans_folder) / scene)
            self.files[mode] = natsorted(filepaths)
            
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

        self.fix_bugs_in_labels(self.processed_dir / "train_database.yaml")

    def create_label_database_200(self):
        
        from datasets.scannet.ScanNet.BenchmarkScripts.ScanNet200.scannet200_constants import (
            VALID_CLASS_IDS_200, # equals id from label_mapping
            SCANNET_COLOR_MAP_200,
            CLASS_LABELS_200,
        )
        from datasets.scannet.ScanNet.BenchmarkScripts.ScanNet200.scannet200_splits import (
            HEAD_CATS_SCANNET_200,
            COMMON_CATS_SCANNET_200,
            TAIL_CATS_SCANNET_200,
        )
        
        label_database = {}
        for row_id, class_id in enumerate(VALID_CLASS_IDS_200):
            label_database[class_id] = {
                "color": tuple([int(c) for c in SCANNET_COLOR_MAP_200[class_id]]),
                "name": CLASS_LABELS_200[row_id],
                "semantic": True,
                "instance": True,
            }
        
        for cls in label_database.values():
            if cls["name"] in HEAD_CATS_SCANNET_200:
                cls["split"] = "head"
            elif cls["name"] in COMMON_CATS_SCANNET_200:
                cls["split"] = "common"
            elif cls["name"] in TAIL_CATS_SCANNET_200:
                cls["split"] = "tail"
            else:
                raise ValueError(f"Class {cls['name']} not found in any split.")
            cls["name"] = cls["name"].replace(" ", "_")
        
        label_database[1]["instance"] = False # wall is not instance label
        label_database[3]["instance"] = False # floor is not instance label
                    
        self._save_yaml(self.processed_dir / "label_database.yaml", label_database)
        return label_database
        
    def create_label_database_20(self):
        
        # read nyu40 from labels_mapping
        labels = self.label_mapping
        labels = (
            labels[~labels[["nyu40class", "nyu40id"]].duplicated()][
                ["nyu40class", "nyu40id"]
            ]
            .set_index("nyu40id")
            .sort_index()[["nyu40class"]]
            .rename(columns={"nyu40class": "name"})
            .replace(" ", "_", regex=True)
        )

        # get colors for nyu40 - doing this hack because otherwise we have to install imageio
        with open("datasets/scannet/ScanNet/BenchmarkScripts/util.py") as f:
            util = f.read()
            colors = eval("[" + util.split("return [\n")[1])
        colors = colors[1:]
        labels["color"] = colors
        
        # get scannet labels
        with open("datasets/scannet/ScanNet/BenchmarkScripts/3d_evaluation/evaluate_semantic_instance.py") as f:
            lines = f.read().split("\n")
            for l in lines:
                if "VALID_CLASS_IDS" in l:
                    scannet20_instance_labels = l
                    scannet20_instance_labels = scannet20_instance_labels.split("[")[1]
                    scannet20_instance_labels = scannet20_instance_labels.split("]")[0]
                    scannet20_instance_labels = scannet20_instance_labels.split(",")
                    scannet20_instance_labels = [int(x.strip()) for x in scannet20_instance_labels]
                    break
        labels["instance"] = labels.index.map(lambda x: x in scannet20_instance_labels)

        with open("datasets/scannet/ScanNet/BenchmarkScripts/3d_evaluation/evaluate_semantic_label.py") as f:
            lines = f.read().split("\n")
            for l in lines:
                if "VALID_CLASS_IDS" in l:
                    scannet20_semantic_labels = l
                    scannet20_semantic_labels = scannet20_semantic_labels.split("[")[1]
                    scannet20_semantic_labels = scannet20_semantic_labels.split("]")[0]
                    scannet20_semantic_labels = scannet20_semantic_labels.split(",")
                    scannet20_semantic_labels = [int(x.strip()) for x in scannet20_semantic_labels]
                    break
        labels["semantic"] = labels.index.map(lambda x: x in scannet20_semantic_labels)

        label_database = labels.to_dict("index")
        label_database[24]["name"] = "refrigerator" # refridgerator -> refrigerator
        
        # export to yaml
        self._save_yaml(self.processed_dir / "label_database.yaml", label_database)
        return label_database

    def process_scene(self, filepath, mode):
        sample = {
            "name": filepath.name,
            "filepath_data": None,
            "filepath_faces": None,
            "length": -1,
        }

        # reading ply file
        ply_filepath = self.raw_dir / filepath / f"{sample['name']}_vh_clean_2.ply"
        # coords, faces, rgb, normals, None
        coords, faces, rgb, normals, _ = load_ply(ply_filepath)
        sample["length"] = len(coords)
                
        # prepare for exporting
        processed_filepath = self.processed_dir / mode / sample["name"]
        if not processed_filepath.exists():
            processed_filepath.mkdir(parents=True)
        
        sample = save_data(processed_filepath, sample, "faces", faces)
        
        # process ground truth data
        if mode in ["train", "val"]:

            # reading labels information
            labels_filepath = self.raw_dir / filepath / f"{sample['name']}_vh_clean_2.labels.ply"
            labels_coords, labels_faces, _, _, labels = load_ply(labels_filepath)
            if not np.allclose(coords, labels_coords):
                raise ValueError("Files doesn't have same coordinates.")
            if not np.allclose(faces, labels_faces):
                raise ValueError("Files doesn't have same faces.")

            # reading instance database
            instances_db_filepath = self.raw_dir / filepath / f"{sample['name']}.aggregation.json"
            instances_db = self._read_json(instances_db_filepath)
            segments_db_filepath = next((self.raw_dir / filepath).glob("*[0-9].segs.json"))
            segments_db = self._read_json(segments_db_filepath)
            segments = np.array(segments_db["segIndices"])

            # adding instance labels
            instances = np.full(labels.shape, -1)
            if self.scannet200:
                labels = np.zeros_like(labels)
            for instance in instances_db["segGroups"]:
                if sample["name"] == "scene0217_00" and instance["id"] == 31:
                    break
                
                segments_occupied = np.array(instance["segments"])
                occupied_indices = np.isin(segments, segments_occupied)
                instances[occupied_indices] = instance["id"]

                if self.scannet200:
                    # map string label from segGroups to label id from label_mapping
                    label200 = instance["label"]             
                    label_ids = self.label_mapping[
                        self.label_mapping["raw_category"] == label200
                    ]["id"]
                    label_id = (
                        int(label_ids.iloc[0]) if len(label_ids) > 0 else 0
                    )
                    labels[occupied_indices] = label_id
                    
            data = np.hstack((coords, rgb, normals, labels[:, np.newaxis], instances[:, np.newaxis]))

        else:
            # coord, color, normal
            data = np.hstack((coords, rgb, normals))

        sample = save_data(processed_filepath, sample, "data", data)
        
        return sample

    def fix_bugs_in_labels(self, database_path: str):
        if not self.scannet200:
            
            wrong_labels = {
                "scene0270_00": 50,
                "scene0270_02": 50,
                "scene0384_00": 149,
            }
            
            database = self._load_yaml(database_path)
            
            for scene, wrong_label in wrong_labels.items():
                sample = None
                for s in database:
                    if s["name"] == scene:
                        sample = s
                        break
                
                if sample is None:
                    logger.warning(f"Scene {scene} not found in database.")
                    continue
                
                data = np.load(self.processed_dir / sample["filepath_data"])
                faces = np.load(self.processed_dir / sample["filepath_faces"])
                labels = data[:, 9].astype(np.int32)

                logger.info(f"Fixed {scene} with wrong label {wrong_label}.")
                logger.info(f"There are {(labels == wrong_label).sum()} points with wrong label {wrong_label}.")

                mask = labels != wrong_label
                data = data[mask]
                faces = faces[np.all(~np.isin(faces, np.where(labels == wrong_label)), axis=1), :]
                
                np.save(self.processed_dir / sample["filepath_data"], data)
                np.save(self.processed_dir / sample["filepath_faces"], faces)
                

if __name__ == "__main__":
    fire.Fire(Scannet3DPreprocessing)