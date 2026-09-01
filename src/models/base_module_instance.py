import json
import pickle
import shutil
from typing import Any
from abc import ABC, abstractmethod
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn.functional as F
from functools import partial
import hashlib
import time

from src.models.base_module import BaseModule
from src.utils.encoding import rle_decode, rle_encode


class BaseModuleInstance(BaseModule, ABC):

    def __init__(
        self,
        num_classes: int,
        criterion,
        evaluator,
        val_save_intermediate_to_disk: bool = False,
        val_intermediate_chunk_size: int = 10,
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        
        self.num_classes = num_classes
        self.criterion = criterion
        self.evaluator = evaluator
        self.val_data = []
        self.test_data = []
        
        self.test_is_validation = kwargs.get("test_is_validation", False)
        
        self.test_write_dict = kwargs.get("test_write_dict", False)
        self.test_write_prediction = kwargs.get("test_write_prediction", False)
        self.test_write_prediction_topk = kwargs.get("test_write_prediction_topk", 1000)
        self.test_write_path = kwargs.get("test_write_path", None)
        
        self.test_export_scannet = kwargs.get("test_export_scannet", False)
        self.test_export_scannetpp = kwargs.get("test_export_scannetpp", False)
        self.test_export_path = kwargs.get("test_export_path", None)
        
        self.val_save_intermediate_to_disk = val_save_intermediate_to_disk
        self.val_save_intermediate_path = Path("/tmp/" + hashlib.md5(str(time.time()).encode('utf-8')).hexdigest())
        self.val_intermediate_chunk_size = val_intermediate_chunk_size

    def on_train_start(self):
        self.criterion.to(self.device)
        
    def on_validation_start(self):
        torch.cuda.empty_cache()
        if self.val_save_intermediate_to_disk:
            os.makedirs(self.val_save_intermediate_path, exist_ok=True)        
            
    def on_test_start(self):
        if self.test_is_validation:
            self.on_validation_start()
        
        
    def training_step(self, batch):
        loss, loss_dict, _ = self.model_step(batch)

        loss_dict = {f"train/{k}": v for k, v in loss_dict.items() if "layer" not in k}
        self.log_dict(loss_dict, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["idx"]), sync_dist=True)

        return loss
    
    @abstractmethod
    def prediction_step(self, model_out, batch):
        """
        Perform a prediction step on the model (get the APs and RCs).
        """
        pass
    
    def validation_step(self, batch):
        
        with torch.autocast(device_type='cuda', enabled=False):
            _, loss_dict, out = self.model_step(batch)
            step_data = self.prediction_step(out, batch)    
            
            if self.test_write_prediction:
                coord_batch_key = next((k for k in batch.keys() if "coord_full" in k), None)
                batch_offsets = F.pad(batch["offset"], (1, 0))
                batch_offsets_full = F.pad(batch["offset_full"], (1, 0))
                for b in range(len(batch_offsets) - 1):
                    step_data[b]["coord"] = batch[coord_batch_key][batch_offsets_full[b]:batch_offsets_full[b+1]].cpu().numpy()
                    step_data[b]["feat"] = batch["feat"][batch_offsets[b]:batch_offsets[b+1]][batch["inverse"][b]].cpu().numpy()
                
            if self.val_save_intermediate_to_disk:
                for data in step_data:
                    scene_id = data["scene_id"]
                    with open(self.val_save_intermediate_path / f"{scene_id}.pkl", "wb") as f:
                        pickle.dump(data, f)
            else:
                self.val_data.extend(step_data)
        
        loss_dict = {f"val/{k}": v for k, v in loss_dict.items() if "layer" not in k}
        self.log_dict(loss_dict, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["idx"]), sync_dist=True)
        
        return None

    def test_step(self, batch):
        if self.test_is_validation:
            return self.validation_step(batch)
        
        with torch.autocast(device_type='cuda', enabled=False):
            out = self.model_step(batch, mode="test")
            step_data = self.prediction_step(out, batch)
            
            if self.test_write_prediction:
                coord_batch_key = next((k for k in batch.keys() if "coord_full" in k), None)
                batch_offsets = F.pad(batch["offset"], (1, 0))
                batch_offsets_full = F.pad(batch["offset_full"], (1, 0))
                for b in range(len(batch_offsets) - 1):
                    step_data[b]["coord"] = batch[coord_batch_key][batch_offsets_full[b]:batch_offsets_full[b+1]].cpu().numpy()
                    step_data[b]["feat"] = batch["feat"][batch_offsets[b]:batch_offsets[b+1]][batch["inverse"][b]].cpu().numpy()
                    
            self.test_data.extend(step_data)
                    
        return None
        

    def on_train_epoch_end(self):
        torch.cuda.empty_cache()
    
    def on_validation_epoch_end(self):
        
        if self.val_save_intermediate_to_disk:
            
            val_files = list(self.val_save_intermediate_path.glob("*.pkl"))
            val_data = []
            matches = {}
            
            for i in range(len(val_files)):
                with open(val_files[i], "rb") as f:
                    data = pickle.load(f)
                    val_data.append(data)
                
                if (i + 1) % self.val_intermediate_chunk_size == 0 or (i + 1) == len(val_files):
                    matches.update(self.evaluator.associate_chunk(val_data))
                    
                    if self.test_write_prediction and self.test_is_validation:
                        self.write_prediction(val_data)
                    
                    val_data.clear()
                    
            avg_dict = self.evaluator.evaluate_chunks(matches)
                    
        else:
            avg_dict = self.evaluator.evaluate(self.val_data)
            
            if self.test_write_prediction and self.test_is_validation:
                self.write_prediction(self.val_data)
            
        self.val_data.clear()
        
        eval_metrics = {
            "val/all_ap": avg_dict["all_ap"],
            "val/all_ap_50": avg_dict["all_ap_50"],
            "val/all_ap_25": avg_dict["all_ap_25"],
            "val/all_rc": avg_dict["all_rc"],
            "val/all_rc_50": avg_dict["all_rc_50"],
            "val/all_rc_25": avg_dict["all_rc_25"]
        }
        self.log_dict(eval_metrics, sync_dist=True, prog_bar=True)
        
        torch.cuda.empty_cache()
        if self.val_save_intermediate_to_disk:
            shutil.rmtree(self.val_save_intermediate_path)
            
        return avg_dict
    
    
    def write_dict(self, avg_dict=None):
        os.makedirs(self.test_write_path, exist_ok=True)
    
        # when having gt
        if avg_dict is not None:
            file_path = Path(self.test_write_path) / "metrics.txt"
            
            # save overall scene metrics to txt file
            with open(file_path, "w") as f:
                f.write("Dataset Metrics:\n")
                f.write("=" * 20 + "\n")
                for key, value in avg_dict.items():
                    if key != 'classes':
                        f.write(f"{key:<15}: {value:.4f}\n")
                
                f.write("\n\nPer-Class Metrics:\n")
                f.write("=" * 100 + "\n")
                
                if 'classes' in avg_dict:
                    classes_dict = avg_dict['classes']
                    # Get all metric keys from the first class to form headers
                    # e.g., ['ap', 'ap_50', 'ap_25', 'rc', 'rc_50', 'rc_25']
                    first_class = next(iter(classes_dict.values()))
                    headers = list(first_class.keys())
                    
                    # Create format string for rows
                    # Class name width 20, columns width 12
                    header_str = f"{'Class':<20}" + "".join([f"{h:<12}" for h in headers])
                    f.write(header_str + "\n")
                    f.write("-" * len(header_str) + "\n")
                    
                    for class_name, metrics in classes_dict.items():
                        row_str = f"{class_name:<20}" + "".join([f"{metrics.get(h, 0.0):<12.4f}" for h in headers])
                        f.write(row_str + "\n")
                    
                    f.write("=" * 100 + "\n")
            print(f"Metrics saved to {file_path}")

            # save overall scene metrics to json file
            json_path = Path(self.test_write_path) / "metrics.json"
            with open(json_path, "w") as f_json:
                json_dict = {k: v.item() for k, v in avg_dict.items() if k != 'classes'}
                json.dump(json_dict, f_json, indent=4)
            print(f"Metrics saved to {json_path}")
                
    def write_prediction(self, pred_data):
        os.makedirs(self.test_write_path, exist_ok=True)
    
        # save point cloud with predictions
        file_path = Path(self.test_write_path) / "scenes"
        os.makedirs(file_path, exist_ok=True)
        for pred in tqdm(pred_data):
            num_points = pred['coord'].shape[0]
            colors = np.full((num_points, 3), 0.5, dtype=np.float32) # Grey [0.5, 0.5, 0.5]
            
            # sort by score
            pred['prediction_data'].sort(key=lambda x: x['score'], reverse=True)
            
            for i, instance in enumerate(pred['prediction_data']):
                if i >= self.test_write_prediction_topk:
                    break
                
                mask = rle_decode(instance['mask'])
                
                if mask.shape[0] != num_points:
                    print(f"Warning: Mask length {mask.shape[0]} does not match number of points {num_points}. Skipping...")
                    continue
                    
                if mask.sum() == 0:
                    continue
                
                rand_color = np.random.rand(3).astype(np.float32)
                colors[mask.astype(bool)] = rand_color
            
            data = np.hstack([pred['coord'], colors, pred['feat']])
            np.savetxt(file_path / f"{pred['scene_id']}.txt", data, fmt="%.4f")
        

    def on_test_epoch_end(self):
        if self.test_is_validation:
            avg_dict = self.on_validation_epoch_end()
            if self.test_write_dict:
                self.write_dict(avg_dict)
            return
        
        pred_data = self.test_data
        if self.test_write_prediction:
            self.write_prediction(pred_data)
            
        torch.cuda.empty_cache()
    
        if self.test_export_scannet:
            self.export_scannet(pred_data)

        if self.test_export_scannetpp:
            self.export_scannetpp(pred_data)
                
    
    def export_scannet(self, pred_data):
        print(f"Exporting ScanNet submissions to {self.test_export_path}...")
        print(f"Number of masks: {sum([len(data['prediction_data']) for data in pred_data])}")
        
        label_database = self.trainer.datamodule.test_dataset.label_database
        label_to_nyu40id = { label["label"]: nyu40id for nyu40id, label in label_database.items() }
        
        base_path = Path(self.test_export_path)
        masks_path = base_path / "predicted_masks"
        
        os.makedirs(base_path, exist_ok=True)
        os.makedirs(masks_path, exist_ok=True)
        
        for pred in tqdm(pred_data, desc="Exporting ScanNet submissions"):
            scene_id = pred['scene_id']
            scene_pred_file = base_path / f"{scene_id}.txt"
            
            with open(scene_pred_file, "w") as f_scene:
                for inst_idx, instance in enumerate(pred['prediction_data']):
                    # mask decoding
                    mask = rle_decode(instance['mask'])
                    
                    if mask.sum() == 0:
                        continue
                        
                    # label and score
                    label_id = label_to_nyu40id[instance['label']]
                    score = instance["score"]
                    
                    mask_filename = f"{scene_id}_{inst_idx:03d}.txt"
                    rel_mask_path = f"predicted_masks/{mask_filename}"
                    abs_mask_path = masks_path / mask_filename
                    
                    # write mask file (one integer per line) - binary mask, so build bytes directly
                    m = mask.astype(np.uint8)
                    buf = np.empty((m.size, 2), np.uint8)
                    buf[:, 0] = m + ord("0")   # 48 -> '0', 49 -> '1'
                    buf[:, 1] = ord("\n")
                    buf.tofile(abs_mask_path)
                    
                    # add instance line to the main scene text file
                    f_scene.write(f"{rel_mask_path} {label_id} {score:.4f}\n")

    def export_scannetpp(self, pred_data):
        # ScanNet++ 3D instance segmentation submission format:
        #   <export_path>/
        #       |-- <scene_id>.txt                          (one line per predicted instance)
        #       |-- predicted_masks/
        #           |-- <scene_id>_<inst_idx>.json          (RLE mask over the scan mesh vertices)
        #
        # Each line in <scene_id>.txt is space-separated:
        #   predicted_masks/<scene_id>_<inst_idx>.json  <class_label_id>  <confidence>
        #
        # Each JSON mask file is the RLE encoding of the binary vertex mask:
        #   {"length": <num_vertices>, "counts": "<start> <length> <start> <length> ..."}
        print(f"Exporting ScanNet++ submissions to {self.test_export_path}...")
        print(f"Number of masks: {sum([len(data['prediction_data']) for data in pred_data])}")

        label_database = self.trainer.datamodule.test_dataset.label_database
        label_to_class_id = { label["label"]: class_id for class_id, label in label_database.items() }

        base_path = Path(self.test_export_path)
        masks_path = base_path / "predicted_masks"

        os.makedirs(base_path, exist_ok=True)
        os.makedirs(masks_path, exist_ok=True)

        for pred in tqdm(pred_data, desc="Exporting ScanNet++ submissions"):
            scene_id = pred['scene_id']
            scene_pred_file = base_path / f"{scene_id}.txt"

            with open(scene_pred_file, "w") as f_scene:
                for inst_idx, instance in enumerate(pred['prediction_data']):
                    # mask decoding
                    mask = rle_decode(instance['mask'])

                    if mask.sum() == 0:
                        continue

                    # label and score
                    label_id = label_to_class_id[instance['label']]
                    score = instance["score"]

                    mask_filename = f"{scene_id}_{inst_idx:03d}.json"
                    rel_mask_path = f"predicted_masks/{mask_filename}"
                    abs_mask_path = masks_path / mask_filename

                    # write RLE mask as JSON: {"length": N, "counts": "start length ..."} (1-indexed)
                    rle = rle_encode(mask)
                    with open(abs_mask_path, "w") as f_mask:
                        json.dump(rle, f_mask)

                    # add instance line to the main scene text file
                    f_scene.write(f"{rel_mask_path} {label_id} {score:.4f}\n")


    def setup(self, stage: str):
        super().setup(stage)
        
        if self.trainer.datamodule is not None:
            if hasattr(self.trainer.datamodule, "train_dataset"):
                if isinstance(self.evaluator, partial):
                    self.evaluator = self.evaluator(self.trainer.datamodule.train_dataset.label_database)
            elif hasattr(self.trainer.datamodule, "val_dataset"):
                if isinstance(self.evaluator, partial):
                    self.evaluator = self.evaluator(self.trainer.datamodule.val_dataset.label_database)
            elif hasattr(self.trainer.datamodule, "test_dataset"):
                if isinstance(self.evaluator, partial):
                    self.evaluator = self.evaluator(self.trainer.datamodule.test_dataset.label_database)
                    
        if isinstance(self.evaluator, partial):
            print("Evaluator is not initialized.")