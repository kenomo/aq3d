from typing import Any, Dict
import torch
import torch.nn.functional as F

from src.models.base_module_instance import BaseModuleInstance
from src.utils.encoding import rle_encode


class BaseInstancePrediction(BaseModuleInstance):

    def __init__(
        self,
        prediction: Dict[str, Any],
        **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)        
        
        # topk_insts: number of top instances to keep for each scene
        # adaptive_topk: whether to adaptively determine topk_insts based on the number of superpoints
        
        # score_thres: score threshold to filter instances
        # npoint_thres: number of points threshold to filter instances (must also be adjusted in evaluator)
        # use_score_pred: whether to use the predicted scores to weight the class scores
        # use_score_pred_sigmoid: whether to apply sigmoid to the predicted scores before weighting
        
        self.prediction_cfg = prediction
    
    def prediction_step(self, model_out, batch):
                
        # copy data from model output
        pred_labels = model_out["labels"]
        pred_masks = model_out["masks"]
        pred_scores = model_out.get("scores", None)
        B = len(batch["offset"])
        
        step_data = []
        
        for b in range(B):
            
            labels = pred_labels[b]
            masks = pred_masks[b]
            
            if self.prediction_cfg.get("global", True):
                # remove background class [num_queries, num_classes + 1] -> [num_queries, num_classes]
                scores = F.softmax(labels, dim=-1)[:, :-1]
            else:
                scores = F.softmax(labels, dim=-1)
            
            # pred_scores[b] is of shape [num_queries, 1]
            if self.prediction_cfg.get("use_score_pred", True) and pred_scores is not None:
                pred_score = pred_scores[b]
                if self.prediction_cfg.get("use_score_pred_sigmoid", False):
                    scores *= pred_score.sigmoid()
                else:
                    scores *= pred_score
            
            # NMS on superpoint-level
            if self.prediction_cfg.get("nms_spp", False) and self.prediction_cfg["nms_spp_thres"] > 0:
                nms_score = scores.max(-1)[0]
                
                mask_f = (masks > 0).float()
                intersection = torch.mm(mask_f, mask_f.t())
                areas = intersection.diagonal()
                union = areas.unsqueeze(0) + areas.unsqueeze(1) - intersection
                ious = intersection / (union + 1e-6)
                
                idxs = torch.argsort(nms_score, descending=True)
                keep = []
                while idxs.numel() > 0:
                    i = idxs[0]
                    keep.append(i.item())
                    if idxs.numel() == 1:
                        break
                    
                    iou = ious[i, idxs[1:]]
                    # keep indices where IoU is below threshold
                    keep_mask = iou < self.prediction_cfg["nms_spp_thres"]
                    
                    # filter the remaining indices
                    idxs = idxs[1:][keep_mask]
                
                keep = torch.tensor(keep, dtype=torch.long, device=scores.device)
                labels = labels[keep]
                masks = masks[keep]
                scores = scores[keep]
            
            # get topk_insts
            if self.prediction_cfg.get("adaptive_topk", False):
                num_superpoints = masks.shape[-1]
                ratio = self.prediction_cfg.get("adaptive_topk_ratio", 0.99)
                topk_insts = min(int(num_superpoints * ratio), scores.numel())
            else:
                topk_insts = min(self.prediction_cfg["topk_insts"], scores.numel())
            
            # expanded scores and labels
            labels = torch.arange(self.num_classes, device=scores.device).unsqueeze(0).repeat(labels.shape[0], 1).flatten(0, 1)
            scores, topk_idx = scores.flatten(0, 1).topk(topk_insts, sorted=False)
            labels = labels[topk_idx]

            # reduce the topk_idx back to query indices
            topk_idx = torch.div(topk_idx, self.num_classes, rounding_mode='floor')
                       
            # apply mask score
            masks = masks[topk_idx]
            masks_binary = masks > 0
            if self.prediction_cfg.get("use_mask_score_pred", True):
                masks_sigmoid = masks.sigmoid()
                mask_scores = (masks_sigmoid * masks_binary).sum(1) / (masks_binary.sum(1) + 1e-6)
                scores *= mask_scores
                del masks_sigmoid
            del masks
            
            # everything below stays at superpoint resolution on CPU (cheap); the dense
            # per-point masks are only materialized one instance at a time for RLE encoding.
            masks_binary = masks_binary.cpu()
            superpoints = batch["superpoint"][b].cpu()
            scores = scores.cpu()
            labels = labels.cpu()

            # number of points per superpoint, used to evaluate point-level quantities
            # without unrolling masks to full point resolution
            spp_sizes = torch.bincount(superpoints, minlength=masks_binary.shape[1]).float()
            
            # score_thres
            mask_score = scores > self.prediction_cfg["score_thres"]
            scores = scores[mask_score]
            labels = labels[mask_score]
            masks_binary = masks_binary[mask_score]

            # npoint_thres (point count == superpoint mask weighted by superpoint sizes)
            mask_pointnum = (masks_binary.float() * spp_sizes).sum(1)
            mask_pointnum = mask_pointnum > self.prediction_cfg["npoint_thres"]
            scores = scores[mask_pointnum]
            labels = labels[mask_pointnum]
            masks_binary = masks_binary[mask_pointnum]
                       
            # sort descending by score before outputting so the best "predictions" come first
            sort_idx = torch.argsort(scores, descending=True)
            scores = scores[sort_idx]
            labels = labels[sort_idx]
            masks_binary = masks_binary[sort_idx]
            
            # move to numpy
            labels = labels.numpy()
            scores = scores.numpy()
            masks_binary = masks_binary.numpy()
            superpoints = superpoints.numpy()
                        
            # collate data
            scene = {
                "scene_id": batch["scene_id"][b],
            }
            
            predictions = []
            for i in range(labels.shape[0]):
                pred = {}
                pred["label"] = labels[i]
                pred["score"] = round(scores[i], 1)
                pred["mask"] = rle_encode(masks_binary[i][superpoints])

                predictions.append(pred)

            scene["prediction_data"] = predictions
            if "instance_data" in batch:
                scene["instance_data"] = batch["instance_data"][b].cpu().numpy()
            step_data.append(scene)
            
        return step_data