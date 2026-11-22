import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.matcher import HungarianMatcher
from src.models.components.loss import dice_loss, get_iou


class Criterion(nn.Module):

    def __init__(
        self,
        matcher=HungarianMatcher,
        non_object_weight=0.1,
        num_class=18,
        tgt_score_thres=0.5,
        losses=[
            "cls_ce_loss",
            "score_mse_loss",
            "mask_bce_loss",
            "mask_dice_loss",
        ],
        loss_weight=[0.5, 0.5, 1.0, 1.0],
    ):
        super().__init__()
        
        self.non_object_weight = non_object_weight
        class_weight = torch.ones(num_class + 1)
        class_weight[-1] = non_object_weight
        self.register_buffer('class_weight', class_weight, persistent=False)
        
        loss_weight = torch.tensor(loss_weight)
        self.register_buffer('loss_weight', loss_weight, persistent=False)
        
        self.losses = losses
        self.matcher = matcher
        
        self.num_class = num_class
        self.tgt_score_thres = tgt_score_thres
        

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx


    #######################################################################################################
    def cls_ce_loss(self, pred_labels, insts, indices, idx):
        tgt_class_o = torch.cat([inst.labels[idx_gt] for inst, (_, idx_gt) in zip(insts, indices)])
        tgt_class = torch.full(
            pred_labels.shape[:2],
            self.num_class,
            dtype=torch.int64,
            device=pred_labels.device,
        )
        tgt_class[idx] = tgt_class_o
        
        class_loss = F.cross_entropy(
            pred_labels.transpose(1, 2), 
            tgt_class, 
            self.class_weight,
        )
        return class_loss
    
    def score_mse_loss(self, pred_masks, pred_scores, insts, indices):
        score_loss = torch.tensor([0.0], device=pred_scores.device)
        
        for mask, score, inst, (idx_q, idx_gt) in zip(pred_masks, pred_scores, insts, indices):
            if len(inst) == 0:
                continue
            pred_score = score[idx_q]
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            with torch.no_grad():
                tgt_score = get_iou(pred_mask, tgt_mask).unsqueeze(1)

            filter_id, _ = torch.where(tgt_score > self.tgt_score_thres)
            if filter_id.numel():
                tgt_score = tgt_score[filter_id]
                pred_score = pred_score[filter_id]
                score_loss += F.mse_loss(pred_score, tgt_score)
        
        score_loss = score_loss / max(len(pred_masks), 1)
        return score_loss
            
    def mask_bce_loss(self, pred_masks, insts, indices):
        mask_bce_loss = torch.tensor([0.0], device=pred_masks[0].device)
        
        for mask, inst, (idx_q, idx_gt) in zip(pred_masks, insts, indices):
            if len(inst) == 0:
                continue
            
            if idx_q.numel() == 0:
                continue
            
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            mask_bce_loss += F.binary_cross_entropy_with_logits(pred_mask, tgt_mask.float())
            
        mask_bce_loss = mask_bce_loss / max(len(pred_masks), 1)
        return mask_bce_loss
        
    def mask_dice_loss(self, pred_masks, insts, indices, batch_normalize=True):
        mask_dice_loss = torch.tensor([0.0], device=pred_masks[0].device)
        
        for mask, inst, (idx_q, idx_gt) in zip(pred_masks, insts, indices):
            if len(inst) == 0:
                continue
            
            if idx_q.numel() == 0:
                continue
            
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            mask_dice_loss += dice_loss(pred_mask, tgt_mask.float())
        
        if batch_normalize:
            mask_dice_loss = mask_dice_loss / max(len(pred_masks), 1)
        
        return mask_dice_loss
    #######################################################################################################
    
    
    def get_loss(self, pred_dict, batch, current_epoch=0, batch_normalize_mask_dice=True):
        
        log_dict = {}
        loss_dict = {}
        
        insts = batch["instance_data"]
        
        pred_labels = pred_dict["labels"]
        pred_masks = pred_dict["masks"]
        pred_scores = pred_dict.get("scores", None)
        
        # match
        indices = self.matcher(pred_dict, insts)
        idx = self._get_src_permutation_idx(indices)
        
        # class ce loss
        if "cls_ce_loss" in self.losses:
            loss_dict['cls_ce_loss'] = self.cls_ce_loss(pred_labels, insts, indices, idx)
            log_dict['cls_ce_loss'] = loss_dict['cls_ce_loss'].item()
            
        # score mse loss
        if "score_mse_loss" in self.losses and pred_scores is not None:
            loss_dict['score_mse_loss'] = self.score_mse_loss(pred_masks, pred_scores, insts, indices)
            log_dict['score_mse_loss'] = loss_dict['score_mse_loss'].item()
        
        # mask bce loss
        if "mask_bce_loss" in self.losses:
            loss_dict['mask_bce_loss'] = self.mask_bce_loss(pred_masks, insts, indices)
            log_dict['mask_bce_loss'] = loss_dict['mask_bce_loss'].item()

        # mask dice loss
        if "mask_dice_loss" in self.losses:
            loss_dict['mask_dice_loss'] = self.mask_dice_loss(pred_masks, insts, indices, batch_normalize=batch_normalize_mask_dice)
            log_dict['mask_dice_loss'] = loss_dict['mask_dice_loss'].item()
        
        
        loss = torch.tensor([0.0], device=pred_labels.device)
        for i, k in enumerate(self.losses):
            if k in loss_dict:            
                loss += loss_dict[k] * self.loss_weight[i]
            else:
                print(f"Warning: {k} is in losses but not computed - will be skipped.")
        
        return loss, log_dict


    def forward(self, pred_dict, batch, current_epoch=0):
        loss_dict = {}
        
        loss, loss_dict = self.get_loss(pred_dict, batch, current_epoch=current_epoch, batch_normalize_mask_dice=False)

        if 'aux_outputs' in pred_dict:
            for i, aux_outputs in enumerate(pred_dict['aux_outputs']):
                loss_i, loss_dict_i = self.get_loss(aux_outputs, batch, current_epoch=current_epoch)
                loss += loss_i
                
                loss_dict_i = {f"layer_{i}_{k}": v for k, v in loss_dict_i.items()}
                loss_dict.update(loss_dict_i)

        loss_dict['loss'] = loss.item()

        return loss, loss_dict