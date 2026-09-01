import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.components.loss import dice_loss, get_iou


class Criterion(nn.Module):

    def __init__(
        self,
        matcher=nn.Module,
        num_class=18,
        non_object_weight=0.1,
        
        tgt_score_thres=0.5,
        score_loss_warmup_epochs=0,
        cls_label_smoothing=0.0,
        
        use_layer_loss=True,
        
        losses=[
            "cls_ce_loss",
            "score_mse_loss",
            "mask_bce_loss",
            "mask_dice_loss",
        ],
        loss_weight=[0.5, 0.5, 1.0, 1.0],
    ):
        super().__init__()
        
        self.num_class = num_class
        self.non_object_weight = non_object_weight
        class_weight = torch.ones(num_class + 1)
        class_weight[-1] = non_object_weight
        self.register_buffer('class_weight', class_weight)
        
        have_individual_loss_weights = torch.tensor([True if hasattr(w, '__iter__') else False for w in loss_weight])
        if have_individual_loss_weights.any():
            num_layer = max([len(w) if hasattr(w, '__iter__') else 1 for w in loss_weight])
            weights = []
            for w in loss_weight:
                if hasattr(w, '__iter__'):
                    assert len(w) == num_layer, "If providing individual loss weights per layer, the length of them must match"
                weights.append(w if hasattr(w, '__iter__') else [w] * num_layer)
            weights = torch.tensor(weights) # [num_losses, num_layer]
        else:
            weights = torch.tensor(loss_weight) # [num_losses]
        self.register_buffer('loss_weight', weights)
        
        self.losses = losses        
        self.matcher = matcher
        
        self.tgt_score_thres = tgt_score_thres
        self.score_loss_warmup_epochs = score_loss_warmup_epochs
        self.cls_label_smoothing = cls_label_smoothing
        
        self.use_layer_loss = use_layer_loss
        
        self.device = self.class_weight.device


    #######################################################################################################
    def cls_ce_loss(self, pred_labels, insts, indices):
        all_preds = []
        all_tgts = []

        for b, (src_idx, gt_idx) in enumerate(indices):
            preds = pred_labels[b]
            
            tgt = torch.full(
                (preds.shape[0],),
                self.num_class,
                dtype=torch.int64,
                device=self.device,
            )
            
            if len(insts[b]) > 0 and src_idx.numel() > 0:
                tgt[src_idx] = insts[b].labels[gt_idx]
            
            all_preds.append(preds)
            all_tgts.append(tgt)
            
        flat_preds = torch.cat(all_preds, dim=0)
        flat_tgts = torch.cat(all_tgts, dim=0)
        
        class_loss = F.cross_entropy(
            flat_preds, 
            flat_tgts, 
            self.class_weight,
            label_smoothing=self.cls_label_smoothing
        )
        
        return class_loss
    
    def score_bce_loss(self, pred_masks, pred_scores, insts, indices):
        score_loss = torch.tensor([0.0], device=self.device)
        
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
               
                score_loss += F.binary_cross_entropy_with_logits(pred_score, tgt_score)
        
        score_loss = score_loss / max(len(insts), 1)
        return score_loss
        
    def score_mse_loss(self, pred_masks, pred_scores, insts, indices, sigmoid=False):
        score_loss = torch.tensor([0.0], device=self.device)
        
        for mask, score, inst, (idx_q, idx_gt) in zip(pred_masks, pred_scores, insts, indices):
            if len(inst) == 0:
                continue
            
            pred_score = score[idx_q]
            if sigmoid:
                pred_score = pred_score.sigmoid()
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            with torch.no_grad():
                tgt_score = get_iou(pred_mask, tgt_mask).unsqueeze(1)

            filter_id, _ = torch.where(tgt_score > self.tgt_score_thres)
            if filter_id.numel():
                tgt_score = tgt_score[filter_id]
                pred_score = pred_score[filter_id]
                
                score_loss += F.mse_loss(pred_score, tgt_score)
        
        score_loss = score_loss / max(len(insts), 1)
        return score_loss
            
    def mask_bce_loss(self, pred_masks, insts, indices):
        mask_bce_loss = torch.tensor([0.0], device=self.device)
        
        for mask, inst, (idx_q, idx_gt) in zip(pred_masks, insts, indices):
            if len(inst) == 0:
                continue
            
            if idx_q.numel() == 0:
                continue
            
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            mask_bce_loss += F.binary_cross_entropy_with_logits(pred_mask, tgt_mask.float())
            
        mask_bce_loss = mask_bce_loss / max(len(insts), 1)
        return mask_bce_loss
        
    def mask_dice_loss(self, pred_masks, insts, indices):
        mask_dice_loss = torch.tensor([0.0], device=self.device)
        
        for mask, inst, (idx_q, idx_gt) in zip(pred_masks, insts, indices):
            if len(inst) == 0:
                continue
            
            if idx_q.numel() == 0:
                continue
            
            pred_mask = mask[idx_q]
            tgt_mask = inst.spmasks[idx_gt]
            
            mask_dice_loss += dice_loss(pred_mask, tgt_mask.float())
        
        mask_dice_loss = mask_dice_loss / max(len(insts), 1)
        
        return mask_dice_loss
        
    def center_loss(self, pred_spatials, insts, indices):
        all_preds = []
        all_tgts = []
        
        for b, (src_idx, gt_idx) in enumerate(indices):
            if len(insts[b]) == 0 or src_idx.numel() == 0:
                continue
            
            matched_preds = pred_spatials[b][src_idx]
            matched_targets = insts[b].spatials[gt_idx]
            
            all_preds.append(matched_preds)
            all_tgts.append(matched_targets)
            
        if len(all_preds) == 0:
            return torch.tensor(0.0, device=self.device)

        flat_preds = torch.cat(all_preds, dim=0)
        flat_tgts = torch.cat(all_tgts, dim=0)
        
        flat_tgts = flat_tgts[:, :3]
        if flat_preds.shape[-1] > 3:
            flat_preds = flat_preds[:, :3]

        # L1 Loss sum(abs(pred - tgt))
        center_loss = (flat_preds - flat_tgts).abs().sum(-1)
        
        return center_loss.mean()
    
    def feat_similarity_loss(self, feats, batch_offsets, insts):
        loss = torch.tensor([0.0], device=self.device)
        num = 0
        
        for b in range(len(batch_offsets) - 1):
            inst = insts[b]
            if len(inst) == 0:
                continue
            
            start_id, end_id = batch_offsets[b], batch_offsets[b + 1]
            feat = feats[start_id:end_id]
            
            sim = F.normalize(feat, p=2, dim=-1) @ F.normalize(feat, p=2, dim=-1).T # [N_spp, N_spp]
            sim = torch.clamp((1 + sim) / 2, 0, 1)
            
            # only needed during sanity check when sim contains nan or inf
            sim.nan_to_num_(nan=0.0, posinf=1.0, neginf=0.0)
            
            # target_sim = torch.zeros_like(sim)
            # for i in range(len(inst)):
            #     mask_indices = inst.spmasks[i].bool()
            #     if mask_indices.sum() == 0:
            #         continue
            #     target_sim[mask_indices][:, mask_indices] = 1.0

            target_sim = torch.zeros((len(inst.spgtindices), len(inst.spgtindices)), device=sim.device)
            for j in torch.unique(inst.spgtindices):
                idx = torch.where(inst.spgtindices == j)[0]
                grid_x, grid_y = torch.meshgrid(idx, idx, indexing='ij')
                target_sim[grid_x, grid_y] = 1
            
            loss += F.binary_cross_entropy(sim, target_sim)
            num += 1
            
        return loss / max(num, 1)
    
    
    #######################################################################################################
    def get_loss(self, pred_dict, batch, current_epoch=0, layer_i=0):
        
        
        log_dict = {}
        loss_dict = {}
        
        insts = batch["instance_data"]
        batch_offsets = F.pad(batch["batched_superpoint_offset"], (1, 0))
        
        pred_labels = pred_dict["labels"]
        pred_masks = pred_dict["masks"]
        pred_scores = pred_dict.get("scores", None)
        pred_spatials = pred_dict.get("spatials", None)
        pred_feats = pred_dict.get("feats", None)
                
        # match
        indices = self.matcher(pred_dict, insts, device=self.device)
        
        # feats similarity loss
        if "feat_similarity_loss" in self.losses and pred_feats is not None:
            loss_dict["feat_similarity_loss"] = self.feat_similarity_loss(pred_feats, batch_offsets, insts)
            log_dict["feat_similarity_loss"] = loss_dict["feat_similarity_loss"].item()
        
        # class ce loss
        if "cls_ce_loss" in self.losses and pred_labels is not None:
            loss_dict["cls_ce_loss"] = self.cls_ce_loss(pred_labels, insts, indices)
            log_dict["cls_ce_loss"] = loss_dict["cls_ce_loss"].item()

        # score mse loss
        if "score_mse_loss" in self.losses and pred_masks is not None and pred_scores is not None:
            if current_epoch >= self.score_loss_warmup_epochs:
                loss_dict["score_mse_loss"] = self.score_mse_loss(pred_masks, pred_scores, insts, indices)
            else:
                loss_dict["score_mse_loss"] = torch.tensor([0.0], device=self.device)  
            log_dict["score_mse_loss"] = loss_dict["score_mse_loss"].item()
        
        # score bce loss
        if "score_bce_loss" in self.losses and pred_masks is not None and pred_scores is not None:
            if current_epoch >= self.score_loss_warmup_epochs:
                loss_dict["score_bce_loss"] = self.score_bce_loss(pred_masks, pred_scores, insts, indices)
            else:
                loss_dict["score_bce_loss"] = torch.tensor([0.0], device=self.device)
            log_dict["score_bce_loss"] = loss_dict["score_bce_loss"].item()
        
        # mask bce loss
        if "mask_bce_loss" in self.losses and pred_masks is not None:
            loss_dict["mask_bce_loss"] = self.mask_bce_loss(pred_masks, insts, indices)
            log_dict["mask_bce_loss"] = loss_dict["mask_bce_loss"].item()

        # mask dice loss
        if "mask_dice_loss" in self.losses and pred_masks is not None:
            loss_dict["mask_dice_loss"] = self.mask_dice_loss(pred_masks, insts, indices)
            log_dict["mask_dice_loss"] = loss_dict["mask_dice_loss"].item()
        
        # center loss
        if "center_loss" in self.losses and pred_spatials is not None:
            loss_dict["center_loss"] = self.center_loss(pred_spatials, insts, indices)
            log_dict["center_loss"] = loss_dict["center_loss"].item()

        
        loss = torch.tensor([0.0], device=self.device)
        for i, k in enumerate(self.losses):
            if k in loss_dict:
                if self.loss_weight.dim() == 1:
                    loss += loss_dict[k] * self.loss_weight[i]
                else:
                    loss += loss_dict[k] * self.loss_weight[i, layer_i]
            else:
                pass
                # print(f"Warning: {k} is in losses but not computed. It will be skipped.")
        
        return loss, log_dict


    def forward(self, pred_dict, batch, current_epoch=0):
        
        self.device = self.class_weight.device
        
        num_layer = len(pred_dict["aux_outputs"]) + 1 if "aux_outputs" in pred_dict else 1
        loss, log_dict = self.get_loss(pred_dict, batch, current_epoch=current_epoch, layer_i=num_layer - 1)

        if self.use_layer_loss and "aux_outputs" in pred_dict:
            for i, aux_outputs in enumerate(pred_dict["aux_outputs"]):
                loss_i, log_dict_i = self.get_loss(aux_outputs, batch, layer_i=i, current_epoch=current_epoch)
                
                log_dict_i = {f"layer_{i}_{k}": v for k, v in log_dict_i.items()}
                log_dict.update(log_dict_i)

                loss += loss_i

        log_dict["loss"] = loss.item()

        return loss, log_dict