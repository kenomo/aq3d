import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from .loss import batch_sigmoid_bce_loss, batch_dice_loss


class HungarianMatcher(nn.Module):
    def __init__(
        self, 
        cost_weight=[0.5, 1.0, 1.0, 0.5, 0.5],
        use_score_pred=False,
        use_spatial_pred=False
    ):
        super().__init__()
        # class mask dice score center
        self.register_buffer('cost_weight', torch.tensor(cost_weight), persistent=False)
        self.use_score_pred = use_score_pred
        self.use_spatial_pred = use_spatial_pred

    @torch.no_grad()
    def forward(self, pred_dict, insts, device=None):
        if device is None:
            if pred_dict["labels"] is not None:
                device = pred_dict["labels"][0].device
        
        indices = []
        for i, inst in enumerate(insts):
            
            if len(inst) == 0:
                indices.append(([], []))
                continue
            
            if pred_dict["labels"] is None or pred_dict["masks"] is None:
                indices.append(([], []))
                continue
            
            pred_label = pred_dict["labels"][i]
            pred_mask = pred_dict["masks"][i]
            pred_score = pred_dict.get("scores", None)
            pred_spatial = pred_dict.get("spatials", None)
            
            # cost class
            pred_label = pred_label.softmax(-1) # (n_q, num_class + 1)
            tgt_idx = inst.labels # (num_inst,)
            cost_class = -pred_label[:, tgt_idx] # (n_q, num_inst)

            # cost mask and dice
            tgt_mask = inst.spmasks # (num_inst, N)
            cost_mask = batch_sigmoid_bce_loss(pred_mask, tgt_mask.float())
            cost_dice = batch_dice_loss(pred_mask, tgt_mask.float())
            

            C = (
                self.cost_weight[0] * cost_class + 
                self.cost_weight[1] * cost_mask + 
                self.cost_weight[2] * cost_dice
            )
            
            if self.use_score_pred and pred_score is not None:
                pred_score = pred_score[i]
                cost_score = -pred_score.repeat(1, len(tgt_idx)).sigmoid()
                C += self.cost_weight[3] * cost_score
            
            if self.use_spatial_pred and pred_spatial is not None:
                pred_spatial = pred_spatial[i]
                tgt_spatial = inst.spatials[:,:3]
                cost_center = torch.cdist(pred_spatial, tgt_spatial, p=1)
                C += self.cost_weight[4] * cost_center
            
            if torch.isnan(C).any() or torch.isinf(C).any():
                print("Warning: Detected NaN or Inf in cost_value. Replacing with large values.")
                C = torch.where(
                    torch.isnan(C) | torch.isinf(C),
                    torch.full_like(C, 1e6),
                    C,
                )
                
            C = C.cpu()
            indices.append(linear_sum_assignment(C))
            
        return [(torch.as_tensor(i, dtype=torch.int64).to(device), torch.as_tensor(j, dtype=torch.int64).to(device)) for i, j in indices]


class DirectMatcher(nn.Module):

    def __init__(
        self,
        cost_weight=[0.5, 1.0, 1.0, 0.5, 0.5],
        use_class_pred=True,
        use_mask_pred=True,
        use_score_pred=False,
        use_spatial_pred=False,
        match_all=False
    ):
        super().__init__()
        # class mask dice score center
        self.register_buffer('cost_weight', torch.tensor(cost_weight), persistent=False)
        self.use_class_pred = use_class_pred
        self.use_mask_pred = use_mask_pred
        self.use_score_pred = use_score_pred
        self.use_spatial_pred = use_spatial_pred
        self.match_all = match_all
        # match_all assigns the remaining ground truths by center distance, which is only computed with use_spatial_pred
        assert not match_all or use_spatial_pred, "match_all=True requires use_spatial_pred=True."

    @torch.no_grad()
    def forward(self, pred_dict, insts, device=None):
        if device is None:
            if pred_dict["labels"] is not None:
                device = pred_dict["labels"][0].device
        
        indices = []
        for i, inst in enumerate(insts):
            
            if len(inst) == 0:
                indices.append(([], []))
                continue
            
            if pred_dict["query_init_indices"] is None or pred_dict["query_init_indices"][i] is None:
                indices.append(([], []))
                continue
            
            if len(pred_dict["query_init_indices"][i]) == 0:
                indices.append(([], []))
                continue
            
            if pred_dict["labels"] is None or pred_dict["masks"] is None:
                indices.append(([], []))
                continue      
            
            pred_label = pred_dict["labels"][i]
            pred_mask = pred_dict["masks"][i]
            query_init_indices = pred_dict["query_init_indices"][i]
            pred_score = pred_dict.get("scores", None)
            pred_spatial = pred_dict.get("spatials", None)
            
            C = torch.zeros(pred_mask.shape[0], len(inst), device=device)
            
            # cost class
            if self.use_class_pred:
                pred_label = pred_label.softmax(-1) # (n_q, 19)
                tgt_idx = inst.labels # (num_inst,)
                cost_class = -pred_label[:, tgt_idx] # (n_q, num_inst)
                C += self.cost_weight[0] * cost_class
            
            tgt_mask = inst.spmasks
            # cost masks (bce and dice)
            if self.use_mask_pred:
                cost_mask = batch_sigmoid_bce_loss(pred_mask, tgt_mask.float())
                cost_dice = batch_dice_loss(pred_mask, tgt_mask.float())
                C += self.cost_weight[1] * cost_mask + self.cost_weight[2] * cost_dice
            
            # cost score
            if self.use_score_pred and pred_score is not None:
                pred_score = pred_score[i]
                cost_score = -pred_score.repeat(1, len(tgt_idx)).sigmoid()
                C += self.cost_weight[3] * cost_score
            
            # cost spatial
            if self.use_spatial_pred and pred_spatial is not None:
                pred_spatial = pred_spatial[i]
                tgt_spatial = inst.spatials[:,:3]
                cost_center = torch.cdist(pred_spatial, tgt_spatial, p=1)
                C += self.cost_weight[4] * cost_center
            
            #
            if query_init_indices.dim() == 2:
                query_mask = query_init_indices[:, :tgt_mask.shape[1]].float()
            elif query_init_indices.dim() == 1:
                assert (query_init_indices >= 0).all()
                assert pred_mask.shape[0] == len(query_init_indices)
                query_mask = torch.zeros(pred_mask.shape, device=device)
                query_mask[torch.arange(pred_mask.shape[0], device=device), query_init_indices] = 1.0
            else:
                raise ValueError("Unsupported shape for query_init_indices: {}".format(query_init_indices.shape))
                
            # query_mask: (n_q, n_spp)
            # tgt_mask: (n_q, n_spp)
            # (n_q, n_spp) @ (num_inst, n_spp).T -> (n_q, num_inst)
            # [n_q, n_spp] @ [n_spp, num_inst] -> [n_q, num_inst]
            query_mask = torch.matmul(query_mask, tgt_mask.float().transpose(0, 1))
            # query_mask: (n_q, num_inst)
            
            cost = torch.where(query_mask > 0, C, float("inf"))
            matches = cost.min(dim=0)
            matches = [(m.item(), g) for g, m in enumerate(matches[1]) if matches[0][g] < float("inf")]               
                        
            if self.match_all:
                assert pred_spatial is not None, "Spatial prediction is required for matching all queries."
                matched_gt_set = set(int(g) for m, g in matches)
                if len(matched_gt_set) < len(inst):
                    unmatched_gt = torch.tensor([g for g in range(len(inst)) if g not in matched_gt_set], device=device)
                    matched_queries_set = set(int(m) for m, g in matches)
                    unmatched_queries = torch.tensor([m for m in range(pred_mask.shape[0]) if m not in matched_queries_set], device=device)
                    
                    if len(unmatched_queries) > 0:
                        # each leftover GT independently takes the nearest free query, so two GTs can end up
                        # sharing one query (conflicting loss targets for it). Rare in practice.
                        # linear_sum_assignment on this block would make the assignment one-to-one.
                        cost = cost_center[unmatched_queries][:, unmatched_gt].min(0)
                        matches += [(unmatched_queries[idx].item(), gt.item()) for idx, gt in zip(cost.indices, unmatched_gt)]
                    
            indices.append(
                (torch.as_tensor([m for m, g in matches], dtype=torch.int64).to(device),
                 torch.as_tensor([g for m, g in matches], dtype=torch.int64).to(device))
            )
        
        return indices