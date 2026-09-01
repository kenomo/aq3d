import torch
import torch.nn as nn
import torch.nn.functional as F
from collections.abc import Sequence
from typing import Union, List, Optional


class SequentialWeightedCriterias(nn.Module):
    def __init__(self, criterias: Union[nn.Module, Sequence[nn.Module]], weights: Optional[List[float]] = None):
        super(SequentialWeightedCriterias, self).__init__()
        self.criterias = criterias
        self.weights = weights
        if self.weights is None:
            self.weights = [1.0] * len(criterias)
        elif len(self.weights) != len(criterias):
            raise ValueError("Weights must match the number of criterias")
        
    def forward(self, input, target):
        loss = 0.0
        for criteria, weight in zip(self.criterias, self.weights):
            loss += criteria(input, target) * weight
        return loss


@torch.jit.script
def dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    inputs = inputs.sigmoid()
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.mean()


def get_iou(inputs: torch.Tensor, targets: torch.Tensor, threshold=0.5):
    inputs = inputs.sigmoid()
    binarized_inputs = (inputs >= threshold).float()
    targets = (targets > threshold).float()
    intersection = (binarized_inputs * targets).sum(-1)
    union = targets.sum(-1) + binarized_inputs.sum(-1) - intersection
    score = intersection / (union + 1e-6)
    return score


@torch.jit.script
def batch_sigmoid_bce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    N = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction='none')
    neg = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction='none')

    loss = torch.einsum('nc,mc->nm', pos, targets) + torch.einsum('nc,mc->nm', neg, (1 - targets))

    return loss / N


@torch.jit.script
def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    inputs = inputs.sigmoid()
    numerator = 2 * torch.einsum('nc,mc->nm', inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss