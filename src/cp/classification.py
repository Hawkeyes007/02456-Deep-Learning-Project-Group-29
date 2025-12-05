from __future__ import annotations
import numpy as np
import torch


@torch.no_grad()
def softmax_probs(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


@torch.no_grad()
def aps_calibrate(probs_cal: torch.Tensor, y_cal: torch.Tensor, alpha: float) -> float:
    """
    Adaptive Prediction Sets (APS) calibration.
    For each sample, score = cumulative probability needed to include true label.
    """
    B, C = probs_cal.shape
    sorted_probs, idx = torch.sort(probs_cal, dim=1, descending=True)
    true_pos = (idx == y_cal.view(-1, 1)).nonzero(as_tuple=False)[:, 1]
    cumsum = torch.cumsum(sorted_probs, dim=1)
    scores = cumsum[torch.arange(B), true_pos]

    m = B
    q_idx = int(np.ceil((m + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(q_idx, m - 1))
    q = torch.sort(scores).values[q_idx].item()
    return q


@torch.no_grad()
def aps_predict_set(probs: torch.Tensor, q: float) -> torch.Tensor:
    """
    Construct APS prediction sets as boolean mask (B, C).
    """
    sorted_probs, idx = torch.sort(probs, dim=1, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=1)
    keep = cumsum <= q + 1e-12

    first_over = (~keep).float().argmax(dim=1)
    keep[torch.arange(probs.size(0)), first_over] = True

    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask.scatter_(1, idx, keep)
    return mask


@torch.no_grad()
def raps_calibrate(probs_cal: torch.Tensor, y_cal: torch.Tensor, alpha: float, lam: float = 0.5) -> float:
    """
    Regularized APS (RAPS) calibration:
    penalizes larger sets by subtracting lam * k from cumulative sums.
    """
    B, C = probs_cal.shape
    sorted_probs, idx = torch.sort(probs_cal, dim=1, descending=True)
    penalties = lam * torch.arange(1, C + 1, device=probs_cal.device).float()
    penalized = torch.cumsum(sorted_probs, dim=1) - penalties
    true_pos = (idx == y_cal.view(-1, 1)).nonzero(as_tuple=False)[:, 1]
    scores = penalized[torch.arange(B), true_pos]

    m = B
    q_idx = int(np.ceil((m + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(q_idx, m - 1))
    q = torch.sort(scores).values[q_idx].item()
    return q


@torch.no_grad()
def raps_predict_set(probs: torch.Tensor, q: float, lam: float = 0.5) -> torch.Tensor:
    B, C = probs.shape
    sorted_probs, idx = torch.sort(probs, dim=1, descending=True)
    penalties = lam * torch.arange(1, C + 1, device=probs.device).float()
    penalized_cum = torch.cumsum(sorted_probs, dim=1) - penalties
    keep = penalized_cum <= q + 1e-12

    first_over = (~keep).float().argmax(dim=1)
    keep[torch.arange(B), first_over] = True

    mask = torch.zeros_like(probs, dtype=torch.bool)
    mask.scatter_(1, idx, keep)
    return mask
