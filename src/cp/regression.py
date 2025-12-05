from __future__ import annotations
import numpy as np
import torch


@torch.no_grad()
def split_cp_calibrate(residuals: torch.Tensor, alpha: float) -> float:
    """
    Split Conformal: residuals = |y - y_hat| on calibration set.
    """
    m = residuals.numel()
    q_idx = int(np.ceil((m + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(q_idx, m - 1))
    q = torch.sort(residuals.flatten()).values[q_idx].item()
    return float(q)


@torch.no_grad()
def split_cp_intervals(y_hat: torch.Tensor, q: float):
    return y_hat - q, y_hat + q


@torch.no_grad()
def cqr_calibrate(y_true_cal: torch.Tensor, q_low_cal: torch.Tensor,
                  q_high_cal: torch.Tensor, alpha: float) -> float:
    """
    Conformalized Quantile Regression nonconformity:
    max(q_low - y, y - q_high, 0) on calibration set.
    """
    ncf = torch.maximum(q_low_cal - y_true_cal, y_true_cal - q_high_cal).flatten()
    m = ncf.numel()
    q_idx = int(np.ceil((m + 1) * (1 - alpha))) - 1
    q_idx = max(0, min(q_idx, m - 1))
    q = torch.sort(ncf).values[q_idx].item()
    return float(q)


@torch.no_grad()
def cqr_intervals(q_low: torch.Tensor, q_high: torch.Tensor, qhat: float):
    return q_low - qhat, q_high + qhat
