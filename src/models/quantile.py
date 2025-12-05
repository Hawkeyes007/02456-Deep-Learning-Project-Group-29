from __future__ import annotations
import torch
import torch.nn as nn


class QuantileHead(nn.Module):
    """
    Two-headed quantile regressor producing (q_low, q_high).
    """
    def __init__(self, in_dim: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.q_low = nn.Linear(hidden, 1)
        self.q_high = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.q_low(h), self.q_high(h)


def pinball_loss(y_pred: torch.Tensor, y_true: torch.Tensor, tau: float) -> torch.Tensor:
    e = y_true - y_pred
    return torch.maximum(tau * e, (tau - 1) * e).mean()
