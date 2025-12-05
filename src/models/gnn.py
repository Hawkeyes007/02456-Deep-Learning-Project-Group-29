from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool


class GIN(nn.Module):
    """
    Simple GIN for graph classification (OGBG-MOLHIV).
    """
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 5, num_classes: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.convs.append(GINConv(mlp))
        self.bns.append(nn.BatchNorm1d(hidden))

        for _ in range(num_layers - 1):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden))

        self.lin = nn.Linear(hidden, num_classes)

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
        x = global_add_pool(x, batch)
        return self.lin(x)
