from __future__ import annotations
import os
import torch


class Device:
    def __init__(self, device: torch.device):
        self.device = device

    @staticmethod
    def pick() -> "Device":
        return Device(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def ensure_dirs(*paths: str):
    for p in paths:
        os.makedirs(p, exist_ok=True)
