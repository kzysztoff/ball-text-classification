"""
src/model.py — architektura sieci FeedForwardNet i klasa NumpyDataset.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class FeedForwardNet(nn.Module):
    """
    Prosta sieć feed-forward do klasyfikacji binarnej.

    Architektura:
        Linear(in_dim → 128) → ReLU → Dropout(0.25)
        Linear(128 → 64)     → ReLU → Dropout(0.20)
        Linear(64 → 1)

    Wyjście: logit (przed sigmoid) — kompatybilne z BCEWithLogitsLoss.
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class NumpyDataset(torch.utils.data.Dataset):
    """Opakowuje tablice NumPy w Dataset PyTorch."""

    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.from_numpy(X)
        self.y = None if y is None else torch.from_numpy(y)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]
