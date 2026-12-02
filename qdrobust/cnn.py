"""Raster CNN baseline (93,962 parameters)."""

import torch
import torch.nn as nn

from . import config


class RasterCNN(nn.Module):
    """Three 3 x 3 convs (1 -> 32 -> 64 -> 128), global average pooling, dropout, linear."""

    def __init__(self, dropout: float = config.DROPOUT):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(128, config.NUM_CLASSES)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """(N, 1, 64, 64) images -> (N, 10) logits."""
        h = self.pool(torch.relu(self.conv1(X)))   # (N, 32, 32, 32)
        h = self.pool(torch.relu(self.conv2(h)))   # (N, 64, 16, 16)
        h = torch.relu(self.conv3(h))              # (N, 128, 16, 16)
        features = h.mean(dim=(2, 3))              # global average pooling -> (N, 128)
        logits = self.linear(self.dropout(features))
        return logits
