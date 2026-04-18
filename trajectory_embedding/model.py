"""1D-CNN encoder for fixed-length trajectories."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrajectoryEncoder1DCNN(nn.Module):
    """
    Maps a trajectory ``(B, T, D)`` to an L2-normalized embedding of size ``embed_dim``.

    Uses Conv1d over time with channel dimension growing from D.
    """

    def __init__(
        self,
        traj_dim: int,
        embed_dim: int,
        hidden_channels: tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 5,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size should be odd for 'same' padding")
        pad = kernel_size // 2
        layers: list[nn.Module] = []
        in_ch = traj_dim
        for out_ch in hidden_channels:
            layers.extend(
                [
                    nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad),
                    nn.BatchNorm1d(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(in_ch, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D) -> (B, D, T)
        x = x.transpose(1, 2)
        h = self.conv(x)
        h = h.mean(dim=-1)
        z = self.head(h)
        return F.normalize(z, dim=-1, eps=1e-6)
