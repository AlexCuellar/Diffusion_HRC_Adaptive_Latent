"""1D-CNN VAE: trajectory (B, T, D) -> Gaussian latent -> reconstruction (B, T, D)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TrajectoryVAE(nn.Module):
    """
    Convolutional encoder over time, diagonal Gaussian in ``latent_dim``, MLP decoder
    back to ``(B, T, D)``. Use :meth:`encode_mu` for deterministic embeddings compatible
    with ``embeddings.npy`` / GMM / diffusion (same layout as triplet encoder export).
    """

    def __init__(
        self,
        traj_dim: int,
        horizon: int,
        latent_dim: int,
        hidden_channels: tuple[int, ...] = (64, 128, 256),
        kernel_size: int = 5,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size should be odd for 'same' padding")
        pad = kernel_size // 2
        self.horizon = int(horizon)
        self.traj_dim = int(traj_dim)
        self.latent_dim = int(latent_dim)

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
        self.encoder_conv = nn.Sequential(*layers)
        self.fc_mu = nn.Linear(in_ch, latent_dim)
        self.fc_logvar = nn.Linear(in_ch, latent_dim)

        dec_h = max(256, latent_dim * 2)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, dec_h),
            nn.ReLU(inplace=True),
            nn.Linear(dec_h, horizon * traj_dim),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, D) -> mu, logvar each (B, latent_dim)."""
        h = x.transpose(1, 2)
        h = self.encoder_conv(h)
        h = h.mean(dim=-1)
        return self.fc_mu(h), self.fc_logvar(h)

    def encode_mu(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic latent mean for export / downstream (no sampling noise)."""
        mu, _ = self.encode(x)
        return mu

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, latent_dim) -> (B, T, D)."""
        out = self.decoder(z)
        return out.view(-1, self.horizon, self.traj_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns reconstruction, mu, logvar."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar
