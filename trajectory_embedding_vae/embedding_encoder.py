"""Load a trained trajectory VAE checkpoint and map variable-length trajectories to latent means."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from diffusion_human_prediction.dataset import normalize_data

from trajectory_embedding_vae.model import TrajectoryVAE


def _torch_load_checkpoint(path: Path, map_location: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


class TrajectoryEmbeddingEncoder:
    """
    Loads ``encoder.pt`` and ``train_meta.json`` from a VAE training directory (same layout as
    :func:`trajectory_embedding_vae.train.train_vae_encoder`) and encodes trajectories with
    :meth:`encode_mu` (deterministic latent means compatible with ``embeddings.npy``).
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        self._checkpoint_dir = Path(os.path.expanduser(str(checkpoint_dir))).resolve()
        self._device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        meta_path = self._checkpoint_dir / "train_meta.json"
        enc_path = self._checkpoint_dir / "encoder.pt"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing {meta_path} (expected next to encoder.pt)")
        if not enc_path.is_file():
            raise FileNotFoundError(f"Missing {enc_path}")

        with open(meta_path, encoding="utf-8") as f:
            train_meta = json.load(f)

        self._horizon = int(train_meta["horizon"])
        self._traj_dim = int(train_meta["state_dim"])
        self._latent_dim = int(train_meta["latent_dim"])
        self._stats = {
            "min": np.asarray(train_meta["stats"]["min"], dtype=np.float32),
            "max": np.asarray(train_meta["stats"]["max"], dtype=np.float32),
        }
        self._pad_short = str(train_meta.get("config", {}).get("pad_short", "last"))

        blob = _torch_load_checkpoint(enc_path, self._device)
        self._model = TrajectoryVAE(
            traj_dim=self._traj_dim,
            horizon=self._horizon,
            latent_dim=self._latent_dim,
        ).to(self._device)
        self._model.load_state_dict(blob["model"])
        self._model.eval()

    @property
    def checkpoint_dir(self) -> Path:
        return self._checkpoint_dir

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def horizon(self) -> int:
        return self._horizon

    @property
    def traj_dim(self) -> int:
        return self._traj_dim

    @property
    def latent_dim(self) -> int:
        return self._latent_dim

    def _trajectory_to_normalized_batch(self, trajectory: np.ndarray) -> np.ndarray:
        """``(T, D)`` → ``(1, horizon, D)`` padded/truncated and min/max normalized."""
        x = np.asarray(trajectory, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self._traj_dim:
            raise ValueError(f"Expected trajectory (T, {self._traj_dim}), got {x.shape}")

        le = int(x.shape[0])
        buf = np.zeros((1, self._horizon, self._traj_dim), dtype=np.float32)
        if le >= self._horizon:
            buf[0] = x[: self._horizon]
        else:
            buf[0, :le] = x
            if le > 0:
                if self._pad_short == "last":
                    buf[0, le:] = x[-1]
                else:
                    buf[0, le:] = 0.0
            else:
                buf[0].fill(0.0)
        return normalize_data(buf, self._stats)

    @torch.no_grad()
    def encode_trajectory(self, trajectory: np.ndarray) -> np.ndarray:
        """
        Map a single trajectory to the VAE latent mean.

        Parameters
        ----------
        trajectory
            ``(T, D)`` state sequence (same ``D`` as training ``state_key``, e.g. fetch ``state``).

        Returns
        -------
        numpy.ndarray
            Shape ``(latent_dim,)``, ``float32``, same space as rows of ``embeddings.npy``.
        """
        x_norm = self._trajectory_to_normalized_batch(trajectory)
        x_t = torch.from_numpy(x_norm).to(self._device)
        emb = self._model.encode_mu(x_t).cpu().numpy().reshape(-1)
        return emb.astype(np.float32)
