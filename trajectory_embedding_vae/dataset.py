"""Load full trajectories from zarr (same layout as diffusion / ReplayBuffer)."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import zarr

from diffusion_human_prediction.dataset import get_data_stats, normalize_data


def load_episode_states(
    dataset_path: str,
    state_key: str = "state",
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Returns stacked episode states (N_episodes, T_max, D), episode lengths (N,), and optional cluster id per episode (N,).

    Cluster: if zarr has ``data/cluster`` one-hot (T, C), uses argmax at first timestep of each episode.
    """
    path = os.path.expanduser(dataset_path)
    root = zarr.open(path, mode="r")
    if "data" not in root or state_key not in root["data"]:
        raise KeyError(f"Missing {state_key!r} under data/ in {path}")
    state = np.asarray(root["data"][state_key][:], dtype=np.float32)
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    lengths = np.diff(np.insert(ends, 0, 0))

    if lengths.size == 0:
        raise ValueError("No episodes in dataset")

    t_max = int(lengths.max())
    d = int(state.shape[1])
    n = len(lengths)
    out = np.zeros((n, t_max, d), dtype=np.float32)
    cluster_ids: Optional[np.ndarray] = None

    if "cluster" in root["data"]:
        c = np.asarray(root["data"]["cluster"][:], dtype=np.float32)
        if c.ndim != 2:
            raise ValueError(f"cluster must be 2D (N_steps, C), got {c.shape}")
        cluster_ids = np.zeros((n,), dtype=np.int64)
        start = 0
        for i, le in enumerate(lengths):
            sl = state[start : start + int(le)]
            out[i, : int(le)] = sl
            cc = c[start : start + int(le)]
            cluster_ids[i] = int(np.argmax(cc[0]))
            start += int(le)
    else:
        start = 0
        for i, le in enumerate(lengths):
            le = int(le)
            out[i, :le] = state[start : start + le]
            start += le

    return out, lengths.astype(np.int64), cluster_ids


class FullTrajectoryDataset(torch.utils.data.Dataset):
    """
    One sample per episode: normalized state trajectory padded/truncated to ``horizon`` steps.

    If episode is longer than ``horizon``, keeps the prefix; if shorter, pads the suffix with
    either the last frame (``pad_short="last"``, same idea as diffusion padding) or zeros
    (``pad_short="zero"``).

    Min/max normalization uses **valid** timesteps only (per-episode prefix), so variable-length
    zarrs are not skewed by zero padding in the stacked ``(N, T_max, D)`` buffer.
    """

    def __init__(
        self,
        dataset_path: str,
        horizon: int,
        state_key: str = "state",
        pad_short: str = "last",
    ):
        if pad_short not in ("last", "zero"):
            raise ValueError("pad_short must be 'last' or 'zero'")
        raw, lengths, cluster_ids = load_episode_states(dataset_path, state_key=state_key)
        self.horizon = int(horizon)
        self.lengths = lengths
        self.cluster_ids = cluster_ids

        n, t_max, d = raw.shape
        self.dim = d
        parts: list[np.ndarray] = []
        for i in range(n):
            le = int(lengths[i])
            if le > 0:
                parts.append(raw[i, :le].reshape(-1, d))
        if parts:
            flat_valid = np.concatenate(parts, axis=0)
        else:
            flat_valid = np.zeros((1, d), dtype=np.float32)
        self.stats = get_data_stats(flat_valid)

        raw_pad = np.zeros((n, self.horizon, d), dtype=np.float32)
        self.trajectories = np.zeros((n, self.horizon, d), dtype=np.float32)
        for i in range(n):
            le = int(lengths[i])
            rseg = raw[i, :le]
            if le >= self.horizon:
                raw_pad[i] = rseg[: self.horizon]
            else:
                raw_pad[i, :le] = rseg
                if le > 0:
                    if pad_short == "last":
                        raw_pad[i, le:] = rseg[-1]
                    else:
                        raw_pad[i, le:] = 0.0
                else:
                    raw_pad[i].fill(0.0)

        self.raw_trajectories = raw_pad
        self.trajectories = normalize_data(raw_pad, self.stats)

    def __len__(self) -> int:
        return int(self.trajectories.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(self.trajectories[idx])
        out: dict[str, torch.Tensor] = {"trajectory": x}
        if self.cluster_ids is not None:
            out["cluster_id"] = torch.tensor(self.cluster_ids[idx], dtype=torch.long)
        return out
