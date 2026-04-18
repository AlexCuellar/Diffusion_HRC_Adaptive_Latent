"""Spatial similarity between fixed-length trajectories."""

from __future__ import annotations

import numpy as np


def pairwise_mean_step_l2(trajs: np.ndarray) -> np.ndarray:
    """
    Pairwise spatial distance matrix for full episodes.

    Args:
        trajs: (N, T, D)

    Returns:
        (N, N) where entry[i, j] = mean_t ||trajs[i, t] - trajs[j, t]||_2
    """
    if trajs.ndim != 3:
        raise ValueError(f"Expected trajs (N, T, D), got shape {trajs.shape}")
    diff = trajs[:, None, :, :] - trajs[None, :, :, :]
    return np.linalg.norm(diff, axis=-1).mean(axis=-1)
