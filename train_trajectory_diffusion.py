#!/usr/bin/env python3
"""
Backward-compatible entry: runs the **sine** trajectory diffusion CLI.

Shared implementation: ``trajectory_diffusion.core`` (:class:`TrajectoryDiffusion`).
Fetch: ``python train_trajectory_diffusion_fetch.py`` or ``python -m trajectory_diffusion.run_fetch``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from trajectory_diffusion.core import TrajectoryDiffusion, load_norm_stats, save_norm_stats
from trajectory_diffusion.run_sine import main

__all__ = ["TrajectoryDiffusion", "load_norm_stats", "save_norm_stats", "main"]

if __name__ == "__main__":
    main()
