"""
Build and save 100 synthetic trajectories (50 sine first-cycle, 50 neg_sine first-cycle)
as a zarr dataset compatible with diffusion/replay_buffer.py and diffusion/dataset.py.

Each episode stores a separate `cluster` series (shape (T, 2), float32) as one-hot:
``[1, 0]`` = sine (cluster 0), ``[0, 1]`` = neg_sine (cluster 1).
This is not part of `state` / observations; it is only used as a conditioning tag for diffusion_human_prediction.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import zarr

# Project root = parent of this file (so `import diffusion` works)
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_human_prediction.replay_buffer import ReplayBuffer


def one_cycle_angles(num_steps: int) -> np.ndarray:
    """One full period on [0, 2*pi), length num_steps."""
    return np.linspace(0.0, 0.5 * np.pi, num_steps, endpoint=False)


def build_episode(
    kind: str,
    amplitude: float,
    num_steps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (state, action), each shape (num_steps, 1)."""
    t = one_cycle_angles(num_steps)
    if kind == "sine":
        y = amplitude * np.sin(t)
    elif kind == "neg_sine":
        y = -amplitude * np.sin(t)
    else:
        raise ValueError(kind)

    # Tiny smooth jitter so trajectories are not identical but stay in-cluster.
    noise = rng.normal(0.0, 0.012, size=num_steps)
    y = y + noise

    y = y.astype(np.float32)[:, None]
    # Align state with action along the trajectory (matches common RL-style dumps).
    state = y.copy()
    action = y.copy()
    return state, action

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default=str(_ROOT / "data" / "sine_neg_sine_100.zarr"),
        help="Output zarr directory path.",
    )
    parser.add_argument("--num-steps", type=int, default=64, help="Timesteps per episode.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out_path = os.path.expanduser(args.out)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    # Two tight amplitude bands so clusters stay obvious (sine vs neg_sine shape).
    amp_sine = rng.uniform(0.6, 1.4, size=50)
    amp_neg_sin = rng.uniform(0.6, 1.4, size=50)

    store = zarr.DirectoryStore(out_path)
    buffer = ReplayBuffer.create_empty_zarr(storage=store)

    oh0 = np.array([[1.0, 0.0]], dtype=np.float32)
    oh1 = np.array([[0.0, 1.0]], dtype=np.float32)
    for a in amp_sine:
        s, a_ = build_episode("sine", float(a), args.num_steps, rng)
        cluster = np.repeat(oh0, args.num_steps, axis=0)
        buffer.add_episode({"state": s, "action": a_, "cluster": cluster})

    for a in amp_neg_sin:
        s, a_ = build_episode("neg_sine", float(a), args.num_steps, rng)
        cluster = np.repeat(oh1, args.num_steps, axis=0)
        buffer.add_episode({"state": s, "action": a_, "cluster": cluster})

    print(f"Wrote {buffer.n_episodes} episodes, {buffer.n_steps} steps -> {out_path}")


if __name__ == "__main__":
    main()
