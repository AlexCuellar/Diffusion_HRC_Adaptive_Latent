#!/usr/bin/env python3
"""
Augment fetch-game trajectory zarrs (``ReplayBuffer`` layout: ``data/state``, ``data/action``,
``meta/episode_ends``) by adding low-amplitude, low-frequency sinusoids to **x,y** only.
If ``state`` is ``(T,3)`` (x, y, time from teleop), the time column is left unchanged; ``action`` stays ``(T,2)``.

Augmentation strength is **reduced** near draggable objects and deletion zones (smooth falloff from
distance to expanded hazard geometry). Proximity uses the **original** trajectory before the sine
offset is applied.

**Temporal / speed resampling** (optional, default on): each augmented episode picks a speed factor
in ``[--speed-min, --speed-max]`` (default ``0.5`` to ``2.0``). The demonstration is resampled
with **linear interpolation** along the piecewise-linear path in index space: faster than real time
(factor ``> 1``) yields **fewer** waypoints; slower (factor ``< 1``) yields **more**. Resampling is
applied before the sine offset.

Example::

    python envs/fetch_augment_trajectories.py \\
        --in data/fetch_human_01.zarr \\
        --out data/fetch_human_aug.zarr \\
        --num 500 \\
        --seed 0

Visualize every episode in a zarr (writes one PNG, no window)::

    python -c "from envs.fetch_augment_trajectories import render_fetch_with_zarr_trajectories; \\
        render_fetch_with_zarr_trajectories('data/out.zarr', save_path='preview.png')"
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Iterable, Sequence

import numpy as np
import zarr

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from diffusion_human_prediction.replay_buffer import ReplayBuffer

try:
    from envs.fetch_env import HEIGHT, SIZE_MULTIPLY, WIDTH
except ImportError:
    from fetch_env import HEIGHT, SIZE_MULTIPLY, WIDTH


def default_object_centers() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]

def deletion_zones_xywh() -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Match ``FetchGame.set_game`` pygame.Rect geometry (left, top, width, height)."""
    sz = float(SIZE_MULTIPLY)
    w = 50.0 * sz
    h = 50.0 * sz
    cx = WIDTH / 2.0 - 25.0 * sz
    robot_top = 96.0 * sz
    user_top = HEIGHT - 96.0 * sz
    robot = (cx, robot_top, w, h)
    user = (cx, user_top, w, h)
    return robot, user

def point_to_axis_aligned_rect_distance(
    px: np.ndarray, py: np.ndarray, rect: tuple[float, float, float, float]
) -> np.ndarray:
    """Distance from points to rectangle boundary (0 if inside). ``rect`` is (left, top, w, h)."""
    left, top, w, h = rect
    right = left + w
    bottom = top + h
    dx = np.maximum(left - px, 0.0) + np.maximum(px - right, 0.0)
    dy = np.maximum(top - py, 0.0) + np.maximum(py - bottom, 0.0)
    return np.sqrt(dx * dx + dy * dy)

def min_distance_to_circles(
    xy: np.ndarray, centers: Sequence[tuple[float, float]], radii: float | np.ndarray
) -> np.ndarray:
    """``xy`` (T, 2). Per-step minimum positive distance to circle boundaries (0 inside disk)."""
    if not centers:
        return np.full(xy.shape[0], np.inf, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    d = np.linalg.norm(xy[:, None, :] - c[None, :, :], axis=2)
    if isinstance(radii, (int, float)):
        r = float(radii)
        sep = d - r
    else:
        r = np.asarray(radii, dtype=np.float64)
        sep = d - r[None, :]
    return np.maximum(sep, 0.0).min(axis=1)

def min_distance_to_rects(
    xy: np.ndarray, rects: Iterable[tuple[float, float, float, float]]
) -> np.ndarray:
    px, py = xy[:, 0], xy[:, 1]
    stacks = [point_to_axis_aligned_rect_distance(px, py, r) for r in rects]
    return np.minimum.reduce(stacks) if stacks else np.full(xy.shape[0], np.inf, dtype=np.float64)

def hazard_distance_per_step(
    xy: np.ndarray,
    object_centers: Sequence[tuple[float, float]],
    object_hazard_radius: float,
    deletion_rects: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    d_obj = min_distance_to_circles(xy, object_centers, object_hazard_radius)
    d_del = min_distance_to_rects(xy, deletion_rects)
    return np.minimum(d_obj, d_del*2)

def augmentation_weight(
    dist: np.ndarray, zero_at_or_below: float, full_at_or_above: float
) -> np.ndarray:
    """
    ``w = 0`` when ``dist <= zero_at_or_below`` (strong suppression near hazards),
    ``w = 1`` when ``dist >= full_at_or_above``, linear in between.
    """
    if full_at_or_above <= zero_at_or_below:
        full_at_or_above = zero_at_or_below + 1e-3
    w = (dist - zero_at_or_below) / (full_at_or_above - zero_at_or_below)
    return np.clip(w, 0.2, 1.0)

def _interp_rows_along_index(
    arr: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """
    Piecewise-linear interpolation of ``arr`` (T, D) along row index.

    ``u`` shape (U,) with values in ``[0, T - 1]``. Each output row is a convex combination of
    adjacent rows of ``arr``.
    """
    t = arr.shape[0]
    if t == 0:
        raise ValueError("Cannot interpolate empty trajectory.")
    if t == 1:
        return np.repeat(arr.astype(np.float64, copy=False), u.shape[0], axis=0)
    u = np.asarray(u, dtype=np.float64)
    u = np.clip(u, 0.0, float(t - 1))
    k = np.floor(u).astype(np.int64)
    k = np.clip(k, 0, t - 2)
    frac = u - k.astype(np.float64)
    a0 = arr[k].astype(np.float64, copy=False)
    a1 = arr[k + 1].astype(np.float64, copy=False)
    out = (1.0 - frac)[:, None] * a0 + frac[:, None] * a1
    return out


def resample_episode_speed_linear(
    episode: dict[str, np.ndarray],
    speed_factor: float,
) -> dict[str, np.ndarray]:
    """
    Change apparent demonstration speed by resampling along linear segments between waypoints.

    ``speed_factor``: ``> 1`` means fewer samples (faster motion along the same path), ``< 1`` means
    more samples (slower). Length becomes ``max(2, round(T / speed_factor))``.
    """
    sf = float(speed_factor)
    if sf <= 0 or not np.isfinite(sf):
        raise ValueError(f"speed_factor must be positive and finite, got {speed_factor}")

    base = np.asarray(episode["state"], dtype=np.float64)
    if base.ndim != 2:
        raise ValueError(f"state must be 2-D, got {base.shape}")
    t_len = base.shape[0]
    if t_len < 2:
        return {k: np.asarray(v, dtype=np.float32).copy() for k, v in episode.items()}

    t_new = int(max(2, round(t_len / sf)))
    u = np.linspace(0.0, float(t_len - 1), t_new, dtype=np.float64)

    out_ep: dict[str, np.ndarray] = {}
    for key, val in episode.items():
        v = np.asarray(val)
        if v.shape[0] != t_len:
            raise ValueError(
                f"Episode key {key!r} has length {v.shape[0]} != state length {t_len}"
            )
        if v.ndim == 1:
            v2 = v[:, None]
            interp = _interp_rows_along_index(v2, u)
            out_ep[key] = interp[:, 0].astype(np.float32)
        else:
            out_ep[key] = _interp_rows_along_index(v, u).astype(np.float32)
    return out_ep


def build_sine_offset(
    t: int, rng: np.random.Generator, amp_scale: float, freq_lo: float, freq_hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """Returns ``offset_x, offset_y`` each shape ``(t,)``."""
    if t < 2:
        z = np.zeros(t, dtype=np.float64)
        return z, z
    u = np.linspace(0.0, 1.0, t, dtype=np.float64)
    freq = rng.uniform(freq_lo, freq_hi)
    phx = rng.uniform(0.0, 2.0 * np.pi)
    phy = rng.uniform(0.0, 2.0 * np.pi)
    amp_x = amp_scale * rng.uniform(0.5, 1.0)
    amp_y = amp_scale * rng.uniform(0.5, 1.0)
    ox = amp_x * np.sin(2.0 * np.pi * freq * u + phx)
    oy = amp_y * np.sin(2.0 * np.pi * freq * u + phy)
    return ox, oy

def load_episodes(zarr_path: str) -> tuple[list[dict[str, np.ndarray]], list[str]]:
    """Read all episodes as dicts of numpy arrays (copies). Returns (episodes, data_keys)."""
    path = os.path.expanduser(zarr_path)
    root = zarr.open(path, mode="r")
    if "data" not in root or "meta" not in root or "episode_ends" not in root["meta"]:
        raise ValueError(f"Not a ReplayBuffer-style zarr: {path}")
    ends = np.asarray(root["meta"]["episode_ends"][:])
    if ends.size == 0:
        return [], list(root["data"].keys())
    data_keys = list(root["data"].keys())
    if "state" not in data_keys or "action" not in data_keys:
        raise ValueError("Expected at least data/state and data/action in zarr.")
    episodes: list[dict[str, np.ndarray]] = []
    for ep in range(ends.size):
        start = 0 if ep == 0 else int(ends[ep - 1])
        stop = int(ends[ep])
        ep_dict: dict[str, np.ndarray] = {}
        for k in data_keys:
            ep_dict[k] = np.asarray(root["data"][k][start:stop], dtype=np.float32).copy()
        episodes.append(ep_dict)
    return episodes, data_keys

def augment_episode(
    episode: dict[str, np.ndarray],
    rng: np.random.Generator,
    object_centers: Sequence[tuple[float, float]],
    object_hazard_radius: float,
    deletion_rects: Sequence[tuple[float, float, float, float]],
    amp_scale: float,
    freq_lo: float,
    freq_hi: float,
    atten_zero: float,
    atten_full: float,
    clip_bounds: tuple[float, float, float, float] | None,
) -> dict[str, np.ndarray]:
    base = np.asarray(episode["state"], dtype=np.float64)
    if base.ndim != 2 or base.shape[1] < 2:
        raise ValueError(f"state must be (T, D) with D>=2, got {base.shape}")
    pos = base[:, :2]
    rest = base[:, 2:] if base.shape[1] > 2 else None
    t = pos.shape[0]
    ox, oy = build_sine_offset(t, rng, amp_scale, freq_lo, freq_hi)
    dist = hazard_distance_per_step(
        pos.astype(np.float64), object_centers, object_hazard_radius, deletion_rects
    )
    w = augmentation_weight(dist, atten_zero, atten_full)
    dx = w * ox
    dy = w * oy
    new_xy = pos + np.stack([dx, dy], axis=1)
    if clip_bounds is not None:
        xmin, ymin, xmax, ymax = clip_bounds
        new_xy[:, 0] = np.clip(new_xy[:, 0], xmin, xmax)
        new_xy[:, 1] = np.clip(new_xy[:, 1], ymin, ymax)
    new_xy = new_xy.astype(np.float32)
    out = {k: v.copy() for k, v in episode.items()}
    if rest is not None:
        out["state"] = np.concatenate([new_xy, rest.astype(np.float32)], axis=1)
    else:
        out["state"] = new_xy
    out["action"] = new_xy
    return out

def main() -> None:
    p = argparse.ArgumentParser(description="Sine-augment fetch trajectories in zarr (ReplayBuffer format).")
    p.add_argument("--in", dest="in_path", required=True, help="Input zarr directory.")
    p.add_argument("--out", dest="out_path", required=True, help="Output zarr directory (created).")
    p.add_argument("--num", type=int, required=True, help="Number of augmented episodes to write.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include-source", action="store_true", help="If set, copy all source episodes to the output before augmented ones.")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output path.")
    p.add_argument("--object-hazard-radius", type=float, default=None, help="Treat each object as a disk of this radius (px) for proximity (default: 20*SIZE_MULTIPLY + margin).")
    p.add_argument("--atten-zero-dist", type=float, default=0.0, help="Augmentation weight 0 when hazard distance <= this (after object/deletion geometry).")
    p.add_argument("--atten-full-dist", type=float, default=90.0, help="Augmentation weight 1 when hazard distance >= this (linear ramp in between).")
    p.add_argument("--amp-scale", type=float, default=15.0, help="Max sine amplitude scale (pixels).")
    p.add_argument("--freq-lo", type=float, default=0.35, help="Min cycles per trajectory.")
    p.add_argument("--freq-hi", type=float, default=0.55, help="Max cycles per trajectory.")
    p.add_argument("--no-clip", action="store_true", help="Do not clip augmented coordinates to the board.")
    p.add_argument("--speed-min", type=float, default=0.3, help="Minimum per-episode speed factor for linear resampling (0.5 = half speed, more points).")
    p.add_argument("--speed-max", type=float, default=1.3, help="Maximum per-episode speed factor (2.0 = double speed, fewer points).")
    p.add_argument("--no-speed-resample", action="store_true", help="Disable temporal resampling; keep original waypoint counts before sine augmentation.")
    args = p.parse_args()

    if float(args.speed_min) <= 0 or float(args.speed_max) <= 0:
        raise SystemExit("--speed-min and --speed-max must be positive.")
    if float(args.speed_min) > float(args.speed_max):
        raise SystemExit("--speed-min must be <= --speed-max.")

    in_path = os.path.expanduser(args.in_path)
    out_path = os.path.expanduser(args.out_path)
    if not os.path.isdir(in_path):
        raise SystemExit(f"Input not found or not a directory: {in_path}")
    if os.path.exists(out_path) and os.listdir(out_path) and not args.overwrite:
        raise SystemExit(f"Output exists and is non-empty: {out_path} (pass --overwrite)")

    episodes, _keys = load_episodes(in_path)
    if not episodes:
        raise SystemExit("No episodes in input zarr.")

    object_centers = default_object_centers()

    sz = float(SIZE_MULTIPLY)
    base_obj_r = 20.0 * sz + 22.0
    obj_radius = float(args.object_hazard_radius) if args.object_hazard_radius is not None else base_obj_r

    robot_r, user_r = deletion_zones_xywh()
    deletion_rects = [robot_r, user_r]

    rng = np.random.default_rng(args.seed)

    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.isdir(out_path):
        shutil.rmtree(out_path)
    store = zarr.DirectoryStore(out_path)
    buffer = ReplayBuffer.create_empty_zarr(storage=store)

    clip_bounds = None if args.no_clip else (0.0, 0.0, float(WIDTH), float(HEIGHT))

    n_written = 0
    if args.include_source:
        for ep in episodes:
            buffer.add_episode({k: np.asarray(v, dtype=np.float32) for k, v in ep.items()})
            n_written += 1

    n_src = len(episodes)
    for _ in range(args.num):
        src = episodes[int(rng.integers(0, n_src))]
        if not args.no_speed_resample:
            speed = float(rng.uniform(float(args.speed_min), float(args.speed_max)))
            src = resample_episode_speed_linear(src, speed)
        aug = augment_episode(
            src,
            rng,
            object_centers,
            obj_radius,
            deletion_rects,
            args.amp_scale,
            args.freq_lo,
            args.freq_hi,
            float(args.atten_zero_dist),
            float(args.atten_full_dist),
            clip_bounds,
        )
        buffer.add_episode({k: np.asarray(v, dtype=np.float32) for k, v in aug.items()})
        n_written += 1

    print(f"Wrote {n_written} episodes -> {out_path}")


if __name__ == "__main__":
    main()
