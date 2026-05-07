#!/usr/bin/env python3
"""
Fetch (2D pixel) trajectory diffusion CLI: same model class as sine, fetch-oriented defaults + plots.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from diffusion_human_prediction.dataset import PushTStateDataset, normalize_data
from diffusion_human_prediction.trajectory_diffusion import TrajectoryDiffusion

try:
    from envs.fetch_env import HEIGHT, WIDTH, FetchGame
except ImportError:
    from fetch_env import HEIGHT, WIDTH, FetchGame  # type: ignore

_TRAJ_PALETTE: list[tuple[int, int, int]] = [
    (41, 128, 185),
    (39, 174, 96),
    (142, 68, 173),
    (211, 84, 0),
    (192, 57, 43),
    (22, 160, 133),
    (243, 156, 18),
    (52, 73, 94),
    (127, 140, 141),
    (44, 62, 80),
]


def _default_object_centers() -> list[tuple[float, float]]:
    """Same default layout as ``fetch_teleop_record`` / augment scripts."""
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]


def _parse_object_centers(spec: str) -> list[tuple[float, float]]:
    """``'x,y;x,y'`` or ``'x:y;x:y'`` segments (semicolon between pairs)."""
    spec = spec.strip()
    if not spec:
        return []
    out: list[tuple[float, float]] = []
    for part in [p.strip() for p in spec.split(";") if p.strip()]:
        if ":" in part:
            xs, ys = part.split(":", 1)
            out.append((float(xs.strip()), float(ys.strip())))
        elif "," in part:
            bits = [b.strip() for b in part.split(",") if b.strip()]
            if len(bits) != 2:
                raise ValueError(
                    f"Expected one x,y per ';' segment, got {part!r}. "
                    "Example: '266,300;320,300'."
                )
            out.append((float(bits[0]), float(bits[1])))
        else:
            bits = part.split()
            if len(bits) != 2:
                raise ValueError(f"Expected two numbers in {part!r}")
            out.append((float(bits[0]), float(bits[1])))
    return out


def _trajectories_to_polylines(
    trajectories: np.ndarray, max_trajectories: int
) -> tuple[list[list[tuple[float, float]]], list[tuple[int, int, int]]]:
    """First ``max_trajectories`` paths as list of (x,y) tuples + per-path RGB."""
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(f"Expected (B, T, 2), got {trajectories.shape}")
    n = min(int(trajectories.shape[0]), max(1, int(max_trajectories)))
    polylines: list[list[tuple[float, float]]] = []
    colors: list[tuple[int, int, int]] = []
    for i in range(n):
        row = trajectories[i]
        polylines.append([(float(row[t, 0]), float(row[t, 1])) for t in range(row.shape[0])])
        colors.append(_TRAJ_PALETTE[i % len(_TRAJ_PALETTE)])
    return polylines, colors


def plot_fetch_trajectories_on_env(
    trajectories: np.ndarray,
    save_path: str,
    *,
    object_locations: list[tuple[float, float]] | None = None,
    max_trajectories: int = 80,
    traj_line_width: int = 2,
) -> None:
    """
    Render ``FetchGame`` once with sampled paths overlaid (``FetchGame.render(..., trajs=...)``).

    ``trajectories`` are unnormalized pixel (x, y) in board coordinates, shape ``(B, T, 2)``.
    """
    import pygame

    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(f"Expected (B, T, 2), got {trajectories.shape}")

    centers = object_locations if object_locations else _default_object_centers()
    pygame.init()
    env = FetchGame(centers, dt=0.1)
    env.show_human_target_marker = False

    trajs, traj_colors = _trajectories_to_polylines(trajectories, max_trajectories)
    img = env.render(
        mode="rgb_array",
        trajs=trajs,
        update_window=False,
        traj_line_width=traj_line_width,
        traj_point_radius=0,
        traj_line_color=None,
        traj_colors=traj_colors,
    )

    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.imsave(save_path, img)
    print(f"Wrote in-situ fetch render ({len(trajs)} trajectories overlaid) -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default=str(_REPO_ROOT / "data" / "fetch_human_data" / "human_02_aug.zarr"), help="Fetch zarr (ReplayBuffer layout: state/action (T,2), meta/episode_ends)",)
    parser.add_argument("--episode-embeddings", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_vae_fetch" / "embeddings.npy"), help="embeddings.npy (n_episodes, E), aligned with zarr episode order")
    parser.add_argument("--embedding-gmm", type=str, default=str(_REPO_ROOT / "checkpoints" / "GMM" / "gmm_fetch.joblib"), help="Joblib GMM for sampling (omit with --skip-sampling)")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_diffusion_fetch_cyclic"), help="Directory for checkpoint.pt")
    parser.add_argument("--pred-horizon", type=int, default=32)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-sampling", action="store_true")
    parser.add_argument("--load-checkpoint", type=str, default="")
    parser.add_argument("--plot-path", type=str, default=str(_REPO_ROOT / "results" / "plots" / "trajectory_diffusion_fetch" / "sampled_trajectories.png"), help="Path to save the plot")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--objects", type=str, default="", help="Override object centers for the render backdrop; 'x,y;x,y' with semicolons between pairs (default: teleop layout).")
    parser.add_argument("--max-trajectories-on-plot", type=int, default=80, help="Cap overlaid paths so the board stays readable.")
    parser.add_argument("--traj-line-width", type=int, default=2, help="Polyline width passed to FetchGame.render")
    parser.add_argument("--personalize-demo", action="store_true", help="Run optional GMM posterior personalization + embedding-space plot (experimental)")
    parser.add_argument("--personalize-iters", type=int, default=0, help="With --personalize-demo, number of update_posterior calls")
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    emb_path = os.path.expanduser(str(args.episode_embeddings).strip())
    dataset = PushTStateDataset(
        dataset_path=dataset_path,
        pred_horizon=args.pred_horizon,
        obs_horizon=args.obs_horizon,
        action_horizon=args.action_horizon,
        episode_embeddings=emb_path,
    )

    td = TrajectoryDiffusion(device=device)
    if args.load_checkpoint:
        print(f"Loading checkpoint from {args.load_checkpoint}")
        td.load_checkpoint(args.load_checkpoint)
    else:
        print("Training from scratch")
        td.train(
            dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            checkpoint_dir=args.checkpoint_dir,
        )

    gmm_path = str(args.embedding_gmm).strip()
    if gmm_path:
        td.load_embedding_gmm(gmm_path)
        print(f"Loaded embedding GMM from {gmm_path}")

    plot_base = args.plot_path
    stem, suf = os.path.splitext(plot_base)
    if not suf:
        stem, suf = plot_base, ".png"

    if args.skip_sampling:
        return

    if not gmm_path:
        raise ValueError("Pass --embedding-gmm PATH for sampling, or use --skip-sampling.")

    out_path = f"{stem}_gmm{suf}"
    if args.personalize_demo:
        print("Running optional GMM personalization demo")
        td._embedding_gmm.random_state = 2
        sampled_embedding = td._embedding_gmm.sample_behavior(1)
        print(f"sampled_embedding: {sampled_embedding}")
        for _ in range(max(1, args.personalize_iters)):
            td._embedding_gmm.update_posterior(sampled_embedding)
        gmm_plot = _REPO_ROOT / "results" / "plots" / "GMM" / "personalized_gmm_fetch.png"
        gmm_plot.parent.mkdir(parents=True, exist_ok=True)
        td._embedding_gmm.plot_embedding_space(sampled_embedding, gmm_plot)
        print(f"gmm pi: {td._embedding_gmm.pi}")
        out_path = f"{stem}_personalized{suf}"
        # SAVE PERSONALIZED GMM
        # gmm_path = str(_REPO_ROOT / "checkpoints" / "GMM" / "personalized_gmm_fetch.joblib")
        # td._embedding_gmm.save(gmm_path)
        # print(f"Saved personalized GMM -> {gmm_path}")

    # set obs_cond to be the first point in a random episode
    obs_cond = torch.tensor([[WIDTH // 2, HEIGHT - 70, 0]], dtype=torch.float32)
    # NORMALIZE THE OBS_COND
    obs_cond = normalize_data(obs_cond, dataset.stats["obs"]).to(device)
    print(f"obs_cond: {obs_cond}")
    print("Sampling fetch trajectories (GMM conditioning)")
    real_scale = td.sample_unnormalized_actions(
        dataset,
        num_samples=args.num_samples,
        embedding_gmm=td._embedding_gmm,
        obs_cond=obs_cond,
    )
    print("real_scale shape:", real_scale.shape)
    obj_layout = _parse_object_centers(args.objects) if args.objects.strip() else None
    plot_fetch_trajectories_on_env(
        real_scale,
        out_path,
        object_locations=obj_layout,
        max_trajectories=args.max_trajectories_on_plot,
        traj_line_width=args.traj_line_width,
    )


if __name__ == "__main__":
    main()
