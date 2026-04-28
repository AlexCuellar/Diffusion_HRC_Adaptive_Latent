#!/usr/bin/env python3
"""
Sine trajectory diffusion CLI (embedding + GMM conditioning).

Expected workflow:
1. ``generate_sine_dataset.py`` → zarr (optional ``cluster`` for analysis).
2. Trajectory encoder / VAE → ``embeddings.npy``.
3. ``embeddings_gmm/fit_embedding_gmm.py`` → joblib GMM.
4. This script: train or load diffusion; optional GMM-conditioned sampling + 1D plots.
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

from diffusion_human_prediction.dataset import PushTStateDataset
from diffusion_human_prediction.trajectory_diffusion import TrajectoryDiffusion


def plot_sine_trajectory_batch(
    trajectories: np.ndarray,
    save_path: str,
    title: str = "Sampled trajectories (unnormalized, action dim 1)",
) -> None:
    """``trajectories`` (B, T) or (B, T, 1): scalar action vs time."""
    if trajectories.ndim == 3:
        if trajectories.shape[-1] != 1:
            raise ValueError("Sine plot expects action_dim==1; got shape " + str(trajectories.shape))
        trajectories = trajectories[..., 0]
    elif trajectories.ndim != 2:
        raise ValueError(f"Expected (B, T) or (B, T, 1), got {trajectories.shape}")

    b, t = trajectories.shape
    x = np.arange(t)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(b):
        ax.plot(x, trajectories[i], alpha=max(0.08, min(0.5, 8.0 / b)), linewidth=1.2)
    ax.set_xlabel("time index")
    ax.set_ylabel("value")
    ax.set_title(title + f" (n={b})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default=str(_REPO_ROOT / "data" / "sine_neg_sine_100.zarr"), help="Zarr from generate_sine_dataset.py")
    parser.add_argument("--episode-embeddings", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_vae_sine" / "embeddings.npy"), help="embeddings.npy (n_episodes, E)")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_diffusion"), help="Directory for checkpoint.pt")
    parser.add_argument("--embedding-gmm", type=str, default=str(_REPO_ROOT / "checkpoints" / "GMM" / "gmm.joblib"), help="Joblib GMM (used when sampling unless --skip-sampling)")
    parser.add_argument("--pred-horizon", type=int, default=32)
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-sampling", action="store_true", help="Do not run GMM-conditioned sampling after train/load")
    parser.add_argument("--load-checkpoint", type=str, default="", help="Load instead of training")
    parser.add_argument("--plot-path", type=str, default=str(_REPO_ROOT / "results" / "plots" / "trajectory_diffusion" / "sampled_trajectories.png"), help="Path to save the plot")
    parser.add_argument("--num-samples", type=int, default=1000, help="Samples for post-train plotting")
    parser.add_argument("--personalize-demo", action="store_true", help="Run optional GMM posterior personalization + embedding-space plot (experimental)")
    parser.add_argument("--personalize-iters", type=int, default=20, help="With --personalize-demo, number of update_posterior calls")
    args = parser.parse_args()

    device = torch.device(args.device)
    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. Run generate_sine_dataset.py or pass --dataset."
        )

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

    gmm_for_sample = td._embedding_gmm
    out_path = f"{stem}_gmm{suf}"

    if args.personalize_demo:
        print("Running optional GMM personalization demo")
        sampled_embedding = np.asarray([[0.6, 0.7]], dtype=np.float32)
        for _ in range(max(1, args.personalize_iters)):
            td._embedding_gmm.update_posterior(sampled_embedding)
        gmm_for_sample = td._embedding_gmm
        gmm_plot = _REPO_ROOT / "results" / "plots" / "GMM" / "personalized_gmm.png"
        gmm_plot.parent.mkdir(parents=True, exist_ok=True)
        td._embedding_gmm.plot_embedding_space(sampled_embedding, gmm_plot)
        print(f"gmm pi: {td._embedding_gmm.pi}")
        print(f"gmm mu: {td._embedding_gmm.mu}")
        print(f"gmm sigma: {td._embedding_gmm.sigma}")
        print(f"Wrote plot -> {gmm_plot}")
        out_path = f"{stem}_personalized{suf}"

    print("Sampling trajectories (GMM conditioning)")
    real_scale = td.sample_unnormalized_actions(
        dataset,
        num_samples=args.num_samples,
        embedding_gmm=gmm_for_sample,
        obs_cond=torch.tensor([[0]], dtype=torch.float32),
    )
    print("real_scale shape:", real_scale.shape)

    mid = min(16, real_scale.shape[1] - 1)
    cluster_counts = np.zeros(2)
    for i in range(min(real_scale.shape[0], args.num_samples)):
        cluster = 0 if real_scale[i, mid, 0] < 0 else 1
        cluster_counts[cluster] += 1
    print(f"Heuristic cluster counts (sign of action at t={mid}): {cluster_counts}")

    plot_sine_trajectory_batch(real_scale, out_path, title="DDPM samples (sine, unnormalized)")
    print(f"Saved plot -> {out_path}")


if __name__ == "__main__":
    main()
