#!/usr/bin/env python3
"""
Train a trajectory VAE on fetch zarr: ``state`` is ``(T, 3)`` (x, y, time) and ``action`` is ``(T, 2)`` (x, y) from teleop; encoding uses ``--state-key`` (default full observation).

Uses :class:`trajectory_embedding.dataset.FullTrajectoryDataset` with ``horizon``: shorter episodes
are **padded at the end** (``--pad-short zero`` or ``last``; default **zero** for this script).
Longer episodes are truncated to the prefix. Normalization uses valid timesteps only (see dataset).

Writes ``embeddings.npy``, ``train_meta.json``, and ``encoder.pt`` under ``--checkpoint-dir``.

Run from repo root::

    python trajectory_embedding_vae/run_fetch_vae.py --dataset data/fetch_human_aug.zarr

or::

    python run_trajectory_embedding_vae_fetch.py --dataset data/fetch_human_aug.zarr
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from trajectory_embedding_vae.train import VAETrainConfig, train_vae_encoder


def _maybe_plot(emb: np.ndarray, out_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    x = emb.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    z = x @ vt[:2].T

    plt.figure(figsize=(6, 5))
    plt.scatter(z[:, 0], z[:, 1], s=18, alpha=0.75)
    plt.title("VAE latent means (PCA-2) — fetch trajectories")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Wrote plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, required=True, help="Zarr directory (ReplayBuffer layout with data/state).")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_vae_fetch_cyclic"), help="Directory for encoder.pt, embeddings.npy, train_meta.json.")
    parser.add_argument("--horizon", type=int, default=512, help="Fixed length: truncate longer episodes; pad shorter ones (see --pad-short).")
    parser.add_argument("--pad-short", type=str, choices=("zero", "last"), default="zero", help="How to pad episodes shorter than --horizon after the last valid step.")
    parser.add_argument("--latent-dim", type=int, default=2, help="Latent size E; match downstream --embed-dim when swapping encoders.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=1.0, help="KL weight in ELBO.")
    parser.add_argument("--state-key", type=str, default="state", help="Zarr key for VAE trajectories (default state: (T,3) x,y,time).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--plot", action="store_true", help="Save PCA-2 scatter of latent means (requires matplotlib).")
    args = parser.parse_args()

    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = VAETrainConfig(
        dataset_path=dataset_path,
        checkpoint_dir=args.checkpoint_dir,
        horizon=args.horizon,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        seed=args.seed,
        device=device,
        state_key=args.state_key,
        pad_short=args.pad_short,
    )
    out = train_vae_encoder(cfg)
    print(
        f"Trained VAE on {out['num_trajectories']} trajectories; "
        f"final recon MSE {out['history_rec'][-1]:.5f}, KL {out['history_kl'][-1]:.5f}; "
        f"artifacts in {out['checkpoint_dir']}"
    )

    if args.plot:
        ckpt_dir = Path(out["checkpoint_dir"])
        emb = np.load(ckpt_dir / "embeddings.npy")
        print(f"emb: {emb.shape}")
        _maybe_plot(emb, _REPO_ROOT / "results" / "plots" / "trajectory_embedding_vae" / "fetch_embedding_pca2.png")


if __name__ == "__main__":
    main()
