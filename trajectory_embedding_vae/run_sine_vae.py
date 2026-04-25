#!/usr/bin/env python3
"""
Train a trajectory VAE on the sine / neg_sine zarr and write ``embeddings.npy`` + ``encoder.pt``.

Artifacts match ``trajectory_embedding`` (``embeddings.npy`` shape ``(n_episodes, latent_dim)``,
``train_meta.json``, ``encoder.pt``) so you can swap paths in ``--episode-embeddings`` /
``Embeddings_GMM/fit_embedding_gmm.py`` / diffusion without code changes.

Run from repo root::

    python trajectory_embedding_vae/run_sine_vae.py

or::

    python run_trajectory_embedding_vae_sine.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from trajectory_embedding_vae.dataset import load_episode_states
from trajectory_embedding_vae.train import VAETrainConfig, train_vae_encoder


def _maybe_plot(
    emb: np.ndarray,
    cluster_ids: np.ndarray | None,
    out_path: Path,
) -> None:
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
    if cluster_ids is None:
        plt.scatter(z[:, 0], z[:, 1], s=18, alpha=0.75)
    else:
        m0 = cluster_ids == 0
        m1 = cluster_ids == 1
        plt.scatter(z[m0, 0], z[m0, 1], s=18, alpha=0.75, label="sine")
        plt.scatter(z[m1, 0], z[m1, 1], s=18, alpha=0.75, label="neg_sine")
        plt.legend()
    plt.title("VAE latent means (PCA-2)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Wrote plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_ds = _REPO_ROOT / "data" / "sine_neg_sine_100.zarr"
    parser.add_argument("--dataset", type=str, default=str(default_ds), help="Zarr directory path.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_vae_sine"), help="Directory for encoder.pt, embeddings.npy, train_meta.json.",)
    parser.add_argument("--horizon", type=int, default=64, help="Trajectory length (pad/truncate).")
    parser.add_argument("--latent-dim", type=int, default=2, help="Latent size E; use the same value as triplet --embed-dim for interchangeable pipelines.",)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta", type=float, default=1.0, help="KL weight in ELBO.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--ensure-data", action="store_true", help="If the dataset is missing, run generate_sine_dataset.py with defaults.",)
    parser.add_argument( "--plot", action="store_true", help="Save PCA-2 scatter of latent means next to the checkpoint (requires matplotlib).",)
    args = parser.parse_args()

    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        if args.ensure_data:
            gen = _REPO_ROOT / "generate_sine_dataset.py"
            if not gen.is_file():
                raise FileNotFoundError(f"Dataset missing and generator not found: {gen}")
            subprocess.check_call([sys.executable, str(gen), "--out", dataset_path])
        else:
            raise FileNotFoundError(
                f"Dataset not found: {dataset_path}. "
                f"Run `{sys.executable} generate_sine_dataset.py` or pass --ensure-data."
            )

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
        _, _, cluster_ids = load_episode_states(dataset_path)
        print(f"emb: {emb.shape}")
        _maybe_plot(emb, cluster_ids, _REPO_ROOT / "results" / "plots" / "trajectory_embedding_vae" / "embedding_pca2.png")


if __name__ == "__main__":
    main()
