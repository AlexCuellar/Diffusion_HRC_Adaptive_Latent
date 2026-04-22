#!/usr/bin/env python3
"""
End-to-end script: train a small trajectory embedding on the sine / neg_sine zarr dataset.

Expects the zarr produced by ``generate_sine_dataset.py`` (default path matches trajectory diffusion).

Run from repo root::

    python trajectory_embedding/run_sine_embedding.py

or::

    python run_trajectory_embedding_sine.py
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

from trajectory_embedding.dataset import load_episode_states
from trajectory_embedding.train import TripletTrainConfig, train_triplet_encoder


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
    plt.title("Trajectory embeddings (PCA-2 of L2-normalized vectors)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Wrote plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_ds = _REPO_ROOT / "data" / "sine_neg_sine_100.zarr"
    parser.add_argument("--dataset", type=str, default=str(default_ds), help="Zarr directory path.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_REPO_ROOT / "checkpoints" / "trajectory_embedding_sine"), help="Directory for encoder.pt, embeddings.npy, train_meta.json.")
    parser.add_argument("--horizon", type=int, default=64, help="Trajectory length (pad/truncate).")
    parser.add_argument("--embed-dim", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--margin", type=float, default=0.2, help="Triplet margin in embedding space.")
    parser.add_argument( "--spatial-neg-margin", type=float, default=0.02, help="When mining negatives, require extra spatial separation beyond (anchor, positive).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--ensure-data", action="store_true", help="If the dataset is missing, run generate_sine_dataset.py with defaults.")
    parser.add_argument("--plot", action="store_true", help="Save a PCA-2 scatter of embeddings next to the checkpoint (requires matplotlib).")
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
    cfg = TripletTrainConfig(
        dataset_path=dataset_path,
        checkpoint_dir=args.checkpoint_dir,
        horizon=args.horizon,
        embed_dim=args.embed_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        margin=args.margin,
        spatial_neg_margin=args.spatial_neg_margin,
        seed=args.seed,
        device=device,
    )
    out = train_triplet_encoder(cfg)
    print(
        f"Trained on {out['num_trajectories']} trajectories; "
        f"final mean triplet loss {out['history'][-1]:.5f}; "
        f"artifacts in {out['checkpoint_dir']}"
    )

    if args.plot:
        ckpt_dir = Path(out["checkpoint_dir"])
        emb = np.load(ckpt_dir / "embeddings.npy")
        _, _, cluster_ids = load_episode_states(dataset_path)
        _maybe_plot(_REPO_ROOT / "results" / "plots" / "trajectory_embedding" / "embedding_pca2.png")


if __name__ == "__main__":
    main()
