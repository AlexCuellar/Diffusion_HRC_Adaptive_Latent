#!/usr/bin/env python3
"""
Fit a Bayesian GMM on episode embeddings in the **same normalized space** as diffusion
(``PushTStateDataset._episode_emb_norm``), save the model, and optionally plot.
``--episode-embeddings`` may point to ``trajectory_embedding`` or ``trajectory_embedding_vae``
outputs (same ``(n_episodes, E)`` ``.npy`` layout).

Example::

    python embeddings_gmm/fit_embedding_gmm.py \\
        --dataset data/fetch_human_data/human_03_aug.zarr \\
        --episode-embeddings checkpoints/trajectory_vae_fetch/embeddings.npy \\
        --out checkpoints/GMM/gmm_fetch.joblib \\
        --plot results/plots/GMM/gmm_fetch_pca.png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_human_prediction.dataset import PushTStateDataset

from embeddings_gmm.GMM import AdaptiveBehaviorGMM


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=str, default=_ROOT / "data" / "fetch_human_data" /"human_02_aug.zarr", help="Zarr dataset path.")
    p.add_argument("--episode-embeddings", type=str, default=_ROOT / "checkpoints" / "trajectory_vae_fetch" / "embeddings.npy", help="embeddings.npy (n_episodes, E).")
    p.add_argument("--pred-horizon", type=int, default=32)
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--action-horizon", type=int, default=1)
    p.add_argument("--n-components", type=int, default=4)
    p.add_argument("--weight-concentration-prior", type=float, default=1e-3)
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=_ROOT / "checkpoints" / "GMM" / "gmm_fetch.joblib", help="Output joblib path for the fitted GMM.")
    p.add_argument("--plot", type=str, default=_ROOT / "results" / "plots" / "GMM" / "gmm_plot_fetch.png", help="Optional PNG path for PCA/2D visualization.")
    args = p.parse_args()

    ds = PushTStateDataset(
        dataset_path=os.path.expanduser(args.dataset),
        pred_horizon=args.pred_horizon,
        obs_horizon=args.obs_horizon,
        action_horizon=args.action_horizon,
        episode_embeddings=os.path.expanduser(args.episode_embeddings),
    )
    if ds.embedding_dim <= 0:
        raise RuntimeError("episode_embeddings must be set so the dataset has embedding_dim > 0.")
    X = ds._episode_emb_norm
    if X is None:
        raise RuntimeError("Missing _episode_emb_norm on dataset.")
    X = np.asarray(X, dtype=np.float64)

    gmm = AdaptiveBehaviorGMM(
        X,
        n_components=args.n_components,
        weight_concentration_prior=args.weight_concentration_prior,
        max_iter=args.max_iter,
        random_state=args.seed,
    )
    out_path = Path(os.path.expanduser(args.out))
    gmm.save(out_path)
    print(f"Saved GMM ({X.shape[0]} points, dim {X.shape[1]}) -> {out_path}")

    if args.plot:
        gmm.plot_embedding_space(X, args.plot)
        print(f"Wrote plot -> {args.plot}")
        
    # Sample 10000 embeddings from the GMM
    sampled_embeddings = gmm.sample_behavior(10000)
    print(f"Sampled {sampled_embeddings.shape[0]} embeddings from the GMM")
    # Plot the sampled embeddings
    gmm.plot_embedding_space(sampled_embeddings, _ROOT / "results" / "plots" / "GMM" / "sampled_embeddings.png")
    print(f"Wrote plot -> sampled_embeddings.png")

if __name__ == "__main__":
    main()
