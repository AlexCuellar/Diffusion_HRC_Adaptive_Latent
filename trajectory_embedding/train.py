"""Train trajectory encoder with triplet margin loss (spatial mining)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from trajectory_embedding.dataset import FullTrajectoryDataset
from trajectory_embedding.model import TrajectoryEncoder1DCNN
from trajectory_embedding.similarity import pairwise_mean_step_l2


@dataclass
class TripletTrainConfig:
    dataset_path: str
    checkpoint_dir: str
    horizon: int = 64
    embed_dim: int = 16
    batch_size: int = 32
    epochs: int = 200
    lr: float = 3e-4
    margin: float = 0.2
    spatial_neg_margin: float = 0.02
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


def _mine_triplets(
    spatial_dist: np.ndarray,
    anchor_idx: np.ndarray,
    rng: np.random.Generator,
    spatial_neg_margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each anchor, positive = spatially nearest other trajectory.
    Negative = random among trajectories farther in space than (anchor, positive) by ``spatial_neg_margin``.
    """
    n = spatial_dist.shape[0]
    pos = np.zeros_like(anchor_idx)
    neg = np.zeros_like(anchor_idx)
    for b, i in enumerate(anchor_idx.tolist()):
        row = spatial_dist[i].copy()
        row[i] = np.inf
        j = int(np.argmin(row))
        pos[b] = j
        d_ij = float(spatial_dist[i, j])
        far_mask = (spatial_dist[i] > d_ij + spatial_neg_margin) & (np.arange(n) != i)
        far_mask[j] = False
        candidates = np.flatnonzero(far_mask)
        if candidates.size == 0:
            choices = [k for k in range(n) if k not in (i, j)]
            neg[b] = int(rng.choice(choices))
        else:
            neg[b] = int(rng.choice(candidates))
    return pos, neg


def train_triplet_encoder(cfg: TripletTrainConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device(cfg.device)
    ds = FullTrajectoryDataset(cfg.dataset_path, horizon=cfg.horizon)
    trajs = ds.trajectories
    spatial = pairwise_mean_step_l2(ds.raw_trajectories)
    n = len(ds)

    model = TrajectoryEncoder1DCNN(traj_dim=ds.dim, embed_dim=cfg.embed_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    ckpt_dir = Path(os.path.expanduser(cfg.checkpoint_dir))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "config": asdict(cfg),
        "stats": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ds.stats.items()},
        "horizon": cfg.horizon,
        "state_dim": ds.dim,
    }
    with open(ckpt_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    history: list[float] = []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(n)
        losses: list[float] = []
        for start in range(0, n, cfg.batch_size):
            batch_idx = order[start : start + cfg.batch_size]
            if batch_idx.size == 0:
                continue
            pos_idx, neg_idx = _mine_triplets(spatial, batch_idx, rng, cfg.spatial_neg_margin)

            xa = torch.from_numpy(trajs[batch_idx]).to(device, non_blocking=True)
            xp = torch.from_numpy(trajs[pos_idx]).to(device, non_blocking=True)
            xn = torch.from_numpy(trajs[neg_idx]).to(device, non_blocking=True)
            za = model(xa)
            zp = model(xp)
            zn = model(xn)
            loss = F.triplet_margin_loss(za, zp, zn, margin=cfg.margin, p=2, eps=1e-6)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))

        mean_loss = float(np.mean(losses)) if losses else 0.0
        history.append(mean_loss)

    ckpt = {
        "model": model.state_dict(),
        "config": asdict(cfg),
    }
    torch.save(ckpt, ckpt_dir / "encoder.pt")

    with torch.no_grad():
        model.eval()
        emb = model(torch.from_numpy(trajs).to(device)).cpu().numpy()
    np.save(ckpt_dir / "embeddings.npy", emb)

    return {"history": history, "checkpoint_dir": str(ckpt_dir), "num_trajectories": n}
