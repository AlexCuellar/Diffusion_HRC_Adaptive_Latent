"""Train trajectory VAE (reconstruction + KL to standard normal)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from trajectory_embedding_vae.dataset import FullTrajectoryDataset
from .model import TrajectoryVAE


@dataclass
class VAETrainConfig:
    dataset_path: str
    checkpoint_dir: str
    horizon: int = 64
    latent_dim: int = 16
    batch_size: int = 32
    epochs: int = 250
    lr: float = 3e-4
    beta: float = 1.0
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    state_key: str = "state"
    pad_short: str = "last"


def train_vae_encoder(cfg: VAETrainConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device(cfg.device)
    ds = FullTrajectoryDataset(
        cfg.dataset_path,
        horizon=cfg.horizon,
        state_key=cfg.state_key,
        pad_short=cfg.pad_short,
    )
    trajs = ds.trajectories
    n = len(ds)

    model = TrajectoryVAE(
        traj_dim=ds.dim,
        horizon=cfg.horizon,
        latent_dim=cfg.latent_dim,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    ckpt_dir = Path(os.path.expanduser(cfg.checkpoint_dir))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "config": asdict(cfg),
        "stats": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in ds.stats.items()},
        "horizon": cfg.horizon,
        "state_dim": ds.dim,
        "latent_dim": cfg.latent_dim,
        "encoder_type": "vae",
    }
    with open(ckpt_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    history_rec: list[float] = []
    history_kl: list[float] = []
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(n)
        recs: list[float] = []
        kls: list[float] = []
        for start in range(0, n, cfg.batch_size):
            batch_idx = order[start : start + cfg.batch_size]
            if batch_idx.size == 0:
                continue
            x = torch.from_numpy(trajs[batch_idx]).to(device, non_blocking=True)
            x_hat, mu, logvar = model(x)
            rec = F.mse_loss(x_hat, x)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            loss = rec + cfg.beta * kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            recs.append(float(rec.detach().cpu()))
            kls.append(float(kl.detach().cpu()))

        history_rec.append(float(np.mean(recs)) if recs else 0.0)
        history_kl.append(float(np.mean(kls)) if kls else 0.0)

    torch.save(
        {"model": model.state_dict(), "config": asdict(cfg)},
        ckpt_dir / "encoder.pt",
    )

    with torch.no_grad():
        model.eval()
        x_all = torch.from_numpy(trajs).to(device)
        emb = model.encode_mu(x_all).cpu().numpy()
    np.save(ckpt_dir / "embeddings.npy", emb.astype(np.float32))

    return {
        "history_rec": history_rec,
        "history_kl": history_kl,
        "checkpoint_dir": str(ckpt_dir),
        "num_trajectories": n,
    }
