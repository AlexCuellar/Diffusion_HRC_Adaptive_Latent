"""
Shared trajectory DDPM: :class:`TrajectoryDiffusion`, checkpoint I/O, normalization helpers.

Domain-specific CLIs and plotting: ``diffusion_human.py`` (human prediction on fetch).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.utils.data import DataLoader

from diffusion_human_prediction.dataset import PushTStateDataset, normalize_data, unnormalize_data
from diffusion_human_prediction.network import ConditionalUnet1D
from diffusion_human_prediction.train import train


def save_norm_stats(stats: dict, path: str | Path) -> None:
    serializable = {}
    for k, v in stats.items():
        serializable[k] = {kk: vv.tolist() for kk, vv in v.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)


def load_norm_stats(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict[str, np.ndarray]] = {}
    for k, v in raw.items():
        out[k] = {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()}
    return out


class TrajectoryDiffusion:
    """
    Conditional 1D U-Net trajectory diffusion (DDPM) with global conditioning.

    Global condition = flattened obs window + **embedding** (``dataset.embedding_dim``).
    At sampling time, embeddings come from a fitted GMM (:meth:`load_embedding_gmm`) or an
    explicit ``embedding`` array (see :meth:`sample_trajectories`).
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        *,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] | list[int] | None = None,
        kernel_size: int = 5,
        num_train_timesteps: int = 100,
        beta_schedule: str = "squaredcos_cap_v2",
        clip_sample: bool = True,
        prediction_type: str = "epsilon",
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        self.diffusion_step_embed_dim = diffusion_step_embed_dim
        self.down_dims = list(down_dims) if down_dims is not None else [128, 256, 512]
        self.kernel_size = kernel_size
        self.num_train_timesteps = num_train_timesteps
        self.beta_schedule = beta_schedule
        self.clip_sample = clip_sample
        self.prediction_type = prediction_type

        self.noise_pred_net: ConditionalUnet1D | None = None
        self.noise_scheduler: DDPMScheduler | None = None
        self._config: dict[str, Any] | None = None
        self._norm_stats: dict[str, dict[str, np.ndarray]] | None = None
        self._embedding_gmm: Any = None

    def build_model(self, action_dim: int, global_cond_dim: int) -> None:
        self.noise_pred_net = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=self.diffusion_step_embed_dim,
            down_dims=self.down_dims,
            kernel_size=self.kernel_size,
        ).to(self.device)
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.num_train_timesteps,
            beta_schedule=self.beta_schedule,
            clip_sample=self.clip_sample,
            prediction_type=self.prediction_type,
        )

    def train(
        self,
        dataset: PushTStateDataset,
        *,
        epochs: int = 150,
        batch_size: int = 32,
        num_workers: int = 0,
        checkpoint_dir: str | Path | None = None,
        save_checkpoint: bool = True,
    ) -> None:
        action_dim = dataset.stats["action"]["min"].shape[0]
        obs_dim = dataset.stats["obs"]["min"].shape[0]
        embed_dim = int(dataset.embedding_dim)
        global_cond_dim = dataset.obs_horizon * obs_dim + embed_dim

        self.build_model(action_dim, global_cond_dim)

        assert self.noise_pred_net is not None
        assert self.noise_scheduler is not None

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
        )

        ema, _ = train(
            self.noise_pred_net,
            dataloader,
            self.noise_scheduler,
            self.device,
            obs_horizon=dataset.obs_horizon,
            num_epochs=epochs,
        )
        ema.copy_to(self.noise_pred_net.parameters())

        self._config = {
            "pred_horizon": dataset.pred_horizon,
            "obs_horizon": dataset.obs_horizon,
            "action_horizon": dataset.action_horizon,
            "action_dim": int(action_dim),
            "obs_dim": int(obs_dim),
            "embedding_dim": embed_dim,
            "num_train_timesteps": self.noise_scheduler.config.num_train_timesteps,
        }
        self._norm_stats = dataset.stats

        if save_checkpoint and checkpoint_dir is not None:
            ckpt_dir = Path(os.path.expanduser(checkpoint_dir))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.noise_pred_net.state_dict(), ckpt_dir / "noise_pred_net.pt")
            save_norm_stats(dataset.stats, str(ckpt_dir / "norm_stats.json"))
            with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(self._config, f, indent=2)
            print(f"Saved checkpoint and stats under {ckpt_dir}")

    def load_checkpoint(self, checkpoint_dir: str | Path) -> None:
        ckpt_dir = Path(os.path.expanduser(checkpoint_dir))
        config_path = ckpt_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing config: {config_path}")

        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)

        action_dim = int(cfg["action_dim"])
        obs_dim = int(cfg["obs_dim"])
        obs_horizon = int(cfg["obs_horizon"])
        embedding_dim = int(cfg.get("embedding_dim", 0))
        global_cond_dim = obs_horizon * obs_dim + embedding_dim

        self.num_train_timesteps = int(cfg.get("num_train_timesteps", self.num_train_timesteps))
        self.build_model(action_dim, global_cond_dim)

        assert self.noise_pred_net is not None
        state_path = ckpt_dir / "noise_pred_net.pt"
        if not state_path.is_file():
            raise FileNotFoundError(f"Missing weights: {state_path}")
        self.noise_pred_net.load_state_dict(torch.load(state_path, map_location=self.device))

        stats_path = ckpt_dir / "norm_stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(f"Missing normalization stats: {stats_path}")
        self._norm_stats = load_norm_stats(stats_path)
        self._config = cfg

    def load_embedding_gmm(self, path: str | Path) -> None:
        """Load a fitted :class:`embeddings_gmm.GMM.AdaptiveBehaviorGMM` (joblib)."""
        from embeddings_gmm.GMM import AdaptiveBehaviorGMM

        self._embedding_gmm = AdaptiveBehaviorGMM.load(path)

    @torch.no_grad()
    def sample_trajectories(
        self,
        dataset: PushTStateDataset,
        num_samples: int,
        num_inference_steps: int | None = None,
        *,
        embedding: np.ndarray | None = None,
        embedding_gmm: Any = None,
        obs_cond: torch.Tensor | None = None,
    ) -> np.ndarray:
        """
        DDPM sampling in **normalized** action space (same scale as training targets).

        - Default: sample ``num_samples`` embedding vectors from ``embedding_gmm`` or
          :meth:`load_embedding_gmm`.
        - Override: ``embedding`` of shape ``(E,)`` or ``(num_samples, E)`` (raw, not normalized);
          normalized internally with ``dataset.stats['embedding']``.
        """
        if self.noise_pred_net is None or self.noise_scheduler is None:
            raise RuntimeError("Call train() or load_checkpoint() before sampling.")
        self.noise_pred_net.eval()
        pred_horizon = dataset.pred_horizon
        obs_horizon = dataset.obs_horizon
        if num_inference_steps is None:
            num_inference_steps = self.noise_scheduler.config.num_train_timesteps

        self.noise_scheduler.set_timesteps(num_inference_steps, device=self.device)

        rng = np.random.default_rng(0)
        idxs = rng.integers(0, len(dataset), size=num_samples)
        obs_batches = [dataset[i]["obs"] for i in idxs]
        if obs_cond is None:
            nobs = torch.from_numpy(np.stack(obs_batches, axis=0)).to(self.device)
            obs_cond = nobs[:, :obs_horizon, :].flatten(start_dim=1).to(dtype=torch.float32)
        elif obs_cond.shape[1] == dataset.obs_dim:
            obs_cond = obs_cond.to(self.device)
            obs_cond = torch.tile(obs_cond, (num_samples, obs_horizon))
        elif obs_cond.shape[1] == obs_horizon*dataset.obs_dim:
            obs_cond = obs_cond.to(self.device)
            obs_cond = torch.tile(obs_cond, (num_samples, 1))
        # print(f"obs_cond shape: {obs_cond.shape}")
        # print("obs_cond before cat")
        # print(obs_cond)
        embed_dim = int(dataset.embedding_dim)
        if "embedding" not in dataset.stats:
            raise KeyError("Dataset stats missing 'embedding'.")

        gmm = embedding_gmm if embedding_gmm is not None else self._embedding_gmm
        if embedding is not None:
            raw = np.asarray(embedding, dtype=np.float32)
            if raw.ndim == 1:
                raw = np.tile(raw[None, :], (num_samples, 1))
            elif raw.ndim == 2 and raw.shape[0] == 1:
                raw = np.tile(raw, (num_samples, 1))
            if raw.shape != (num_samples, embed_dim):
                raise ValueError(f"embedding must be (E,) or ({num_samples}, {embed_dim}), got {raw.shape}")
            emb_np = normalize_data(raw, dataset.stats["embedding"])
        else:
            if gmm is None:
                raise RuntimeError(
                    "No embedding GMM loaded. Call load_embedding_gmm(path) or pass embedding_gmm= to sample_trajectories."
                )
            gd = int(gmm.embedding_dim)
            if gd != embed_dim:
                raise ValueError(f"GMM embedding dim {gd} != dataset embedding_dim {embed_dim}")
            emb_np = np.asarray(gmm.sample_behavior(num_samples), dtype=np.float32)

        nc = torch.from_numpy(emb_np).to(device=self.device, dtype=obs_cond.dtype)
        obs_cond = torch.cat([obs_cond, nc], dim=-1)
        # print("obs_cond after cat:")
        # print(obs_cond)
        action_dim = dataset.stats["action"]["min"].shape[0]
        sample = torch.randn(num_samples, pred_horizon, action_dim, device=self.device)

        for t in self.noise_scheduler.timesteps:
            t_b = torch.full((num_samples,), t, device=self.device, dtype=torch.long)
            noise_pred = self.noise_pred_net(sample, t_b, global_cond=obs_cond)
            sample = self.noise_scheduler.step(noise_pred, t, sample).prev_sample

        return sample.cpu().numpy()

    @torch.no_grad()
    def sample_unnormalized_actions(
        self,
        dataset: PushTStateDataset,
        num_samples: int,
        num_inference_steps: int | None = None,
        *,
        embedding: np.ndarray | None = None,
        embedding_gmm: Any = None,
        obs_cond: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Like :meth:`sample_trajectories` then unnormalize to real action units."""
        norm = self.sample_trajectories(
            dataset,
            num_samples,
            num_inference_steps=num_inference_steps,
            embedding=embedding,
            embedding_gmm=embedding_gmm,
            obs_cond=obs_cond,
        )
        return unnormalize_data(norm, dataset.stats["action"])
