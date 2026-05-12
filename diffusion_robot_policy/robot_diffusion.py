"""Robot-policy diffusion wrapper for fetch trajectories."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.utils.data import DataLoader

from diffusion_robot_policy.dataset import (
    PushTStateDataset,
    make_mixed_horizon_indices,
    normalize_data,
    unnormalize_data,
)
from diffusion_robot_policy.network import ConditionalUnet1D
from diffusion_robot_policy.train import train


def _save_stats(stats: dict[str, dict[str, np.ndarray]], path: str | Path) -> None:
    payload: dict[str, dict[str, list[float]]] = {}
    for key, value in stats.items():
        payload[key] = {k: np.asarray(v).tolist() for k, v in value.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

def _load_stats(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in raw.items()}

class RobotDiffusionPolicy:
    """
    DDPM robot policy for fetch trajectories.

    Uses mixed-horizon action indices by default:
    dense_prefix=16, total_horizon=64, sparse_stride=4.

    For embedding-conditioned checkpoints, optionally attach an
    :class:`~embeddings_gmm.GMM.AdaptiveBehaviorGMM` via :meth:`load_embedding_gmm`; then
    :meth:`sample_trajectories` can draw latents from it when ``human_embedding`` is omitted
    (same idea as human ``TrajectoryDiffusion``).
    """

    def __init__(
        self,
        device: str | torch.device | None = None,
        *,
        diffusion_step_embed_dim: int = 128,
        down_dims: tuple[int, ...] | list[int] = (128, 256, 512),
        kernel_size: int = 5,
        num_train_timesteps: int = 100,
        beta_schedule: str = "squaredcos_cap_v2",
        clip_sample: bool = True,
        prediction_type: str = "epsilon",
        dense_prefix: int = 16,
        total_horizon: int = 64,
        sparse_stride: int = 4,
        robot_dt: float = 0.05,
    ) -> None:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        self.diffusion_step_embed_dim = int(diffusion_step_embed_dim)
        self.down_dims = list(down_dims)
        self.kernel_size = int(kernel_size)
        self.num_train_timesteps = int(num_train_timesteps)
        self.beta_schedule = beta_schedule
        self.clip_sample = bool(clip_sample)
        self.prediction_type = prediction_type

        self.dense_prefix = int(dense_prefix)
        self.total_horizon = int(total_horizon)
        self.sparse_stride = int(sparse_stride)
        self.action_sample_indices = make_mixed_horizon_indices(
            dense_prefix=self.dense_prefix,
            total_horizon=self.total_horizon,
            sparse_stride=self.sparse_stride,
        )
        self.pred_horizon = int(self.action_sample_indices.size)
        self.robot_dt = robot_dt
        self.noise_pred_net: ConditionalUnet1D | None = None
        self.noise_scheduler: DDPMScheduler | None = None
        self.stats: dict[str, dict[str, np.ndarray]] | None = None
        self.config: dict[str, Any] | None = None
        self.obs_horizon: int | None = None
        self.action_horizon: int | None = None
        self.obs_dim: int | None = None
        self.action_dim: int | None = None
        self.embedding_dim: int = 0
        self._embedding_gmm: Any | None = None

    def load_embedding_gmm(self, path: str | Path) -> None:
        """Load a fitted :class:`embeddings_gmm.GMM.AdaptiveBehaviorGMM` (joblib) for sampling-time latents."""
        from embeddings_gmm.GMM import AdaptiveBehaviorGMM

        self._embedding_gmm = AdaptiveBehaviorGMM.load(path)

    def _build_model(self, action_dim: int, global_cond_dim: int) -> None:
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

    def build_dataset(self, dataset_path: str, *, obs_horizon: int, action_horizon: int) -> PushTStateDataset:
        return PushTStateDataset(
            dataset_path=os.path.expanduser(dataset_path),
            pred_horizon=self.pred_horizon,
            obs_horizon=int(obs_horizon),
            action_horizon=int(action_horizon),
            raw_pred_horizon=self.total_horizon,
            action_sample_indices=self.action_sample_indices,
        )

    def train_policy(
        self,
        dataset: PushTStateDataset,
        *,
        epochs: int = 100,
        batch_size: int = 64,
        num_workers: int = 0,
    ) -> dict[str, Any]:
        action_dim = int(dataset.stats["action"]["min"].shape[0])
        obs_dim = int(dataset.stats["obs"]["min"].shape[0])
        self.embedding_dim = int(getattr(dataset, "embedding_dim", 0) or 0)
        global_cond_dim = int(dataset.obs_horizon) * obs_dim + self.embedding_dim
        self._build_model(action_dim, global_cond_dim)
        assert self.noise_pred_net is not None
        assert self.noise_scheduler is not None

        dataloader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=True,
            num_workers=int(num_workers),
            pin_memory=self.device.type == "cuda",
        )
        ema, _ = train(
            self.noise_pred_net,
            dataloader,
            self.noise_scheduler,
            self.device,
            obs_horizon=int(dataset.obs_horizon),
            num_epochs=int(epochs),
        )
        ema.copy_to(self.noise_pred_net.parameters())

        self.stats = dataset.stats
        self.obs_horizon = int(dataset.obs_horizon)
        self.action_horizon = int(dataset.action_horizon)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = {
            "obs_horizon": self.obs_horizon,
            "action_horizon": self.action_horizon,
            "pred_horizon": int(dataset.pred_horizon),
            "raw_pred_horizon": int(dataset.raw_pred_horizon),
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "embedding_dim": int(self.embedding_dim),
            "dense_prefix": self.dense_prefix,
            "total_horizon": self.total_horizon,
            "sparse_stride": self.sparse_stride,
            "action_sample_indices": self.action_sample_indices.tolist(),
            "num_train_timesteps": int(self.noise_scheduler.config.num_train_timesteps),
        }
        return {"num_samples": len(dataset), "config": self.config}

    def save_policy(self, checkpoint_dir: str | Path) -> None:
        if self.noise_pred_net is None or self.stats is None or self.config is None:
            raise RuntimeError("Train or load a policy before saving.")
        ckpt_dir = Path(os.path.expanduser(str(checkpoint_dir)))
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.noise_pred_net.state_dict(), ckpt_dir / "noise_pred_net.pt")
        _save_stats(self.stats, ckpt_dir / "norm_stats.json")
        with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2)

    def load_policy(self, checkpoint_dir: str | Path) -> None:
        ckpt_dir = Path(os.path.expanduser(str(checkpoint_dir)))
        with open(ckpt_dir / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        self.dense_prefix = int(cfg["dense_prefix"])
        self.total_horizon = int(cfg["total_horizon"])
        self.sparse_stride = int(cfg["sparse_stride"])
        self.action_sample_indices = np.asarray(cfg["action_sample_indices"], dtype=np.int64)
        self.pred_horizon = int(cfg["pred_horizon"])
        self.obs_horizon = int(cfg["obs_horizon"])
        self.action_horizon = int(cfg["action_horizon"])
        self.obs_dim = int(cfg["obs_dim"])
        self.action_dim = int(cfg["action_dim"])
        self.embedding_dim = int(cfg.get("embedding_dim", 0))
        self.num_train_timesteps = int(cfg.get("num_train_timesteps", self.num_train_timesteps))
        self.config = cfg
        self.stats = _load_stats(ckpt_dir / "norm_stats.json")
        global_cond_dim = self.obs_horizon * self.obs_dim + self.embedding_dim
        self._build_model(self.action_dim, global_cond_dim)
        assert self.noise_pred_net is not None
        self.noise_pred_net.load_state_dict(torch.load(ckpt_dir / "noise_pred_net.pt", map_location=self.device))

    def _get_reward(self, points_unnormalized: torch.Tensor, human_pred: np.ndarray, human_pred_dt: float = 0.1) -> torch.Tensor:
        '''
        Get the reward for the given points and human prediction.
        This is calculated as the minimum distance between any pair of points in the points_unnormalized and the human prediction. 
        '''
        # Expand shapes to (B, Nx, 1, 2) and (1, 1, Ny, 2) to trigger broadcasting
        # This computes the difference for every pair of points (Nx, Ny) across the batch
        human_pred_tensor = torch.from_numpy(human_pred).to(device=points_unnormalized.device, dtype=points_unnormalized.dtype)
        B, Nx, _ = points_unnormalized.shape
        K, Ny, _ = human_pred_tensor.shape
        # Match the time step pairs of the points and the human prediction
        timestep_of_human_pred = torch.arange(0, Ny * human_pred_dt, human_pred_dt)
        timestep_of_points_dense = torch.arange(self.robot_dt, self.dense_prefix * self.robot_dt, self.robot_dt)
        timestep_of_points_sparse = torch.arange(self.dense_prefix * self.robot_dt, self.total_horizon * self.robot_dt, self.robot_dt * self.sparse_stride)
        timestep_of_points = torch.cat([timestep_of_points_dense, timestep_of_points_sparse])
        # print(f"timestep_of_points: {timestep_of_points}")
        # print(f"timestep_of_human_pred: {timestep_of_human_pred}")
        # print(f"Nx: {Nx}, Ny: {Ny}")
        
        # 2. Pre-calculate Temporal Mapping
        # Find the index in batch_times closest to each value in query_times
        # (Nx, 1) - (1, Ny) -> (Nx, Ny)
        time_diffs = torch.abs(timestep_of_human_pred.unsqueeze(1) - timestep_of_points.unsqueeze(0))
        nearest_batch_idx = torch.argmin(time_diffs, dim=0) # Shape: (Ny,)
        # print(f"nearest_batch_idx: {nearest_batch_idx.shape}")
        # 3. Align the trajectories
        # Select the points from the batch that match the query timestamps
        # matched_batch_points shape: (B, Ny, 2)
        matched_batch_points = human_pred_tensor[:, nearest_batch_idx, :]
        # print(f"matched_batch_points: {matched_batch_points.shape}")    
        # 4. Calculate Distances
        # query_trajs: (K, Ny, 2), matched_batch_points: (B, Ny, 2)
        # Use broadcasting to get (B, K, Ny, 2) differences
        diff = matched_batch_points.unsqueeze(1) - points_unnormalized.unsqueeze(0)
        # print(f"diff: {diff.shape}")
        # Calculate Euclidean distance for each point pair: (B, K, Ny)
        dists = torch.norm(diff, dim=-1)
        # print(f"dists: {dists.shape}")
        # 5. Reduction
        # For each batch/query pair (B, K), find the minimum distance along the trajectory
        min_dists, _ = dists.min(dim=-1) # Shape: (B, K)
        # print(f"min_dists: {min_dists.shape}")
        # Average over the K queries
        return min_dists.mean(dim=0) # Shape: (B)

    def _diffusion_step(self, sample: torch.Tensor, t: torch.Tensor, obs_cond: torch.Tensor, human_pred: np.ndarray | None = None, human_pred_dt: float = 0.1) -> torch.Tensor:
        t_b = torch.full((sample.shape[0],), t, device=self.device, dtype=torch.long)
        noise_pred = self.noise_pred_net(sample, t_b, global_cond=obs_cond)
        step = self.noise_scheduler.step(noise_pred, t, sample)
        if human_pred is None:
            return step.prev_sample
        else:
            prev_sample = step.prev_sample
            orignial_sample = step.pred_original_sample
            points_unnormalized = unnormalize_data(
                orignial_sample.cpu(), self.stats["action"]
            )
            with torch.no_grad():
                rewards = self._get_reward(points_unnormalized, human_pred, human_pred_dt)
                rewards = 10.0 * rewards
                try:
                    probs = torch.softmax(rewards, dim=0)
                    sampled_indices = torch.multinomial(
                        probs, num_samples=points_unnormalized.shape[0], replacement=True
                    )
                except:
                    print("SOFTMAX ERROR: ", rewards)
                    probs = torch.ones(points_unnormalized.shape[0]) / points_unnormalized.shape[0]
                    sampled_indices = torch.multinomial(
                        probs, num_samples=points_unnormalized.shape[0], replacement=True
                    )
                return prev_sample[sampled_indices]
        
    @torch.no_grad()
    def sample_trajectories(
        self,
        obs: np.ndarray | torch.Tensor,
        *,
        num_samples: int = 1,
        num_inference_steps: int | None = None,
        unnormalize: bool = True,
        human_pred: np.ndarray | None = None,
        human_pred_dt: float = 0.1,
        human_embedding: np.ndarray | None = None,
        embedding_gmm: Any | None = None,
    ) -> np.ndarray:
        if self.noise_pred_net is None or self.noise_scheduler is None:
            raise RuntimeError("Train or load a policy before sampling.")
        if self.stats is None or self.obs_horizon is None or self.obs_dim is None or self.action_dim is None:
            raise RuntimeError("Policy stats/config are missing.")

        obs_np = np.asarray(obs, dtype=np.float32)
        if obs_np.ndim == 1:
            obs_np = obs_np[None, None, :]
        elif obs_np.ndim == 2:
            obs_np = obs_np[None, :, :]
        elif obs_np.ndim != 3:
            raise ValueError(f"obs must be (D,), (H,D), or (B,H,D); got {obs_np.shape}")

        if obs_np.shape[-1] != self.obs_dim:
            raise ValueError(f"obs last dim must be {self.obs_dim}, got {obs_np.shape[-1]}")

        if obs_np.shape[1] < self.obs_horizon:
            pad = np.repeat(obs_np[:, -1:, :], self.obs_horizon - obs_np.shape[1], axis=1)
            obs_np = np.concatenate([obs_np, pad], axis=1)
        elif obs_np.shape[1] > self.obs_horizon:
            obs_np = obs_np[:, : self.obs_horizon, :]

        if obs_np.shape[0] == 1 and num_samples > 1:
            obs_np = np.repeat(obs_np, int(num_samples), axis=0)
        elif obs_np.shape[0] != int(num_samples):
            raise ValueError(f"obs batch ({obs_np.shape[0]}) must equal num_samples ({num_samples})")

        nobs = normalize_data(obs_np, self.stats["obs"]).astype(np.float32)
        obs_cond = torch.from_numpy(nobs).to(self.device).flatten(start_dim=1)

        edim = int(self.embedding_dim or 0)
        if edim > 0:
            if "embedding" not in self.stats:
                raise RuntimeError("norm_stats.json missing 'embedding' stats for conditioned policy.")
            if human_embedding is not None:
                he = np.asarray(human_embedding, dtype=np.float32)
                if he.ndim == 1:
                    he = np.tile(he.reshape(1, -1), (int(num_samples), 1))
                elif he.ndim == 2 and he.shape[0] == 1:
                    he = np.tile(he, (int(num_samples), 1))
                if he.shape[1] != edim:
                    raise ValueError(f"human_embedding dim {he.shape[1]} != policy embedding_dim {edim}")
                emb_part = normalize_data(he, self.stats["embedding"]).astype(np.float32)
            else:
                gmm_src = embedding_gmm if embedding_gmm is not None else self._embedding_gmm
                if gmm_src is None:
                    raise RuntimeError(
                        "Embedding-conditioned policy: pass human_embedding= (raw), or call "
                        "load_embedding_gmm(path), or pass embedding_gmm= to sample_trajectories."
                    )
                gd = int(gmm_src.embedding_dim)
                if gd != edim:
                    raise ValueError(f"GMM embedding dim {gd} != policy embedding_dim {edim}")
                # Same convention as human trajectory diffusion: GMM lives in normalized embedding space.
                emb_part = np.asarray(gmm_src.sample_behavior(int(num_samples)), dtype=np.float32)
            obs_cond = torch.cat(
                [obs_cond, torch.from_numpy(emb_part).to(self.device).float()],
                dim=-1,
            )

        if num_inference_steps is None:
            num_inference_steps = int(self.noise_scheduler.config.num_train_timesteps)
        self.noise_scheduler.set_timesteps(int(num_inference_steps), device=self.device)
        sample = torch.randn(int(num_samples), self.pred_horizon, self.action_dim, device=self.device)

        self.noise_pred_net.eval()
        for t in self.noise_scheduler.timesteps:
            rerank_pred = human_pred if edim == 0 else None
            sample = self._diffusion_step(sample, t, obs_cond, rerank_pred, human_pred_dt)

        out = sample.detach().cpu().numpy()
        if unnormalize:
            out = unnormalize_data(out, self.stats["action"])
        return out.astype(np.float32)
