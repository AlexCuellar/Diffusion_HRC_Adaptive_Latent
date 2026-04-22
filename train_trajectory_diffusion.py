"""
Train a ConditionalUnet1D diffusion model on saved trajectories using components
from the diffusion/ package (dataset, network, train).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion.dataset import PushTStateDataset, unnormalize_data, normalize_data
from diffusion.network import ConditionalUnet1D
from diffusion.train import train


def _save_stats(stats: dict, path: str) -> None:
    serializable = {}
    for k, v in stats.items():
        serializable[k] = {kk: vv.tolist() for kk, vv in v.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

def _load_norm_stats(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, dict[str, np.ndarray]] = {}
    for k, v in raw.items():
        out[k] = {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()}
    return out

def plot_trajectory_batch(
    trajectories: np.ndarray,
    save_path: str,
    title: str = "Sampled trajectories (unnormalized)",
) -> None:
    """
    Plot a batch of 1D trajectories. `trajectories` shape (B, T) or (B, T, 1).
    """
    if trajectories.ndim == 3:
        if trajectories.shape[-1] != 1:
            raise ValueError("Only action_dim==1 is supported for plotting.")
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
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


class TrajectoryDiffusion:
    """
    Conditional 1D trajectory diffusion (DDPM) with ConditionalUnet1D.

    Initialize with scheduler and U-Net hyperparameters; call :meth:`train` with a
    :class:`PushTStateDataset`, or :meth:`load_checkpoint` then :meth:`sample_and_plot`.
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
        """Construct U-Net and DDPM scheduler for the given dimensions."""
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
        save_checkpoint: bool = True
    ) -> None:
        """
        Train the diffusion model on normalized trajectories from ``dataset``.

        If ``checkpoint_dir`` is set and ``save_checkpoint`` is True, saves
        ``noise_pred_net.pt``, ``norm_stats.json``, and ``config.json``.
        When ``sample_and_plot_after`` is True, runs sampling and saves a PNG
        (default path ``<checkpoint_dir>/sampled_trajectories.png`` if ``checkpoint_dir`` is set).
        """
        action_dim = dataset.stats["action"]["min"].shape[0]
        obs_dim = dataset.stats["obs"]["min"].shape[0]
        embed_dim = int(getattr(dataset, "embedding_dim", 0))
        cluster_tag_dim = int(getattr(dataset, "cluster_tag_dim", 0))
        global_cond_dim = dataset.obs_horizon * obs_dim + embed_dim + cluster_tag_dim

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
            dataset=dataset,
        )
        ema.copy_to(self.noise_pred_net.parameters())

        self._config = {
            "pred_horizon": dataset.pred_horizon,
            "obs_horizon": dataset.obs_horizon,
            "action_horizon": dataset.action_horizon,
            "action_dim": int(action_dim),
            "obs_dim": int(obs_dim),
            "embedding_dim": embed_dim,
            "cluster_tag_dim": int(cluster_tag_dim),
            "num_train_timesteps": self.noise_scheduler.config.num_train_timesteps,
        }
        self._norm_stats = dataset.stats

        if save_checkpoint and checkpoint_dir is not None:
            ckpt_dir = Path(os.path.expanduser(checkpoint_dir))
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.noise_pred_net.state_dict(), ckpt_dir / "noise_pred_net.pt")
            _save_stats(dataset.stats, str(ckpt_dir / "norm_stats.json"))
            with open(ckpt_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(self._config, f, indent=2)
            print(f"Saved checkpoint and stats under {ckpt_dir}")

    def load_checkpoint(self, checkpoint_dir: str | Path) -> None:
        """
        Load ``noise_pred_net.pt``, ``config.json``, and ``norm_stats.json`` from
        ``checkpoint_dir`` and rebuild networks to match the saved config.
        """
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
        cluster_tag_dim = int(cfg.get("cluster_tag_dim", 0))
        global_cond_dim = obs_horizon * obs_dim + embedding_dim + cluster_tag_dim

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
        self._norm_stats = _load_norm_stats(stats_path)
        self._config = cfg

    def load_embedding_gmm(self, path: str | Path) -> None:
        """Load a fitted :class:`Embeddings_GMM.GMM.AdaptiveBehaviorGMM` (joblib) for embedding conditioning."""
        from Embeddings_GMM.GMM import AdaptiveBehaviorGMM

        self._embedding_gmm = AdaptiveBehaviorGMM.load(path)

    @torch.no_grad()
    def sample_trajectories(
        self,
        dataset: PushTStateDataset,
        num_samples: int,
        num_inference_steps: int | None = None,
        p_cluster: float = 0.5,
        *,
        embedding: np.ndarray | None = None,
        embedding_gmm: Any = None,
    ) -> np.ndarray:
        """DDPM sampling in normalized action space using random obs windows from ``dataset``.

        Conditioning:
        - If ``dataset.embedding_dim > 0``, uses per-row embeddings already in the **normalized**
          diffusion space (same as ``dataset._episode_emb_norm``). Priority: explicit
          ``embedding`` (raw values passed through ``normalize_data`` with ``stats['embedding']``),
          else ``embedding_gmm`` or :meth:`load_embedding_gmm` (samples from the fitted GMM in
          normalized space), else random rows from ``dataset._episode_emb_norm``.
        - Else if cluster tags are used for the model, applies the legacy soft cluster
          ``[p_cluster, 1 - p_cluster]`` (raw) normalized with ``dataset.stats['cluster']``.
        Observations are already normalized by the dataset and are not re-normalized here.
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
        nobs = torch.from_numpy(np.stack(obs_batches, axis=0)).to(self.device)
        obs_cond = nobs[:, :obs_horizon, :].flatten(start_dim=1).to(dtype=torch.float32)
        obs_cond = 0.2 * torch.ones_like(obs_cond)
        embed_dim = int(getattr(dataset, "embedding_dim", 0))
        if embed_dim > 0:
            if "embedding" not in dataset.stats:
                raise KeyError("Dataset stats missing 'embedding'; pass episode_embeddings when building the dataset.")
            gmm = embedding_gmm if embedding_gmm is not None else self._embedding_gmm
            if gmm is not None:
                print("Sampling from GMM")
                gd = int(gmm.embedding_dim)
                if gd != embed_dim:
                    raise ValueError(f"GMM embedding dim {gd} != dataset embedding_dim {embed_dim}")
                emb_np = np.asarray(gmm.sample_behavior(num_samples), dtype=np.float32)
            elif embedding is not None:
                raw = np.asarray(embedding, dtype=np.float32)
                if raw.ndim == 1:
                    raw = np.tile(raw[None, :], (num_samples, 1))
                elif raw.ndim == 2 and raw.shape[0] == 1:
                    raw = np.tile(raw, (num_samples, 1))
                if raw.shape != (num_samples, embed_dim):
                    raise ValueError(f"embedding must be (E,) or ({num_samples}, {embed_dim}), got {raw.shape}")
                emb_np = normalize_data(raw, dataset.stats["embedding"])
            else:
                ep_emb = dataset._episode_emb_norm
                if ep_emb is None:
                    raise RuntimeError("Internal episode embeddings missing on dataset.")
                ep_ids = rng.integers(0, ep_emb.shape[0], size=num_samples)
                emb_np = ep_emb[ep_ids]
            nc = torch.from_numpy(emb_np).to(device=self.device, dtype=obs_cond.dtype)
            obs_cond = torch.cat([obs_cond, nc], dim=-1)
        elif getattr(dataset, "cluster_tag_dim", 0):
            if dataset.cluster_tag_dim != 2:
                raise ValueError(
                    f"Sampling expects 2D one-hot cluster (dim 2), got {dataset.cluster_tag_dim}"
                )
            p = float(p_cluster)
            raw_nc = np.tile(np.array([[p, 1.0 - p]], dtype=np.float32), (num_samples, 1))
            nc_np = normalize_data(raw_nc, dataset.stats["cluster"])
            nc = torch.from_numpy(nc_np).to(device=self.device, dtype=obs_cond.dtype)
            obs_cond = torch.cat([obs_cond, nc], dim=-1)

        action_dim = dataset.stats["action"]["min"].shape[0]
        sample = torch.randn(num_samples, pred_horizon, action_dim, device=self.device)

        for t in self.noise_scheduler.timesteps:
            t_b = torch.full((num_samples,), t, device=self.device, dtype=torch.long)
            noise_pred = self.noise_pred_net(sample, t_b, global_cond=obs_cond)
            sample = self.noise_scheduler.step(noise_pred, t, sample).prev_sample

        return sample.cpu().numpy()
        
    def sample_and_plot(
        self,
        dataset: PushTStateDataset,
        *,
        save_path: str,
        num_samples: int,
        num_inference_steps: int | None = None,
        p_cluster: float = 0.5,
        embedding: np.ndarray | None = None,
        embedding_gmm: Any = None,
        title: str = "DDPM samples (unnormalized actions)",
    ) -> np.ndarray:
        """
        Sample trajectories, unnormalize actions with ``dataset.stats``, plot to ``save_path``,
        and return unnormalized samples as ``numpy.ndarray``.
        """
        norm = self.sample_trajectories(
            dataset,
            num_samples=num_samples,
            num_inference_steps=num_inference_steps,
            p_cluster=p_cluster,
            embedding=embedding,
            embedding_gmm=embedding_gmm,
        )
        real_scale = unnormalize_data(norm, dataset.stats["action"])
        # Count number of trajectories in each cluster
        print("real_scale shape: ", real_scale.shape)
        cluster_counts = np.zeros(2)
        for i in range(num_samples):
            cluster = 0 if real_scale[i, 16, 0] < 0 else 1
            cluster_counts[cluster] += 1
        print(f"Cluster counts: {cluster_counts}")
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        plot_trajectory_batch(real_scale, save_path, title=title)
        print(f"Saved plot of {num_samples} sampled trajectories -> {save_path}")
        return real_scale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=str(_ROOT / "data" / "sine_neg_sine_100.zarr"), help="Zarr path from generate_sine_neg_sine_dataset.py")
    parser.add_argument("--episode-embeddings", type=str, default="", help="Path to embeddings.npy (n_episodes, E) from trajectory_embedding training; conditions diffusion instead of cluster tags.")
    parser.add_argument("--embedding-gmm", type=str, default="", help="Optional joblib path from Embeddings_GMM/fit_embedding_gmm.py; sampling uses GMM instead of random episode embeddings when set.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(_ROOT / "checkpoints" / "trajectory_diffusion"), help="Where to save weights and normalization stats.")
    parser.add_argument("--pred-horizon", type=int, default=32) # Normally 64
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=150) # Normally 150
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample-trajectories", default=True, help="Sample trajectories after training.")
    parser.add_argument("--load-checkpoint", type=str, default="", help="Path to checkpoint to load.")
    parser.add_argument("--plot-path", type=str, default="", help="PNG path for sampled trajectories (default: <checkpoint-dir>/sampled_trajectories.png).")
    parser.add_argument("--p-cluster", type=float,default=0.0, help="Soft cluster conditioning [p, 1-p] (raw) when sampling legacy cluster-conditioned checkpoints.")
    parser.add_argument("--cluster-bias", type=float,default=None, help="Deprecated alias for --p-cluster (if set, overrides --p-cluster).")
    args = parser.parse_args()
    p_cluster = float(args.cluster_bias) if args.cluster_bias is not None else float(args.p_cluster)

    device = torch.device(args.device)
    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}. Run generate_sine_neg_sine_dataset.py first.")

    emb_path = str(args.episode_embeddings).strip()
    dataset = PushTStateDataset(
        dataset_path=dataset_path,
        pred_horizon=args.pred_horizon,
        obs_horizon=args.obs_horizon,
        action_horizon=args.action_horizon,
        episode_embeddings=emb_path if emb_path else None,
    )

    td = TrajectoryDiffusion(device=device)
    if args.load_checkpoint:
        print(f"Loading checkpoint from {args.load_checkpoint}")
        td.load_checkpoint(args.load_checkpoint)
    else:
        print("No checkpoint loaded, training from scratch")
        td.train(
            dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            checkpoint_dir=args.checkpoint_dir
        )
    gmm_path = str(args.embedding_gmm).strip()
    if gmm_path:
        td.load_embedding_gmm(gmm_path)
        print(f"Loaded embedding GMM from {gmm_path}")

    default_plot = str(Path(args.checkpoint_dir) / "sampled_trajectories.png")
    plot_base = args.plot_path or default_plot
    stem, suf = os.path.splitext(plot_base)
    if not suf:
        stem, suf = plot_base, ".png"

    if args.sample_trajectories:
        print("Sampling and plotting trajectories")
        if getattr(dataset, "embedding_dim", 0) > 0:
            tag = "embed_gmm" if td._embedding_gmm is not None else "embed_random"
            td.sample_and_plot(
                dataset,
                save_path=f"{stem}_{tag}{suf}",
                num_samples=1000,
            )
            # Update the GMM with the same sample 50 times
            sampled_embedding = td._embedding_gmm.sample_behavior(1)
            for i in range(50):
                td._embedding_gmm.update_posterior(sampled_embedding)
            print("Updated GMM with sample 50 times")
            print(td._embedding_gmm.pi)
            print(td._embedding_gmm.mu)
            print(td._embedding_gmm.sigma)
            td.sample_and_plot(
                dataset,
                save_path=f"{stem}_updated_gmm_{tag}{suf}",
                num_samples=1000,
            )
        else:
            for p in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                td.sample_and_plot(
                    dataset,
                    save_path=f"{stem}_p_cluster_{p}{suf}",
                    num_samples=1000,
                    p_cluster=float(p),
                )


if __name__ == "__main__":
    main()
