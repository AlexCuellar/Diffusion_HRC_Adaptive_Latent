#!/usr/bin/env python3
"""
Replay a **random episode** from a fetch zarr (``state`` / ``action`` layout as in training),
step the pygame environment along the recorded human path, overlay human trajectory predictions
from ``TrajectoryDiffusion`` + embedding GMM, and write **all frames to a video file**.

Optionally **encode that episode** with a trajectory VAE (``encoder.pt`` + ``train_meta.json``)
and run **N** ``AdaptiveBehaviorGMM.update_posterior`` steps on the loaded GMM before sampling.

No interactive window: use SDL dummy video so rendering works without a display when needed.

Example::

    python live_human_prediction.py \\
      --dataset data/fetch_human_data/human_02_aug.zarr \\
      --episode-embeddings checkpoints/trajectory_vae_fetch/embeddings.npy \\
      --checkpoint checkpoints/trajectory_diffusion_fetch \\
      --embedding-gmm checkpoints/GMM/gmm_fetch.joblib \\
      --vae-checkpoint checkpoints/trajectory_vae_fetch \\
      --personalize-iters 50 \\
      --output out/human_pred_replay.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from skvideo.io import vwrite

# Headless pygame (must be set before pygame.display / FetchGame first render)
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_human_prediction.dataset import PushTStateDataset, normalize_data
from diffusion_human_prediction.trajectory_diffusion import TrajectoryDiffusion
from trajectory_embedding_vae.embedding_encoder import TrajectoryEmbeddingEncoder

from envs.fetch_env import HEIGHT, WIDTH, FetchGame


def _default_object_layout() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]


def _obs_window_from_history(
    history: deque[np.ndarray], obs_horizon: int, obs_dim: int
) -> np.ndarray:
    rows = list(history)
    if len(rows) < obs_horizon:
        pad = [rows[0]] * (obs_horizon - len(rows)) + rows
        raw = np.stack(pad, axis=0)
    else:
        raw = np.stack(rows[-obs_horizon:], axis=0)
    if raw.shape != (obs_horizon, obs_dim):
        raise ValueError(f"bad window {raw.shape}, expected ({obs_horizon}, {obs_dim})")
    return raw


def _rollouts_to_trajs(rollouts: np.ndarray, max_traj: int) -> list[list[tuple[float, float]]]:
    b = min(int(rollouts.shape[0]), max(1, max_traj))
    out: list[list[tuple[float, float]]] = []
    for i in range(b):
        row = rollouts[i]
        out.append([(float(row[t, 0]), float(row[t, 1])) for t in range(row.shape[0])])
    return out


def personalize_gmm_from_episode_embedding(
    trajectory_diffusion: TrajectoryDiffusion,
    encoder: TrajectoryEmbeddingEncoder,
    state_episode: np.ndarray,
    dataset: PushTStateDataset,
    *,
    num_gmm_updates: int,
) -> np.ndarray:
    """
    Encode a recorded ``state`` trajectory with the trained trajectory VAE, then apply
    ``num_gmm_updates`` online posterior steps on the diffusion model's loaded embedding GMM
    (:meth:`embeddings_gmm.GMM.AdaptiveBehaviorGMM.update_posterior`).

    The GMM is updated **in place** on ``trajectory_diffusion`` (same object used for sampling).

    Returns the **raw** VAE latent mean ``(E,)`` (same space as ``embeddings.npy`` rows).
    """
    if num_gmm_updates <= 0:
        raise ValueError("num_gmm_updates must be positive when calling this function.")
    gmm = trajectory_diffusion._embedding_gmm
    if gmm is None:
        raise RuntimeError("Call TrajectoryDiffusion.load_embedding_gmm before personalization.")
    emb = encoder.encode_trajectory(state_episode).astype(np.float64)
    gmm.plot_embedding_space(emb.reshape(1, -1), _ROOT / "results" / "plots" / "GMM" / f"personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    print(f"Wrote plot -> personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    # trajectory_diffusion._embedding_gmm.random_state = 3
    # emb = trajectory_diffusion._embedding_gmm.sample_behavior(1)
    emb = normalize_data(emb, dataset.stats["embedding"])
    gmm.learning_rate = 0.3
    for _ in range(int(num_gmm_updates)):
        gmm.update_posterior(emb)
    # PLOT UPDATED GMM
    # gmm.plot_embedding_space(emb.reshape(1, -1), _ROOT / "results" / "plots" / "GMM" / f"personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    # print(f"Wrote plot -> personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    return emb.astype(np.float32)


def _write_video_cv2(path: Path, frames: list[np.ndarray], fps: float) -> None:
    import cv2

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    if not out.isOpened():
        raise RuntimeError(f"cv2.VideoWriter could not open {path}")
    for fr in frames:
        out.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    out.release()


def _write_video_imageio(path: Path, frames: list[np.ndarray], fps: float) -> None:
    vwrite(str(path), frames, inputdict={"-r": str(fps)})


def run_episode_video(
    *,
    dataset_path: str,
    episode_embeddings: str,
    checkpoint_dir: str,
    embedding_gmm: str,
    output_path: str,
    pred_horizon: int,
    obs_horizon: int,
    action_horizon: int,
    num_rollouts: int,
    pred_every: int,
    num_inference_steps: int | None,
    device: str,
    dt: float,
    max_traj_draw: int,
    traj_point_radius: int,
    seed: int | None,
    episode_index: int | None,
    vae_checkpoint_dir: str | None,
    personalize_iters: int,
) -> None:
    ds_path = os.path.expanduser(dataset_path)
    emb_path = os.path.expanduser(episode_embeddings)
    ckpt = os.path.expanduser(checkpoint_dir)
    gmm_path = os.path.expanduser(embedding_gmm)
    out_path = Path(os.path.expanduser(output_path)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    dataset = PushTStateDataset(
        dataset_path=ds_path,
        pred_horizon=pred_horizon,
        obs_horizon=obs_horizon,
        action_horizon=action_horizon,
        episode_embeddings=emb_path,
    )
    obs_dim = int(dataset.stats["obs"]["min"].shape[0])

    td = TrajectoryDiffusion(device=torch.device(device))
    td.load_checkpoint(ckpt)
    td.load_embedding_gmm(gmm_path)

    import zarr

    root = zarr.open(ds_path, mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    n_eps = len(ends)
    if n_eps == 0:
        raise ValueError(f"No episodes in {ds_path}")

    if episode_index is not None:
        ep_idx = int(episode_index)
        if not (0 <= ep_idx < n_eps):
            raise ValueError(f"--episode-index {ep_idx} out of range [0, {n_eps})")
    else:
        ep_idx = int(rng.integers(0, n_eps))

    start = int(ends[ep_idx - 1]) if ep_idx > 0 else 0
    end = int(ends[ep_idx])
    state_full = np.asarray(root["data"]["state"][:], dtype=np.float32)
    state_ep = state_full[start:end].copy()
    if state_ep.shape[0] == 0:
        raise ValueError(f"Episode {ep_idx} is empty.")
    if personalize_iters > 0:
        if not vae_checkpoint_dir or not str(vae_checkpoint_dir).strip():
            raise ValueError("--vae-checkpoint is required when --personalize-iters > 0")
        enc = TrajectoryEmbeddingEncoder(str(vae_checkpoint_dir).strip(), device=torch.device(device))
        emb = personalize_gmm_from_episode_embedding(td, enc, state_ep, dataset, num_gmm_updates=int(personalize_iters))
        print(f"Personalized GMM with VAE embedding (dim {emb.shape[0]}), {int(personalize_iters)} update(s).")

    pygame.init()
    env = FetchGame(_default_object_layout(), dt=dt)
    env.show_human_target_marker = True

    obs_history: deque[np.ndarray] = deque(maxlen=max(16, obs_horizon * 2))
    pred_polylines: list[list[tuple[float, float]]] | None = None
    frames: list[np.ndarray] = []
    frame_counter = 0
    rx, ry = float(env.robot_x), float(env.robot_y)

    print(f"Replaying episode {ep_idx} ({state_ep.shape[0]} steps) -> {out_path}")

    for t in range(state_ep.shape[0]):
        hx, hy = float(state_ep[t, 0]), float(state_ep[t, 1])
        env.step({"human": (hx, hy), "robot": (rx, ry)}, move_absolute=True)

        row = state_ep[t].astype(np.float32, copy=False)
        obs_history.append(row)

        frame_counter += 1
        if frame_counter % max(1, pred_every) == 0:
            win = _obs_window_from_history(obs_history, obs_horizon, obs_dim)
            win_n = normalize_data(win, dataset.stats["obs"]).astype(np.float32)
            flat = torch.from_numpy(win_n.reshape(1, -1))
            roll = td.sample_unnormalized_actions(
                dataset,
                num_samples=int(num_rollouts),
                num_inference_steps=num_inference_steps,
                obs_cond=flat,
            )
            pred_polylines = _rollouts_to_trajs(roll, max_traj_draw)

        rgb = env.render(
            mode="human",
            update_window=False,
            trajs=pred_polylines,
            traj_line_width=0,
            traj_point_radius=int(traj_point_radius),
            traj_time_gradient=True,
        )
        frames.append(rgb)

    fps = 1.0 / max(float(dt), 1e-9)
    try:
        _write_video_cv2(out_path, frames, fps)
    except Exception:
        try:
            _write_video_imageio(out_path, frames, fps)
        except Exception as exc_io:
            pygame.quit()
            raise RuntimeError(
                "Could not write video with OpenCV or imageio. "
                "Install opencv-python-headless and/or imageio + imageio-ffmpeg."
            ) from exc_io

    pygame.quit()
    print(f"Wrote {len(frames)} frames at {fps:.2f} fps.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=str, default=str(_ROOT / "data" / "fetch_human_data" / "human_03_aug.zarr"), help="Zarr with data/state (T,3) and meta/episode_ends.")
    p.add_argument("--episode-embeddings", type=str, default=str(_ROOT / "checkpoints" / "trajectory_vae_fetch" / "embeddings.npy"), help="embeddings.npy used when training the diffusion model.",)
    p.add_argument("--checkpoint", type=str, default=str(_ROOT / "checkpoints" / "trajectory_diffusion_fetch"), help="Trajectory diffusion checkpoint directory.",)
    p.add_argument("--embedding-gmm", type=str, default=str(_ROOT / "checkpoints" / "GMM" / "gmm_fetch.joblib"), help="AdaptiveBehaviorGMM joblib path.",)
    p.add_argument("--output", "-o", type=str, default=str(_ROOT / "results" / "videos" / "human_pred_replay.mp4"), help="Output video path (e.g. out/replay.mp4).",)
    p.add_argument("--pred-horizon", type=int, default=32)
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--action-horizon", type=int, default=1)
    p.add_argument("--num-rollouts", type=int, default=12)
    p.add_argument("--pred-every", type=int, default=1)
    p.add_argument("--num-inference-steps", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--max-traj-draw", type=int, default=12)
    p.add_argument("--traj-point-radius", type=int, default=4, help="Pixel radius for each predicted trajectory point (gradient blue→red along horizon).",)
    p.add_argument("--seed", type=int, default=None, help="RNG seed for episode choice.")
    p.add_argument("--episode-index", type=int, default=None, help="Fixed episode index (overrides random choice).")
    p.add_argument("--vae-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "trajectory_vae_fetch"), help="Directory with encoder.pt + train_meta.json (trajectory VAE). Used with --personalize-iters.",)
    p.add_argument("--personalize-iters", type=int, default=0, help="If >0, encode the replayed episode with the VAE and run that many GMM update_posterior steps.")
    args = p.parse_args()

    run_episode_video(
        dataset_path=args.dataset,
        episode_embeddings=args.episode_embeddings,
        checkpoint_dir=args.checkpoint,
        embedding_gmm=args.embedding_gmm,
        output_path=args.output,
        pred_horizon=int(args.pred_horizon),
        obs_horizon=int(args.obs_horizon),
        action_horizon=int(args.action_horizon),
        num_rollouts=int(args.num_rollouts),
        pred_every=int(args.pred_every),
        num_inference_steps=args.num_inference_steps if args.num_inference_steps > 0 else None,
        device=str(args.device),
        dt=float(args.dt),
        max_traj_draw=int(args.max_traj_draw),
        traj_point_radius=int(args.traj_point_radius),
        seed=args.seed,
        episode_index=args.episode_index,
        vae_checkpoint_dir=args.vae_checkpoint,
        personalize_iters=int(args.personalize_iters),
    )


if __name__ == "__main__":
    main()
