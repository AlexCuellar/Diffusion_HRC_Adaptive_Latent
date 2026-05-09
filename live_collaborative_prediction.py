#!/usr/bin/env python3
"""
Collaborative fetch simulation: **human** trajectory diffusion (``TrajectoryDiffusion`` + GMM)
and **robot** diffusion policy (``RobotDiffusionPolicy``) run together. Each control step
re-plans on a fixed cadence; both models sample a batch of futures each time, and **all**
sampled rollouts are overlaid (human trajectories in blue tones, robot in orange).

If the robot checkpoint was trained with ``human_embedding`` in the zarr (collaborative teleop data),
the robot policy is conditioned on the raw latent vector from ``--human-episode-embeddings`` for the
replayed human episode index (same row order as the human zarr). Older checkpoints without
embedding conditioning still use the optional human-prediction rollout resampling path.

The episode runs until **all objects** are delivered (``FetchGame.is_task_done()``), then
frames are written to a video.

Example::

    python live_collaborative_prediction.py \
      --human-dataset data/fetch_human_data/human_03_aug.zarr \
      --human-episode-embeddings checkpoints/trajectory_vae_fetch/embeddings.npy \
      --human-checkpoint checkpoints/trajectory_diffusion_fetch \
      --human-embedding-gmm checkpoints/GMM/gmm_fetch.joblib \
      --robot-checkpoint checkpoints/robot_diffusion \
      --output results/videos/collab_pred.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import zarr

try:
    from skvideo.io import vwrite
except ImportError:
    vwrite = None  # type: ignore[misc, assignment]

# Headless pygame
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_human_prediction.dataset import PushTStateDataset, normalize_data
from diffusion_human_prediction.trajectory_diffusion import TrajectoryDiffusion
from diffusion_robot_policy.robot_diffusion import RobotDiffusionPolicy
from trajectory_embedding_vae.embedding_encoder import TrajectoryEmbeddingEncoder


from envs.fetch_env import HEIGHT, WIDTH, FetchGame

_HUMAN_TRAJ_COLOR = (52, 152, 219)
_ROBOT_TRAJ_COLOR = (230, 126, 34)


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
    gmm.learning_rate = 0.1
    for _ in range(int(num_gmm_updates)):
        gmm.update_posterior(emb)
    # PLOT UPDATED GMM
    # gmm.plot_embedding_space(emb.reshape(1, -1), _ROOT / "results" / "plots" / "GMM" / f"personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    # print(f"Wrote plot -> personalized_updated_gmm_for_live_{num_gmm_updates}_updates.png")
    return emb.astype(np.float32)

def _default_object_layout() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]

def _obs_window_from_history(history: deque[np.ndarray], obs_horizon: int, obs_dim: int) -> np.ndarray:
    rows = list(history)
    if len(rows) < obs_horizon:
        pad = [rows[0]] * (obs_horizon - len(rows)) + rows
        raw = np.stack(pad, axis=0)
    else:
        raw = np.stack(rows[-obs_horizon:], axis=0)
    if raw.shape != (obs_horizon, obs_dim):
        raise ValueError(f"bad window {raw.shape}, expected ({obs_horizon}, {obs_dim})")
    return raw

def _agent_obs_vector(env: FetchGame, agent: str, sim_t: float, obs_dim: int) -> np.ndarray:
    v = np.zeros((obs_dim,), dtype=np.float32)
    if agent == "human":
        v[0] = float(env.human_x)
        if obs_dim > 1:
            v[1] = float(env.human_y)
    else:
        v[0] = float(env.robot_x)
        if obs_dim > 1:
            v[1] = float(env.robot_y)
    if obs_dim > 2:
        v[2] = float(sim_t)
    return v

def _rollouts_to_trajs(rollouts: np.ndarray, max_traj: int) -> list[list[tuple[float, float]]]:
    b = min(int(rollouts.shape[0]), max(1, max_traj))
    out: list[list[tuple[float, float]]] = []
    for i in range(b):
        row = rollouts[i]
        out.append([(float(row[t, 0]), float(row[t, 1])) for t in range(row.shape[0])])
    return out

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

def _write_video_skvideo(path: Path, frames: list[np.ndarray], fps: float) -> None:
    if vwrite is None:
        raise RuntimeError("skvideo.io.vwrite is not available")
    vwrite(str(path), frames, inputdict={"-r": str(fps)})

def run_collaborative_video(
    *,
    human_dataset_path: str,
    human_episode_embeddings: str,
    human_checkpoint: str,
    human_embedding_gmm: str,
    human_pred_horizon: int,
    human_obs_horizon: int,
    human_action_horizon: int,
    robot_checkpoint: str,
    output_path: str,
    num_human_rollouts: int,
    num_robot_rollouts: int,
    human_num_inference_steps: int | None,
    robot_num_inference_steps: int | None,
    device: str,
    dt: float,
    human_dt: float,
    robot_dt: float,
    max_traj_draw: int,
    replan_every: int,
    max_steps: int,
    traj_line_width: int,
    personalize_iters: int,
    vae_checkpoint_dir: str,
) -> None:
    out_path = Path(os.path.expanduser(output_path)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    human_ds = PushTStateDataset(
        dataset_path=os.path.expanduser(human_dataset_path),
        pred_horizon=human_pred_horizon,
        obs_horizon=human_obs_horizon,
        action_horizon=human_action_horizon,
        episode_embeddings=os.path.expanduser(human_episode_embeddings),
    )
    human_obs_dim = int(human_ds.stats["obs"]["min"].shape[0])

    td = TrajectoryDiffusion(device=dev)
    td.load_checkpoint(os.path.expanduser(human_checkpoint))
    td.load_embedding_gmm(os.path.expanduser(human_embedding_gmm))

    robot_policy = RobotDiffusionPolicy(device=dev)
    robot_policy.load_policy(os.path.expanduser(robot_checkpoint))
    assert robot_policy.obs_horizon is not None
    assert robot_policy.obs_dim is not None
    robot_obs_h = int(robot_policy.obs_horizon)
    robot_obs_dim = int(robot_policy.obs_dim)
    
    root = zarr.open(human_dataset_path, mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    n_eps = len(ends)
    if n_eps == 0:
        raise ValueError(f"No episodes in {human_dataset_path}")
    rng = np.random.default_rng(0)
    ep_idx = 0 # int(rng.integers(0, n_eps))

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
        emb = personalize_gmm_from_episode_embedding(td, enc, state_ep, human_ds, num_gmm_updates=int(personalize_iters))
        print(f"Personalized GMM with VAE embedding (dim {emb.shape[0]}), {int(personalize_iters)} update(s).")

    emb_lookup = np.load(os.path.expanduser(human_episode_embeddings))
    emb_lookup = np.asarray(emb_lookup, dtype=np.float32)
    if emb_lookup.ndim != 2:
        raise ValueError(f"human episode embeddings must be (n_episodes, E), got {emb_lookup.shape}")
    if emb_lookup.shape[0] != n_eps:
        raise ValueError(
            f"embeddings rows ({emb_lookup.shape[0]}) must match human dataset episodes ({n_eps})"
        )
    robot_emb_row = np.asarray(emb_lookup[int(ep_idx)], dtype=np.float32).reshape(-1)
    if int(getattr(robot_policy, "embedding_dim", 0) or 0) > 0:
        if robot_emb_row.shape[0] != int(robot_policy.embedding_dim):
            raise ValueError(
                f"Robot policy expects embedding_dim={robot_policy.embedding_dim}, "
                f"got row length {robot_emb_row.shape[0]} from {human_episode_embeddings}"
            )

    pygame.init()
    env = FetchGame(_default_object_layout(), dt=dt)
    env.show_human_target_marker = False

    human_hist: deque[np.ndarray] = deque(maxlen=max(32, human_obs_horizon * 4))
    robot_hist: deque[np.ndarray] = deque(maxlen=max(32, robot_obs_h * 4))

    human_samples: np.ndarray | None = None
    robot_samples: np.ndarray | None = None
    frames: list[np.ndarray] = []
    sim_step = 0

    print(
        f"Collaborative rollout (replan every {replan_every}) -> {out_path} "
        f"(human rollouts {num_human_rollouts}, robot {num_robot_rollouts})"
    )

    while not env.is_task_done() and sim_step < int(max_steps):
        sim_t = float(sim_step) * float(dt)
        human_hist.append(_agent_obs_vector(env, "human", sim_t, human_obs_dim))
        robot_hist.append(_agent_obs_vector(env, "robot", sim_t, robot_obs_dim))

        if sim_step % max(1, int(replan_every)) == 0:
            h_win = _obs_window_from_history(human_hist, human_obs_horizon, human_obs_dim)
            h_n = normalize_data(h_win, human_ds.stats["obs"]).astype(np.float32)
            h_flat = torch.from_numpy(h_n.reshape(1, -1))
            human_samples = td.sample_unnormalized_actions(
                human_ds,
                num_samples=int(num_human_rollouts),
                num_inference_steps=human_num_inference_steps,
                obs_cond=h_flat,
            )

            r_win = _obs_window_from_history(robot_hist, robot_obs_h, robot_obs_dim)
            if getattr(robot_policy, "embedding_dim", 0) and int(robot_policy.embedding_dim) > 0:
                robot_samples = robot_policy.sample_trajectories(
                    r_win,
                    num_samples=int(num_robot_rollouts),
                    num_inference_steps=robot_num_inference_steps,
                    unnormalize=True,
                    human_embedding=robot_emb_row,
                )
            else:
                robot_samples = robot_policy.sample_trajectories(
                    r_win,
                    num_samples=int(num_robot_rollouts),
                    num_inference_steps=robot_num_inference_steps,
                    unnormalize=True,
                    human_pred=human_samples,
                    human_pred_dt=human_dt,
                )
        human_step = min(state_ep.shape[0] - 1, int(sim_step * dt / human_dt))
        robot_step = min(robot_samples.shape[1] - 1, int((sim_step % int(replan_every) + robot_obs_h) * dt / robot_dt))

        hx, hy = float(state_ep[human_step, 0]), float(state_ep[human_step, 1])
        rx, ry = float(robot_samples[0, robot_step, 0]), float(robot_samples[0, robot_step, 1])

        human_trajs = _rollouts_to_trajs(human_samples, max_traj_draw)
        robot_trajs = _rollouts_to_trajs(robot_samples, max_traj_draw)
        all_trajs = human_trajs + robot_trajs
        traj_colors = [_HUMAN_TRAJ_COLOR] * len(human_trajs) + [_ROBOT_TRAJ_COLOR] * len(robot_trajs)

        rgb = env.render(
            mode="human",
            update_window=False,
            trajs=all_trajs,
            traj_line_width=int(traj_line_width),
            traj_point_radius=0,
            traj_time_gradient=False,
            traj_colors=traj_colors,
        )
        print(f"hx: {hx}, hy: {hy}, rx: {rx}, ry: {ry}")
        env.step({"human": (hx, hy),"robot": (rx, ry)},move_absolute=True)
        frames.append(rgb)
        sim_step += 1

    if sim_step >= int(max_steps):
        print(f"Stopped at max_steps={max_steps} (task done: {env.is_task_done()})")
    else:
        print(f"Task finished after {sim_step} steps ({len(frames)} frames).")

    fps = 1.0 / max(float(dt), 1e-9)
    try:
        _write_video_cv2(out_path, frames, fps)
    except Exception:
        try:
            _write_video_skvideo(out_path, frames, fps)
        except Exception as exc_io:
            pygame.quit()
            raise RuntimeError(
                "Could not write video (try opencv-python-headless or scikit-video)."
            ) from exc_io

    pygame.quit()
    print(f"Wrote {len(frames)} frames at {fps:.2f} fps -> {out_path}")

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human-dataset", type=str, default=str(_ROOT / "data" / "fetch_human_data" / "h_cyclic_aug.zarr"))
    p.add_argument("--human-episode-embeddings", type=str, default=str(_ROOT / "checkpoints" / "human_vae_fetch_cyclic" / "embeddings.npy"))
    p.add_argument("--human-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "human_diffusion_fetch_cyclic"))
    p.add_argument("--human-embedding-gmm", type=str, default=str(_ROOT / "checkpoints" / "GMM" / "gmm_fetch_cyclic.joblib"))
    p.add_argument("--human-pred-horizon", type=int, default=32)
    p.add_argument("--human-obs-horizon", type=int, default=2)
    p.add_argument("--human-action-horizon", type=int, default=1)
    p.add_argument("--robot-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "robot_diffusion_cyclic"))
    p.add_argument("--output", "-o", type=str, default=str(_ROOT / "results" / "videos" / "collaborative_pred_cyclic.mp4"))
    p.add_argument("--num-human-rollouts", type=int, default=12)
    p.add_argument("--num-robot-rollouts", type=int, default=8)
    p.add_argument("--human-num-inference-steps", type=int, default=0)
    p.add_argument("--robot-num-inference-steps", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--human-dt", type=float, default=0.1)
    p.add_argument("--robot-dt", type=float, default=0.05)
    p.add_argument("--max-traj-draw", type=int, default=8)
    p.add_argument("--replan-every", type=int, default=1, help="Re-sample both policies every N simulation steps; within a block, follow rollout index 0.")
    p.add_argument("--max-steps", type=int, default=150, help="Safety cap if the task never completes.")
    p.add_argument("--traj-line-width", type=int, default=2)
    p.add_argument("--personalize-iters", type=int, default=0, help="If >0, encode the replayed episode with the VAE and run that many GMM update_posterior steps.")
    p.add_argument("--vae-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "human_vae_fetch_cyclic"), help="Directory with encoder.pt + train_meta.json (trajectory VAE). Used with --personalize-iters.",)
    args = p.parse_args()

    run_collaborative_video(
        human_dataset_path=args.human_dataset,
        human_episode_embeddings=args.human_episode_embeddings,
        human_checkpoint=args.human_checkpoint,
        human_embedding_gmm=args.human_embedding_gmm,
        human_pred_horizon=int(args.human_pred_horizon),
        human_obs_horizon=int(args.human_obs_horizon),
        human_action_horizon=int(args.human_action_horizon),
        robot_checkpoint=args.robot_checkpoint,
        output_path=args.output,
        num_human_rollouts=int(args.num_human_rollouts),
        num_robot_rollouts=int(args.num_robot_rollouts),
        human_num_inference_steps=args.human_num_inference_steps
        if int(args.human_num_inference_steps) > 0
        else None,
        robot_num_inference_steps=args.robot_num_inference_steps
        if int(args.robot_num_inference_steps) > 0
        else None,
        device=str(args.device),
        dt=float(args.dt),
        human_dt=float(args.human_dt),
        robot_dt=float(args.robot_dt),
        max_traj_draw=int(args.max_traj_draw),
        replan_every=int(args.replan_every),
        max_steps=int(args.max_steps),
        traj_line_width=int(args.traj_line_width),
        personalize_iters=int(args.personalize_iters),
        vae_checkpoint_dir=args.vae_checkpoint,
    )


if __name__ == "__main__":
    main()
