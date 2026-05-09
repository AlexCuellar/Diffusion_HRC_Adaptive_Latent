#!/usr/bin/env python3
"""CLI for training/sampling/rollout with `diffusion_robot_policy.robot_diffusion`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib
from skvideo.io import vwrite

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_robot_policy.robot_diffusion import RobotDiffusionPolicy
from embeddings_gmm.GMM import AdaptiveBehaviorGMM
from diffusion_robot_policy.dataset import unnormalize_data
try:
    from envs.fetch_env import HEIGHT, WIDTH, FetchGame
except ImportError:
    from fetch_env import HEIGHT, WIDTH, FetchGame  # type: ignore


def _default_object_centers() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]

def _obs_from_env(env: FetchGame, obs_dim: int, sim_t: float) -> np.ndarray:
    vec = np.zeros((obs_dim,), dtype=np.float32)
    vec[0] = float(env.robot_x)
    if obs_dim > 1:
        vec[1] = float(env.robot_y)
    if obs_dim > 2:
        vec[2] = float(sim_t)
    return vec

def _plot_sampled_trajectories(
    trajectories: np.ndarray,
    out_path: str,
    *,
    object_locations: list[tuple[float, float]],
    traj_line_width: int,
    max_trajectories: int,
) -> None:
    if trajectories.ndim != 3 or trajectories.shape[-1] != 2:
        raise ValueError(f"Expected sampled trajectories (B,T,2), got {trajectories.shape}")
    import pygame

    env = FetchGame(object_locations, dt=0.1)
    n = min(int(trajectories.shape[0]), max(1, int(max_trajectories)))
    trajs = []
    for i in range(n):
        row = trajectories[i]
        trajs.append([(float(row[t, 0]), float(row[t, 1])) for t in range(row.shape[0])])
    img = env.render(
        mode="rgb_array",
        trajs=trajs,
        update_window=False,
        traj_line_width=int(traj_line_width),
        traj_point_radius=0,
    )
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    plt.imsave(out_path, img)
    pygame.quit()
    print(f"Wrote sampled trajectory plot -> {out_path}")

def _rollout_and_save_video(
    policy: RobotDiffusionPolicy,
    *,
    object_locations: list[tuple[float, float]],
    output_mp4: str,
    human_embedding: np.ndarray,
    dt: float,
    max_steps: int,
    action_horizon: int,
    replan_every: int,
    fps: int,
) -> None:
    env = FetchGame(object_locations, dt=dt)
    frames: list[np.ndarray] = []
    obs_hist: list[np.ndarray] = []
    current_plan: np.ndarray | None = None
    plan_idx = 0
    obs_dim = int(policy.obs_dim or 2)
    obs_h = int(policy.obs_horizon or 1)

    for step in range(int(max_steps)):
        sim_t = float(step) * float(dt)
        obs_t = _obs_from_env(env, obs_dim, sim_t)
        # print(f"obs_t: {obs_t}")
        obs_hist.append(obs_t)
        if len(obs_hist) > obs_h:
            obs_hist = obs_hist[-obs_h:]

        if current_plan is None or plan_idx >= len(current_plan) or step % max(1, int(replan_every)) == 0:
            obs_seq = np.stack(obs_hist, axis=0)
            print(f"obs_seq: {obs_seq[-1]}")
            emb_kw = {"human_embedding": human_embedding}
            sampled = policy.sample_trajectories(obs_seq, num_samples=10, unnormalize=True, **emb_kw)
            current_plan = sampled[0][obs_h-1:, :]
            plan_idx = 0

        act = current_plan[min(plan_idx, len(current_plan) - 1)]
        controls = {
            "robot": (float(act[0]), float(act[1])),
            "human": (float(env.human_x), float(env.human_y)),
        }
        env.step(controls, move_absolute = True)
        plan_idx += 1
        if plan_idx >= int(action_horizon):
            current_plan = None
        frame = env.render(mode="rgb_array", trajs=sampled, update_window=False)
        frames.append(frame)
        if env.is_task_done():
            break

    parent = os.path.dirname(output_mp4)
    if parent:
        os.makedirs(parent, exist_ok=True)
    vwrite(output_mp4, frames, inputdict={"-r": "10"})
    print(f"Wrote rollout video ({len(frames)} frames) -> {output_mp4}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=str, default=str(_ROOT / "data" / "fetch_robot_data" / "fetch_r_collaborative.zarr"))
    parser.add_argument("--checkpoint-dir", type=str, default=str(_ROOT / "checkpoints" / "robot_diffusion_embed"))
    parser.add_argument("--load-checkpoint", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--obs-horizon", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--mode", type=str, choices=("sample", "rollout"), default="sample")
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--num-inference-steps", type=int, default=100)
    parser.add_argument("--plot-path", type=str, default=str(_ROOT / "results" / "plots" / "robot_diffusion" / "sampled_trajectories_embed.png"))
    parser.add_argument("--video-path", type=str, default=str(_ROOT / "results" / "videos" / "robot_diffusion_rollout_embed.mp4"))
    parser.add_argument("--human-embedding-gmm", type=str, default=str(_ROOT / "checkpoints" / "GMM" / "gmm_fetch.joblib"))
    parser.add_argument("--max-trajectories-on-plot", type=int, default=80)
    parser.add_argument("--traj-line-width", type=int, default=2)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--replan-every", type=int, default=16)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--human-embedding", action="store_true", help="When sampling/rollout with an embedding-conditioned policy, use a neutral raw embedding vector (zeros). " "Otherwise you must extend this CLI with a real collaborator embedding.")
    args = parser.parse_args()

    policy = RobotDiffusionPolicy(device=args.device)
    dataset_path = os.path.expanduser(args.dataset)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if args.load_checkpoint:
        policy.load_policy(args.load_checkpoint)
        print(f"Loaded policy from {args.load_checkpoint}")
    else:
        dataset = policy.build_dataset(
            dataset_path=dataset_path,
            obs_horizon=int(args.obs_horizon),
            action_horizon=int(args.action_horizon),
        )
        info = policy.train_policy(
            dataset,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
        )
        policy.save_policy(args.checkpoint_dir)
        print(f"Trained policy on {info['num_samples']} windows; saved to {args.checkpoint_dir}")

    object_locations = _default_object_centers()
    emb_kw = {}
    gmm = AdaptiveBehaviorGMM.load(args.human_embedding_gmm)
    # SAMPLE NUM_SAMPLES EMBEDDINGS FROM THE GMM
    human_embedding = np.asarray(gmm.sample_behavior(int(args.num_samples)), dtype=np.float32)
    # NORMALIZE THE EMBEDDINGS
    human_embedding = unnormalize_data(human_embedding, policy.stats["embedding"])
    emb_kw["human_embedding"] = human_embedding
    if args.mode == "sample":
        obs_dim = int(policy.obs_dim or 2)
        obs_h = int(policy.obs_horizon or args.obs_horizon)
        obs = np.zeros((obs_h, obs_dim), dtype=np.float32)
        obs[:, 0] = WIDTH / 2.0
        if obs_dim > 1:
            obs[:, 1] = 120
        trajectories = policy.sample_trajectories(
            obs,
            num_samples=int(args.num_samples),
            num_inference_steps=int(args.num_inference_steps),
            unnormalize=True,
            **emb_kw,
        )
        _plot_sampled_trajectories(
            trajectories,
            os.path.expanduser(args.plot_path),
            object_locations=object_locations,
            traj_line_width=int(args.traj_line_width),
            max_trajectories=int(args.max_trajectories_on_plot),
        )
        return

    _rollout_and_save_video(
        policy,
        object_locations=object_locations,
        output_mp4=os.path.expanduser(args.video_path),
        human_embedding=human_embedding,
        dt=float(args.dt),
        max_steps=int(args.max_steps),
        action_horizon=int(args.action_horizon),
        replan_every=int(args.replan_every),
        fps=int(args.fps),
    )


if __name__ == "__main__":
    main()
