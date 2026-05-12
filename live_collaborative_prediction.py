#!/usr/bin/env python3
"""
Collaborative fetch simulation: the **human** follows a **fixed episode** from a zarr dataset
(open-loop replay), while a **latent-conditioned robot diffusion policy** replans on a cadence.

There is **no** human trajectory prediction. The robot policy loads an **embedding GMM**
(``RobotDiffusionPolicy.load_embedding_gmm``) and, at each replan, draws one latent per rollout
from that GMM inside ``sample_trajectories`` (no explicit ``human_embedding`` passed).

Optional ``--personalization-iters N`` (``N > 0``): personalize the loaded GMM with
``update_posterior`` ``N`` times using a **raw** latent observation — the dataset embedding row
for the replayed episode, or (with ``--personalize-encoder``) the trajectory VAE encoding of
``state`` (see ``RobotDiffusionPolicy.personalize_embedding_gmm``).

The episode runs until **all objects** are delivered (``FetchGame.is_task_done()``), then frames
are written to a video. Overlays: replayed human path (blue), robot diffusion rollouts (orange).

Example::

    python live_collaborative_prediction.py \\
      --human-dataset data/fetch_human_data/human_03_aug.zarr \\
      --human-episode-embeddings checkpoints/human_vae_fetch_cyclic/embeddings.npy \\
      --human-episode-index 0 \\
      --embedding-gmm checkpoints/GMM/gmm_fetch_cyclic.joblib \\
      --personalization-iters 50 \\
      --personalize-encoder \\
      --vae-checkpoint checkpoints/human_vae_fetch_cyclic \\
      --robot-checkpoint checkpoints/robot_diffusion_collab \\
      --output results/videos/collab_replay.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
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

from diffusion_robot_policy.robot_diffusion import RobotDiffusionPolicy, normalize_data
from trajectory_embedding_vae.embedding_encoder import TrajectoryEmbeddingEncoder

from envs.fetch_env import HEIGHT, WIDTH, FetchGame

_HUMAN_REPLAY_COLOR = (52, 152, 219)
_ROBOT_TRAJ_COLOR = (230, 126, 34)


def _default_object_layout() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]


def _obs_window_from_history(history: list[np.ndarray], obs_horizon: int, obs_dim: int) -> np.ndarray:
    if len(history) < obs_horizon:
        pad = [history[0]] * (obs_horizon - len(history)) + history
        raw = np.stack(pad, axis=0)
    else:
        raw = np.stack(history[-obs_horizon:], axis=0)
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


def _xy_path_from_state(state_xy: np.ndarray) -> list[tuple[float, float]]:
    return [(float(state_xy[t, 0]), float(state_xy[t, 1])) for t in range(state_xy.shape[0])]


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
    human_episode_index: int,
    robot_checkpoint: str,
    output_path: str,
    num_robot_rollouts: int,
    robot_num_inference_steps: int | None,
    device: str,
    dt: float,
    human_dt: float,
    robot_dt: float,
    max_traj_draw: int,
    replan_every: int,
    max_steps: int,
    traj_line_width: int,
    vae_checkpoint_dir: str,
    personalization_iters: int,
    embedding_gmm_path: str,
    gmm_learning_rate: float,
) -> None:
    out_path = Path(os.path.expanduser(output_path)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)

    robot_policy = RobotDiffusionPolicy(device=dev)
    robot_policy.load_policy(os.path.expanduser(robot_checkpoint))
    assert robot_policy.obs_horizon is not None
    assert robot_policy.obs_dim is not None
    robot_obs_h = int(robot_policy.obs_horizon)
    robot_obs_dim = int(robot_policy.obs_dim)

    edim = int(getattr(robot_policy, "embedding_dim", 0) or 0)
    if edim <= 0:
        raise ValueError(
            "Robot checkpoint must be trained with human_embedding conditioning "
            "(embedding_dim > 0). Train on collaborative zarr from fetch_teleop_collaborative."
        )

    if "embedding" not in (robot_policy.stats or {}):
        raise RuntimeError("Robot norm_stats.json must include 'embedding' for latent conditioning.")

    root = zarr.open(os.path.expanduser(human_dataset_path), mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    n_eps = len(ends)
    if n_eps == 0:
        raise ValueError(f"No episodes in {human_dataset_path}")
    ep_idx = int(human_episode_index) % n_eps

    start = int(ends[ep_idx - 1]) if ep_idx > 0 else 0
    end = int(ends[ep_idx])
    state_full = np.asarray(root["data"]["state"][:], dtype=np.float32)
    state_ep = state_full[start:end].copy()
    if state_ep.shape[0] == 0:
        raise ValueError(f"Episode {ep_idx} is empty.")

    emb_lookup = np.load(os.path.expanduser(human_episode_embeddings))
    emb_lookup = np.asarray(emb_lookup, dtype=np.float32)
    if emb_lookup.ndim != 2:
        raise ValueError(f"human episode embeddings must be (n_episodes, E), got {emb_lookup.shape}")
    if emb_lookup.shape[0] != n_eps:
        raise ValueError(
            f"embeddings rows ({emb_lookup.shape[0]}) must match human dataset episodes ({n_eps})"
        )
    robot_emb_row = np.asarray(emb_lookup[int(ep_idx)], dtype=np.float32).reshape(-1)
    if robot_emb_row.shape[0] != edim:
        raise ValueError(
            f"Robot policy embedding_dim={edim} but embedding row has length {robot_emb_row.shape[0]}"
        )

    gmm_p = os.path.expanduser(str(embedding_gmm_path).strip())
    if not gmm_p:
        raise ValueError("--embedding-gmm is required.")
    robot_policy.load_embedding_gmm(gmm_p)
    emb_raw_obs = np.asarray(robot_emb_row, dtype=np.float32).reshape(-1)
    emb_norm = normalize_data(emb_raw_obs, robot_policy.stats["embedding"])
    for _ in range(int(personalization_iters)):
        robot_policy._embedding_gmm.update_posterior(emb_norm)
    print(f"GMM personalized with {int(personalization_iters)} update_posterior step(s)")

    pygame.init()
    env = FetchGame(_default_object_layout(), dt=dt)
    env.show_human_target_marker = False

    robot_hist: list[np.ndarray] = []
    robot_samples: np.ndarray | None = None
    frames: list[np.ndarray] = []
    sim_step = 0
    plan_age = 0

    human_xy = state_ep[:, :2].copy()
    human_replay_traj = [_xy_path_from_state(human_xy)]

    print(
        f"Collaborative replay + robot diffusion (replan every {replan_every}) -> {out_path} "
        f"(robot rollouts {num_robot_rollouts}, episode {ep_idx})"
    )

    while not env.is_task_done() and sim_step < int(max_steps):
        sim_t = float(sim_step) * float(dt)
        robot_hist.append(_agent_obs_vector(env, "robot", sim_t, robot_obs_dim))

        if sim_step % max(1, int(replan_every)) == 0:
            r_win = _obs_window_from_history(robot_hist, robot_obs_h, robot_obs_dim)
            robot_samples = robot_policy.sample_trajectories(
                r_win,
                num_samples=int(num_robot_rollouts),
                num_inference_steps=robot_num_inference_steps,
                unnormalize=True,
            )
            plan_age = 0

        assert robot_samples is not None
        robot_step = min(int(robot_samples.shape[1]) - 1, int((plan_age + robot_obs_h) * dt / robot_dt))
        plan_age += 1

        human_step = min(state_ep.shape[0] - 1, int(sim_step * float(dt) / max(float(human_dt), 1e-9)))
        hx, hy = float(state_ep[human_step, 0]), float(state_ep[human_step, 1])
        rx, ry = float(robot_samples[0, robot_step, 0]), float(robot_samples[0, robot_step, 1])

        robot_trajs = _rollouts_to_trajs(robot_samples, max_traj_draw)
        rgb = env.render(
            mode="human",
            update_window=False,
            trajs=human_replay_traj + robot_trajs,
            traj_line_width=int(traj_line_width),
            traj_point_radius=0,
            traj_time_gradient=False,
            traj_colors=[_HUMAN_REPLAY_COLOR] + [_ROBOT_TRAJ_COLOR] * len(robot_trajs),
        )
        print(f"hx: {hx}, hy: {hy}, rx: {rx}, ry: {ry}")
        env.step({"human": (hx, hy), "robot": (rx, ry)}, move_absolute=True)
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
    p.add_argument("--human-dataset", type=str, default=str(_ROOT / "data" / "fetch_human_data" / "human_03_aug.zarr"))
    p.add_argument("--human-episode-embeddings", type=str, default=str(_ROOT / "checkpoints" / "human_vae_fetch" / "embeddings.npy"))
    p.add_argument("--human-episode-index", type=int, default=0, help="Which human zarr episode to replay (open-loop).")
    p.add_argument("--robot-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "robot_diffusion_embed"))
    p.add_argument("--output", "-o", type=str, default=str(_ROOT / "results" / "videos" / "collaborative_replay_latent.mp4"))
    p.add_argument("--num-robot-rollouts", type=int, default=8)
    p.add_argument("--robot-num-inference-steps", type=int, default=0, help="0 = use scheduler default (full train steps).")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dt", type=float, default=0.1)
    p.add_argument("--human-dt", type=float, default=0.1)
    p.add_argument("--robot-dt", type=float, default=0.05, help="Reserved for time-alignment notes.")
    p.add_argument("--max-traj-draw", type=int, default=8)
    p.add_argument("--replan-every", type=int, default=1, help="Re-sample the robot policy every N simulation steps.")
    p.add_argument("--max-steps", type=int, default=150, help="Safety cap if the task never completes.")
    p.add_argument("--traj-line-width", type=int, default=2)
    p.add_argument("--vae-checkpoint", type=str, default=str(_ROOT / "checkpoints" / "human_vae_fetch_cyclic"))
    p.add_argument("--personalization-iters", type=int, default=50, help="If >0, run this many GMM update_posterior steps on the policy's loaded GMM before rollout.")
    p.add_argument("--embedding-gmm",type=str,default=str(_ROOT / "checkpoints" / "GMM" / "gmm_fetch.joblib"),help="AdaptiveBehaviorGMM joblib; loaded on RobotDiffusionPolicy for latent sampling.")
    p.add_argument("--gmm-learning-rate", type=float, default=0.1, help="learning_rate on the loaded GMM before update_posterior (online update step size).")
    args = p.parse_args()

    run_collaborative_video(
        human_dataset_path=args.human_dataset,
        human_episode_embeddings=args.human_episode_embeddings,
        human_episode_index=int(args.human_episode_index),
        robot_checkpoint=args.robot_checkpoint,
        output_path=args.output,
        num_robot_rollouts=int(args.num_robot_rollouts),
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
        vae_checkpoint_dir=str(args.vae_checkpoint),
        personalization_iters=int(args.personalization_iters),
        embedding_gmm_path=str(args.embedding_gmm),
        gmm_learning_rate=float(args.gmm_learning_rate),
    )


if __name__ == "__main__":
    main()
