#!/usr/bin/env python3
"""
Teleoperate the **robot** while the **human** follows a recorded trajectory from a human zarr
dataset. Each saved robot episode is paired with the **learned latent embedding** of the human
trajectory that was replayed (same convention as ``embeddings.npy`` from the trajectory VAE).

Only the robot is teleoperated (mouse goal). The human agent is driven open-loop from the
chosen dataset episode: each simulation step advances or holds the human position along that
trajectory (``move_absolute=True``).

While waiting for you to click the robot, the **first N samples** (default 32) of the upcoming
human trajectory are drawn as a purple path so you know what replay you will be paired with.
The episode is chosen when the layout appears (same logic as before: random / sequential / fixed).

Zarr layout per robot episode (compatible with ``ReplayBuffer``):

- ``data/state`` — ``(T, 3)`` float32: robot ``x``, ``y``, simulation time (seconds).
- ``data/action`` — ``(T, 2)`` float32: teleoperated robot goal (``x``, ``y``).
- ``data/human_embedding`` — ``(T, E)`` float32: rows repeat the same latent vector ``(E,)`` for
  the human trajectory whose replay accompanied this teleop session.
- ``data/human_source_episode`` — ``(T,)`` float32: index into the **human** zarr's episode list
  (optional alignment / debugging).

Example::

    python envs/_fetch_teleop_collaborative.py \\
      --human-dataset data/fetch_human_data/human_02_aug.zarr \\
      --episode-embeddings checkpoints/human_vae_fetch/embeddings.npy \\
      --out data/fetch_robot_data/r_with_human_emb.zarr
"""

from __future__ import annotations

import argparse
import os
import sys
from enum import Enum, auto
from pathlib import Path

import numpy as np
import pygame
import zarr

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from diffusion_human_prediction.replay_buffer import ReplayBuffer

try:
    from envs.fetch_env import WIDTH, HEIGHT, FetchGame
except ImportError:
    from fetch_env import WIDTH, HEIGHT, FetchGame


class EpisodePhase(Enum):
    WAITING_AGENT_CLICK = auto()
    RECORDING = auto()
    REVIEW_SAVE_OR_DISCARD = auto()


def _default_object_layout() -> list[tuple[float, float]]:
    return [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]


def load_human_episode_xy_and_embedding(
    human_zarr: str,
    episode_embeddings_path: str,
    episode_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ``positions_xy`` ``(T_h, 2)`` from human ``state`` and ``embedding`` ``(E,)`` from
    ``embeddings.npy`` row ``episode_idx``.
    """
    root = zarr.open(os.path.expanduser(human_zarr), mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    n_eps = len(ends)
    if n_eps == 0:
        raise ValueError(f"No episodes in {human_zarr}")
    if episode_idx < 0 or episode_idx >= n_eps:
        raise IndexError(f"episode_idx {episode_idx} out of range [0, {n_eps})")

    emb = np.load(os.path.expanduser(episode_embeddings_path))
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"embeddings.npy must be 2D (n_episodes, E), got {emb.shape}")
    if emb.shape[0] != n_eps:
        raise ValueError(
            f"embeddings rows ({emb.shape[0]}) must match human zarr n_episodes ({n_eps})"
        )

    start = int(ends[episode_idx - 1]) if episode_idx > 0 else 0
    end = int(ends[episode_idx])
    state = np.asarray(root["data"]["state"][start:end], dtype=np.float32)
    if state.shape[0] == 0:
        raise ValueError(f"Human episode {episode_idx} is empty.")
    xy = state[:, :2].copy()
    vec = np.asarray(emb[episode_idx], dtype=np.float32).reshape(-1)
    return xy, vec


def append_episode_collaborative_zarr(
    out_path: str,
    robot_positions_xy: np.ndarray,
    dt: float,
    human_embedding: np.ndarray,
    human_source_episode: int,
) -> None:
    """Append one robot episode with paired human trajectory embedding."""
    xy = np.asarray(robot_positions_xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"Expected (T, 2) robot trajectory, got {xy.shape}")
    if xy.shape[0] == 0:
        raise ValueError("Empty trajectory; nothing to save.")
    t_steps = int(xy.shape[0])
    time_s = (np.arange(t_steps, dtype=np.float32) * np.float32(dt)).reshape(-1, 1)
    state = np.concatenate([xy, time_s], axis=1)
    action = xy.copy()

    emb = np.asarray(human_embedding, dtype=np.float32).reshape(-1)
    e = emb.shape[0]
    human_embedding_full = np.tile(emb, (t_steps, 1)).astype(np.float32)
    src_ep = np.full((t_steps,), float(human_source_episode), dtype=np.float32)

    out_path = os.path.expanduser(out_path)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    if os.path.isdir(out_path) and any(os.scandir(out_path)):
        group = zarr.open(out_path, mode="a")
        buffer = ReplayBuffer.create_from_group(group)
    else:
        store = zarr.DirectoryStore(out_path)
        buffer = ReplayBuffer.create_empty_zarr(storage=store)

    buffer.add_episode(
        {
            "state": state,
            "action": action,
            "human_embedding": human_embedding_full,
            "human_source_episode": src_ep,
        }
    )
    print("Number of episodes in buffer:", buffer.n_episodes)
    print(
        f"Appended episode length {t_steps} with human embedding dim {e} "
        f"(source human episode {human_source_episode}) -> {out_path}"
    )


def _set_robot_recording(env: FetchGame, on: bool) -> None:
    env.robot_task_record = on
    env.human_task_record = False


def _clear_paths(env: FetchGame) -> None:
    env.human_task_path.clear()
    env.robot_task_path.clear()
    env.human_drag_tracking.clear()
    env.robot_drag_tracking.clear()


def _reset_session(env: FetchGame) -> None:
    env.set_game()
    _set_robot_recording(env, False)

def _human_preview_trajs(xy: np.ndarray | None, preview_steps: int) -> tuple[list[list[tuple[float, float]]], list[tuple[int, int, int]]]:
    """First ``preview_steps`` positions as one polyline for ``FetchGame.render(..., trajs=...)``."""
    if xy is None or xy.shape[0] == 0:
        return [], []
    k = min(int(preview_steps), int(xy.shape[0]))
    path = [(float(xy[t, 0]), float(xy[t, 1])) for t in range(k)]
    # Purple preview — distinct from human (orange tones) and robot (blue).
    color = (160, 70, 200)
    return [path], [color]


def run_collaborative_teleop(
    human_dataset: str,
    episode_embeddings: str,
    out_path: str,
    dt: float,
    *,
    human_dt: float,
    preview_steps: int,
    human_episode_mode: str,
    fixed_human_episode: int | None,
    shuffle_seed: int,
) -> None:
    pygame.init()
    pygame.display.set_caption("Fetch collaborative teleop (robot + replayed human)")

    human_dataset = os.path.expanduser(human_dataset)
    episode_embeddings = os.path.expanduser(episode_embeddings)

    root = zarr.open(human_dataset, mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    n_human_eps = len(ends)
    if n_human_eps == 0:
        raise ValueError(f"No episodes in human dataset: {human_dataset}")

    rng = np.random.default_rng(int(shuffle_seed))

    env = FetchGame(_default_object_layout(), dt=dt)
    env.show_human_target_marker = True
    _set_robot_recording(env, False)

    phase = EpisodePhase.WAITING_AGENT_CLICK
    quit_all = False
    clock = pygame.time.Clock()

    # Human replay state (set when an episode starts)
    human_xy_ep: np.ndarray | None = None
    replay_step: int = 0
    current_emb: np.ndarray | None = None
    current_human_ep_idx: int = 0

    # Pre-selected human episode for the next recording (chosen when entering WAITING phase).
    pending_human_xy: np.ndarray | None = None
    pending_emb: np.ndarray | None = None
    pending_human_ep_idx: int = 0

    hint_wait = env.title_font.render(
        "Click ROBOT to start", True, (40, 40, 40)
    )
    hint_record = env.title_font.render(
        "Recording — Space when done", True, (40, 40, 40)
    )
    hint_review = env.title_font.render(
        "S save  |  D discard", True, (20, 100, 40)
    )
    hint_quit = env.font.render("Q quit", True, (80, 80, 80))

    seq_cursor = 0

    def pick_human_episode() -> int:
        nonlocal seq_cursor
        mode = human_episode_mode.lower().strip()
        if mode == "fixed":
            if fixed_human_episode is None:
                raise ValueError("fixed_human_episode required when --human-episode-mode fixed")
            return int(fixed_human_episode) % n_human_eps
        if mode == "sequential":
            idx = int(seq_cursor % n_human_eps)
            seq_cursor += 1
            return idx
        if mode == "random":
            return int(rng.integers(0, n_human_eps))
        raise ValueError(f"Unknown --human-episode-mode: {human_episode_mode}")
    
    def refresh_pending_human_for_preview() -> None:
        """Pick the human episode for the next attempt and load trajectory + embedding."""
        nonlocal pending_human_xy, pending_emb, pending_human_ep_idx
        pending_human_ep_idx = pick_human_episode()
        pending_human_xy, pending_emb = load_human_episode_xy_and_embedding(
            human_dataset, episode_embeddings, pending_human_ep_idx
        )

    refresh_pending_human_for_preview()

    while not quit_all:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_all = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    quit_all = True
                elif phase == EpisodePhase.RECORDING and event.key == pygame.K_SPACE:
                    _set_robot_recording(env, False)
                    phase = EpisodePhase.REVIEW_SAVE_OR_DISCARD
                elif phase == EpisodePhase.REVIEW_SAVE_OR_DISCARD:
                    if event.key == pygame.K_s:
                        path_list = env.robot_task_path
                        if len(path_list) < 2:
                            print("Trajectory too short; nothing saved.")
                        elif current_emb is None:
                            print("Missing embedding; nothing saved.")
                        else:
                            xy = np.asarray(path_list, dtype=np.float32)
                            append_episode_collaborative_zarr(
                                out_path,
                                xy,
                                float(env.dt),
                                current_emb,
                                current_human_ep_idx,
                            )
                        _clear_paths(env)
                        human_xy_ep = None
                        _reset_session(env)
                        phase = EpisodePhase.WAITING_AGENT_CLICK
                        refresh_pending_human_for_preview()
                    elif event.key == pygame.K_d:
                        print("Discarded episode.")
                        _clear_paths(env)
                        human_xy_ep = None
                        _reset_session(env)
                        phase = EpisodePhase.WAITING_AGENT_CLICK
                        refresh_pending_human_for_preview()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if phase != EpisodePhase.WAITING_AGENT_CLICK:
                    continue
                mx, my = float(event.pos[0]), float(event.pos[1])
                if (env.robot_x - mx) ** 2 + (env.robot_y - my) ** 2 <= 22**2:
                    if pending_human_xy is None or pending_emb is None:
                        refresh_pending_human_for_preview()
                    assert pending_human_xy is not None and pending_emb is not None
                    _clear_paths(env)
                    human_xy_ep = pending_human_xy.copy()
                    current_emb = np.asarray(pending_emb, dtype=np.float32).copy()
                    current_human_ep_idx = int(pending_human_ep_idx)
                    replay_step = 0
                    _set_robot_recording(env, True)
                    phase = EpisodePhase.RECORDING

        mx, my = pygame.mouse.get_pos()
        controls: dict[str, tuple[float, float]] = {}
        if phase == EpisodePhase.RECORDING:
            if human_xy_ep is not None and human_xy_ep.shape[0] > 0:
                i = min(int(replay_step * dt / human_dt), human_xy_ep.shape[0] - 1)
                hx, hy = float(human_xy_ep[i, 0]), float(human_xy_ep[i, 1])
                controls["human"] = (hx, hy)
                replay_step += 1
            controls["robot"] = (float(mx), float(my))

        if controls:
            env.step(controls, move_absolute=False)

        preview_trajs: list[list[tuple[float, float]]] = []
        preview_colors: list[tuple[int, int, int]] = []
        if phase == EpisodePhase.WAITING_AGENT_CLICK:
            preview_trajs, preview_colors = _human_preview_trajs(pending_human_xy, preview_steps)
        env.render(
            mode="human",
            update_window=False,
            trajs=preview_trajs if preview_trajs else None,
            traj_line_width=2 if preview_trajs else 0,
            traj_point_radius=5 if preview_trajs else 0,
            traj_colors=preview_colors if preview_colors else None,
        )
        if env.window is not None and env.screen is not None:
            env.window.blit(env.screen, (0, 0))
            if phase == EpisodePhase.WAITING_AGENT_CLICK:
                env.window.blit(hint_wait, (12, 12))
            elif phase == EpisodePhase.RECORDING:
                env.window.blit(hint_record, (12, 12))
            else:
                env.window.blit(hint_review, (12, 12))
            env.window.blit(hint_quit, (12, 44))
            pygame.display.update()

        clock.tick(int(1 / max(dt, 1e-6)))

    pygame.quit()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human-dataset", type=str, default=str(_ROOT / "data" / "fetch_human_data" / "human_03_aug.zarr"), help="Zarr of human demonstrations (ReplayBuffer layout).")
    p.add_argument("--episode-embeddings", type=str, default=str(_ROOT / "checkpoints" / "human_vae_fetch" / "embeddings.npy"), help="embeddings.npy (n_episodes, E) aligned with --human-dataset episode order.")
    p.add_argument("--out", type=str, default=str(_ROOT / "data" / "fetch_robot_data" / "fetch_r_collaborative.zarr"), help="Output zarr for robot teleop (episodes appended on save).")
    p.add_argument("--dt", type=float, default=0.05, help="Simulation timestep.")
    p.add_argument("--human-dt", type=float, default=0.1, help="Simulation timestep for the robot.")
    p.add_argument("--human-episode-mode", type=str, choices=("random", "sequential", "fixed"), default="sequential", help="How to choose the human trajectory for each new robot episode.")
    p.add_argument("--fixed-human-episode", type=int, default=None, help="When --human-episode-mode fixed: index into human zarr episodes.")
    p.add_argument("--shuffle-seed", type=int, default=0, help="RNG seed for --human-episode-mode random.")
    p.add_argument("--preview-steps", type=int, default=32, help="While waiting to click the robot, draw this many first human trajectory samples.")
    args = p.parse_args()

    run_collaborative_teleop(
        args.human_dataset,
        args.episode_embeddings,
        args.out,
        float(args.dt),
        human_dt=float(args.human_dt),
        preview_steps=int(args.preview_steps),
        human_episode_mode=args.human_episode_mode,
        fixed_human_episode=args.fixed_human_episode,
        shuffle_seed=int(args.shuffle_seed),
    )


if __name__ == "__main__":
    main()
