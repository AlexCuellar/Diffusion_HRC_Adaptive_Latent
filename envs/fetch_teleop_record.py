#!/usr/bin/env python3
"""
Teleoperate the fetch pygame env as **human** or **robot** (mouse goal), and save trajectories
to zarr compatible with ``diffusion_human_prediction.replay_buffer.ReplayBuffer`` / ``PushTStateDataset``.

Each saved episode stores:

- ``state`` — ``(T, 3)`` float32: ``x``, ``y`` (pixels) and **simulation time** in seconds
  from the episode start (``(t_index) * dt``).
- ``action`` — ``(T, 2)`` float32: the teleoperated goal (same as ``x, y`` only; time is *not* in
  the action, so the diffusion model still predicts 2D controls).

No cluster channel (add later if needed).

Workflow
--------
1. **Click your agent** (orange human / blue robot) to start **recording** an episode.
2. Move the mouse; that agent follows the cursor (other agent holds position).
3. Press **Space** when the episode is over (stops recording; no physics change required).
4. Choose **S** to **save** this trajectory to the zarr, or **D** to **discard** it.
5. The layout **resets**; click your agent again to start the next episode.
6. **Q** or close window: quit.

Example::

    python envs/fetch_teleop_record.py --role human --out data/fetch_human_01.zarr
"""

from __future__ import annotations

import argparse
import os
import sys
from enum import Enum, auto

import numpy as np
import pygame
import zarr
from pathlib import Path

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

def append_episode_zarr(out_path: str, positions_xy: np.ndarray, dt: float) -> None:
    """``positions_xy`` shape (T, 2) float32 — x,y in pixels. State adds a time column (seconds)."""
    xy = np.asarray(positions_xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"Expected (T, 2) trajectory, got {xy.shape}")
    if xy.shape[0] == 0:
        raise ValueError("Empty trajectory; nothing to save.")
    t_steps = int(xy.shape[0])
    time_s = (np.arange(t_steps, dtype=np.float32) * np.float32(dt)).reshape(-1, 1)
    state = np.concatenate([xy, time_s], axis=1)
    action = xy.copy()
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

    buffer.add_episode({"state": state, "action": action})
    print("Number of episodes in buffer:", buffer.n_episodes)
    print(f"Appended episode length {t_steps} (state (T,3), action (T,2)) -> {out_path}")

def _set_recording(env: FetchGame, role: str, on: bool) -> None:
    if role == "human":
        env.human_task_record = on
        env.robot_task_record = False
    else:
        env.robot_task_record = on
        env.human_task_record = False

def _path_list(env: FetchGame, role: str) -> list:
    return env.human_task_path if role == "human" else env.robot_task_path

def _clear_paths(env: FetchGame) -> None:
    env.human_task_path.clear()
    env.robot_task_path.clear()
    env.human_drag_tracking.clear()
    env.robot_drag_tracking.clear()

def _reset_session(env: FetchGame, role: str) -> None:
    """New layout and idle until next agent click."""
    env.set_game()
    _set_recording(env, role, False)

def run_teleop(role: str, out_path: str, dt: float) -> None:
    role = role.lower().strip()
    if role not in ("human", "robot"):
        raise ValueError("--role must be 'human' or 'robot'")

    pygame.init()
    pygame.display.set_caption(f"Fetch teleop ({role})")

    env = FetchGame(_default_object_layout(), dt=dt)
    env.show_human_target_marker = True
    _set_recording(env, role, False)

    phase = EpisodePhase.WAITING_AGENT_CLICK
    quit_all = False
    clock = pygame.time.Clock()

    hint_wait = env.title_font.render(
        "Click your agent to start an episode", True, (40, 40, 40)
    )
    hint_record = env.title_font.render(
        "Recording — Space when done", True, (40, 40, 40)
    )
    hint_review = env.title_font.render(
        "S save  |  D discard", True, (20, 100, 40)
    )
    hint_quit = env.font.render("Q quit", True, (80, 80, 80))

    while not quit_all:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                quit_all = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    quit_all = True
                elif phase == EpisodePhase.RECORDING and event.key == pygame.K_SPACE:
                    _set_recording(env, role, False)
                    phase = EpisodePhase.REVIEW_SAVE_OR_DISCARD
                elif phase == EpisodePhase.REVIEW_SAVE_OR_DISCARD:
                    if event.key == pygame.K_s:
                        path_list = _path_list(env, role)
                        if len(path_list) < 2:
                            print("Trajectory too short; nothing saved.")
                        else:
                            xy = np.asarray(path_list, dtype=np.float32)
                            append_episode_zarr(out_path, xy, float(env.dt))
                        _clear_paths(env)
                        _reset_session(env, role)
                        phase = EpisodePhase.WAITING_AGENT_CLICK
                    elif event.key == pygame.K_d:
                        print("Discarded episode.")
                        _clear_paths(env)
                        _reset_session(env, role)
                        phase = EpisodePhase.WAITING_AGENT_CLICK
                    env.set_game()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if phase != EpisodePhase.WAITING_AGENT_CLICK:
                    continue
                mx, my = float(event.pos[0]), float(event.pos[1])
                if role == "human":
                    if (env.human_x - mx) ** 2 + (env.human_y - my) ** 2 <= 22**2:
                        _clear_paths(env)
                        _set_recording(env, role, True)
                        phase = EpisodePhase.RECORDING
                else:
                    if (env.robot_x - mx) ** 2 + (env.robot_y - my) ** 2 <= 22**2:
                        _clear_paths(env)
                        _set_recording(env, role, True)
                        phase = EpisodePhase.RECORDING

        mx, my = pygame.mouse.get_pos()
        controls: dict[str, tuple[float, float]] = {}
        if phase == EpisodePhase.RECORDING:
            if role == "human":
                controls["human"] = (float(mx), float(my))
                controls["robot"] = (env.robot_x, env.robot_y)
            else:
                controls["robot"] = (float(mx), float(my))
                controls["human"] = (env.human_x, env.human_y)

        if controls:
            env.step(controls)

        env.render(mode="human", update_window=False)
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

        if phase == EpisodePhase.RECORDING and env.is_task_done():
            print("All objects delivered — press Space when you want to end the episode.")

        clock.tick(int(1 / max(dt, 1e-6)))

    pygame.quit()

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", type=str, required=True, choices=("human", "robot"))
    p.add_argument("--out", type=str, default=str(_ROOT / "data" / "fetch_robot_data" / "r_cyclic.zarr"), help="Zarr directory (episodes appended when you save).")
    p.add_argument("--dt", type=float, default=0.05, help="Simulation timestep (smaller = smoother recording).")
    args = p.parse_args()
    run_teleop(args.role, args.out, float(args.dt))


if __name__ == "__main__":
    main()
