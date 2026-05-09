import numpy as np
import os
from typing import Sequence

import sys
_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envs.fetch_augment_trajectories import default_object_centers
from envs.fetch_augment_trajectories import load_episodes

_TRAJ_PALETTE: list[tuple[int, int, int]] = [
    (41, 128, 185),
    (39, 174, 96),
    (142, 68, 173),
    (211, 84, 0),
    (192, 57, 43),
    (22, 160, 133),
    (243, 156, 18),
    (52, 73, 94),
    (127, 140, 141),
    (44, 62, 80),
]

def trajectories_from_zarr(
    zarr_path: str,
    *,
    trajectory_key: str = "state",
    max_episodes: int | None = None,
    step: int = 1,
) -> list[list[tuple[float, float]]]:
    """
    Load polylines from a ReplayBuffer-style zarr (``data/{trajectory_key}`` per episode).

    ``step > 1`` keeps every ``step``-th frame along time (lighter drawing for long episodes).
    """
    episodes, keys = load_episodes(zarr_path)
    if not episodes:
        return []
    if trajectory_key not in keys:
        raise KeyError(f"zarr has no data/{trajectory_key}; available: {keys}")
    if max_episodes is not None:
        episodes = episodes[: int(max_episodes)]
    out: list[list[tuple[float, float]]] = []
    step = max(1, int(step))
    for ep in episodes:
        arr = np.asarray(ep[trajectory_key], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"{trajectory_key} must be (T, D) with D>=2 (x,y[,...]), got {arr.shape}")
        sl = arr[::step, :2]
        out.append([(float(x), float(y)) for x, y in sl])
    return out


def render_fetch_with_zarr_trajectories(
    zarr_path: str,
    *,
    object_locations: Sequence[tuple[float, float]] | None = None,
    trajectory_key: str = "state",
    max_episodes: int | None = None,
    step: int = 1,
    traj_line_width: int = 2,
    traj_point_radius: int = 0,
    traj_line_color: tuple[int, int, int] | None = None,
    color_cycle: bool = True,
    save_path: str | None = None,
    show_window: bool = False,
    interactive: bool = True,
) -> np.ndarray:
    """
    Build a ``FetchGame`` with the given object layout and draw **all** loaded trajectories on top.

    Trajectories are read from ``zarr_path`` (same layout as teleop / augmentation). Use
    ``max_episodes`` / ``step`` if drawing hundreds of paths. By default each path gets a distinct
    color from a fixed palette (``color_cycle=False`` uses ``traj_line_color`` or dark gray).

    Returns an RGB ``uint8`` array ``(HEIGHT, WIDTH, 3)``. If ``save_path`` is set, saves a PNG
    (requires matplotlib). If ``show_window`` is True, opens a pygame window; when ``interactive``,
    the window stays open until **Q** or the close button.
    """
    import pygame

    try:
        from envs.fetch_env import FetchGame
    except ImportError:
        from fetch_env import FetchGame

    pygame.init()
    trajs = trajectories_from_zarr(
        zarr_path,
        trajectory_key=trajectory_key,
        max_episodes=max_episodes,
        step=step,
    )
    if not trajs:
        raise ValueError(f"No trajectories to draw from {zarr_path!r}")

    if object_locations is not None:
        layout = list(object_locations)
    else:
        layout = default_object_centers()

    env = FetchGame(layout, dt=0.1)
    env.show_human_target_marker = False

    traj_colors: list[tuple[int, int, int]] | None = None
    if color_cycle:
        traj_colors = [_TRAJ_PALETTE[i % len(_TRAJ_PALETTE)] for i in range(len(trajs))]
    line_fallback = None if color_cycle else traj_line_color

    render_mode = "human" if show_window else "rgb_array"

    def _draw() -> np.ndarray:
        return env.render(
            mode=render_mode,
            trajs=trajs,
            update_window=show_window,
            traj_line_width=traj_line_width,
            traj_point_radius=traj_point_radius,
            traj_line_color=line_fallback,
            traj_colors=traj_colors,
        )

    img = _draw()

    if save_path is not None:
        out = os.path.expanduser(save_path)
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.imsave(out, img)

    if show_window and interactive:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    running = False
            img = _draw()
            if env.clock is not None:
                env.clock.tick(30)

    return img

if __name__ == "__main__":
    render_fetch_with_zarr_trajectories(
        "data/fetch_robot_data/fetch_r_collaborative.zarr",
        show_window=True,
    )