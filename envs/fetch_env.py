"""
Pygame fetch-style environment: human and robot agents move in 2D, drag objects to deletion zones.

Used by ``fetch_teleop_record.py`` and the ``__main__`` demo. Assets are optional under ``envs/assets/``.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from typing import Optional

import numpy as np
import pygame

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.normpath(os.path.join(_BASE_DIR, ".."))
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

SIZE_MULTIPLY = 1
WIDTH = int(800 * SIZE_MULTIPLY)
HEIGHT = int(600 * SIZE_MULTIPLY)


class Object:
    """Draggable target (e.g. 'food') with fixed index."""

    def __init__(self, pos: tuple[float, float], idx: int) -> None:
        self.pos = pos
        self.idx = idx
        self.done = False

    def __hash__(self) -> int:
        return self.idx

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Object):
            return False
        return self.idx == other.idx


class FetchGame:
    """
    Two agents (human bottom, robot top), objects to grab and deliver to top/bottom deletion zones.
    """

    def __init__(self, object_locations: list[tuple[float, float]], dt: float = 0.1) -> None:
        self.robot_idx = 0
        self.human_idx = 1

        self.WIDTH, self.HEIGHT = WIDTH, HEIGHT
        self.show_human_target_marker = True
        self.latest_human_target: Optional[tuple[float, float]] = None
        self.latest_robot_target: Optional[tuple[float, float]] = None
        self.clock: Optional[pygame.time.Clock] = None
        self.size_multiply = SIZE_MULTIPLY

        self.WHITE = (255, 255, 255)
        self.RED = (231, 76, 60)
        self.DARK_RED = (192, 57, 43)
        self.GREEN = (46, 204, 113)
        self.BLACK = (44, 62, 80)
        self.ORANGE = (230, 126, 34)
        self.PALE_ORANGE = (250, 215, 160)
        self.BLUE = (52, 152, 219)
        self.PALE_BLUE = (174, 214, 241)
        self.BROWN = (121, 85, 72)
        self.BG_COLOR = (236, 240, 241)
        self.GRID_COLOR = (218, 223, 225)

        pygame.init()
        self.font = pygame.font.SysFont("Verdana", int(20 * self.size_multiply))
        self.title_font = pygame.font.SysFont(
            "Verdana", int(28 * self.size_multiply), bold=True
        )

        self.using_assets = True
        self.assets_loaded = False
        self.objects_locations = object_locations
        self.set_game()
        self.screen: Optional[pygame.Surface] = None
        self.window: Optional[pygame.Surface] = None

        self.dt = dt

        self.robot_max_speed = 220 * self.size_multiply
        self.human_max_speed = 200 * self.size_multiply
        self.object_max_speed = 1000 * self.size_multiply
        self.hold_time: dict[tuple[int, int], float] = {}
        for j in self.objects:
            self.hold_time[self.human_idx, j.idx] = 1.5
            self.hold_time[self.robot_idx, j.idx] = 1.5

    def draw_deletion_zone(self) -> None:
        assert self.screen is not None
        for zone in [self.deletion_zone_user, self.deletion_zone_robot]:
            shadow_rect = zone.move(4, 4)
            pygame.draw.rect(self.screen, (200, 200, 200), shadow_rect, border_radius=10)
            pygame.draw.rect(self.screen, self.BROWN, zone, width=3, border_radius=10)
            inner_rect = zone.inflate(-6, -6)
            pygame.draw.rect(self.screen, (245, 222, 179), inner_rect, border_radius=8)

    def draw_background(self) -> None:
        assert self.screen is not None
        self.screen.fill(self.BG_COLOR)
        grid_size = 40
        for x in range(0, self.WIDTH, grid_size):
            pygame.draw.line(self.screen, self.GRID_COLOR, (x, 0), (x, self.HEIGHT), 1)
        for y in range(0, self.HEIGHT, grid_size):
            pygame.draw.line(self.screen, self.GRID_COLOR, (0, y), (self.WIDTH, y), 1)

    def move_human(self, target_x: float, target_y: float, move_absolute: bool = False) -> None:
        self.latest_human_target = (target_x, target_y)
        if move_absolute:
            self.human_x = target_x
            self.human_y = target_y
        else:
            dx, dy = target_x - self.human_x, target_y - self.human_y
            distance = math.sqrt(dx**2 + dy**2)

            if distance > 0:
                move_x = (dx / distance) * min(self.human_max_speed * self.dt, distance)
                move_y = (dy / distance) * min(self.human_max_speed * self.dt, distance)
                self.human_x += move_x
                self.human_y += move_y

        if self.human_task_record:
            self.human_task_path.append((float(self.human_x), float(self.human_y)))
            self.human_drag_tracking.append(1 if self.dragging_index_human is not None else -1)

    def move_robot(self, target_x: float, target_y: float, move_absolute: bool = False) -> None:
        self.latest_robot_target = (target_x, target_y)
        if move_absolute:
            self.robot_x = target_x
            self.robot_y = target_y
        else:
            dx, dy = target_x - self.robot_x, target_y - self.robot_y
            distance = math.sqrt(dx**2 + dy**2)
            if distance > 0:
                move_x = (dx / distance) * min(self.robot_max_speed * self.dt, distance)
                move_y = (dy / distance) * min(self.robot_max_speed * self.dt, distance)
                self.robot_x += move_x
                self.robot_y += move_y

        if self.robot_task_record:
            self.robot_task_path.append((float(self.robot_x), float(self.robot_y)))
            self.robot_drag_tracking.append(1 if self.dragging_index_robot is not None else -1)

    def load_assets(self) -> None:
        asset_dir = os.path.join(_ROOT_DIR, "assets")
        try:
            self.human_img = pygame.image.load(os.path.join(asset_dir, "human_icon.png")).convert_alpha()
            self.robot_img = pygame.image.load(os.path.join(asset_dir, "robot_icon.png")).convert_alpha()
            self.food_img = pygame.image.load(os.path.join(asset_dir, "food_icon.png")).convert_alpha()
            self.human_img_size = 30 * self.size_multiply
            self.robot_img_size = 34 * self.size_multiply
            self.food_img_size = 30 * self.size_multiply
            self.human_img = pygame.transform.scale(
                self.human_img, (self.human_img_size, self.human_img_size)
            )
            self.robot_img = pygame.transform.scale(
                self.robot_img, (self.robot_img_size, self.robot_img_size)
            )
            self.food_img = pygame.transform.scale(
                self.food_img, (self.food_img_size, self.food_img_size)
            )
            self.using_assets = True
        except pygame.error as e:
            print(f"Could not load images from {asset_dir}: {e}. Using circles.")
            self.using_assets = False
            self.human_img = None
            self.robot_img = None
            self.food_img = None
            self.human_img_size = 30 * self.size_multiply
            self.robot_img_size = 34 * self.size_multiply
            self.food_img_size = 30 * self.size_multiply

    def update_objects(self) -> None:
        def determine_movement_from_agent(
            dragged_object: Optional[Object], agent_x: float, agent_y: float
        ) -> Optional[Object]:
            if dragged_object is not None:
                x, y = dragged_object.pos
                dx, dy = agent_x - x, agent_y - y
                distance = math.sqrt(dx**2 + dy**2)

                if distance > 0:
                    move_x = (dx / distance) * min(self.object_max_speed * self.dt, distance)
                    move_y = (dy / distance) * min(self.object_max_speed * self.dt, distance)
                    new_x, new_y = x + move_x, y + move_y
                    dragged_object.pos = (new_x, new_y)

                    if self.deletion_zone_user.collidepoint(
                        new_x, new_y
                    ) or self.deletion_zone_robot.collidepoint(new_x, new_y):
                        self.objects.remove(dragged_object)
                        self.completed_tasks.append(dragged_object)
                        self.object_timers.pop(dragged_object)
                        dragged_object = None
            return dragged_object

        self.dragging_index_human = determine_movement_from_agent(
            self.dragging_index_human, self.human_x, self.human_y
        )
        self.dragging_index_robot = determine_movement_from_agent(
            self.dragging_index_robot, self.robot_x, self.robot_y
        )
        for obj in self.objects:
            x, y = obj.pos
            if not self.object_completed[obj]:
                self.agent_activating_object[obj] = -1
                if (x - self.human_x) ** 2 + (y - self.human_y) ** 2 <= 15**2:
                    self.agent_activating_object[obj] = self.human_idx
                if (x - self.robot_x) ** 2 + (y - self.robot_y) ** 2 <= 15**2:
                    self.agent_activating_object[obj] = self.robot_idx
                if self.agent_activating_object[obj] >= 0:
                    self.object_timers[obj] += self.dt
                    if self.object_timers[obj] >= self.hold_time[
                        self.agent_activating_object[obj], obj.idx
                    ]:
                        self.object_completed[obj] = True
                        if self.agent_activating_object[obj] == self.human_idx:
                            self.dragging_index_human = obj
                        if self.agent_activating_object[obj] == self.robot_idx:
                            self.dragging_index_robot = obj

    def draw_objects(self) -> None:
        assert self.screen is not None
        for obj in self.objects:
            x, y = obj.pos
            radius = int(20 * self.size_multiply)

            pygame.draw.circle(self.screen, (180, 180, 180), (x + 3, y + 3), radius)

            if self.object_completed[obj]:
                color = self.GREEN
            elif self.agent_activating_object[obj] < 0:
                color = self.RED
            else:
                ratio = min(
                    self.object_timers[obj]
                    / self.hold_time[self.agent_activating_object[obj], obj.idx],
                    1.0,
                )
                color = [
                    int(self.RED[i] * (1 - ratio) + self.GREEN[i] * ratio)
                    for i in range(3)
                ]

            pygame.draw.circle(self.screen, color, (x, y), radius)
            pygame.draw.circle(self.screen, self.WHITE, (x, y), radius, width=2)

            if self.using_assets and self.food_img is not None:
                img_pos = (x - self.food_img_size / 2, y - self.food_img_size / 2)
                self.screen.blit(self.food_img, img_pos)
            text = self.font.render(str(obj.idx), True, self.BLACK)
            text_rect = text.get_rect(center=(x, y))
            self.screen.blit(text, text_rect)

    def is_task_done(self) -> bool:
        return len(self.completed_tasks) == len(self.objects_locations)

    def set_game(self) -> None:
        self.idx_to_object = {}
        self.objects = []
        for idx, loc in enumerate(self.objects_locations):
            obj = Object(loc, idx)
            self.idx_to_object[idx] = obj
            self.objects.append(obj)
        self.completed_tasks = []
        self.object_timers = {w: 0 for w in self.objects}
        self.object_completed = {w: False for w in self.objects}
        self.agent_activating_object = {w: -1 for w in self.objects}
        self.dragging_index_human = None
        self.dragging_index_robot = None

        self.deletion_zone_user = pygame.Rect(
            WIDTH // 2 - int(25 * self.size_multiply),
            self.HEIGHT - int(96 * self.size_multiply),
            int(50 * self.size_multiply),
            int(50 * self.size_multiply),
        )
        self.deletion_zone_robot = pygame.Rect(
            WIDTH // 2 - int(25 * self.size_multiply),
            int(96 * self.size_multiply),
            int(50 * self.size_multiply),
            int(50 * self.size_multiply),
        )

        self.human_task_path = []
        self.human_drag_tracking = []
        self.human_task_record = False

        self.robot_task_path = []
        self.robot_drag_tracking = []
        self.robot_task_record = False

        self.robot_x, self.robot_y = float(self.WIDTH // 2), float(120 * self.size_multiply)
        self.human_x, self.human_y = float(self.WIDTH // 2), float(self.HEIGHT - 70 * self.size_multiply)

        self.clock = pygame.time.Clock()
        self.doing_task = True

    @staticmethod
    def _lerp_rgb(
        a: tuple[int, int, int], b: tuple[int, int, int], t: float
    ) -> tuple[int, int, int]:
        t = max(0.0, min(1.0, float(t)))
        return (
            int(round(a[0] * (1.0 - t) + b[0] * t)),
            int(round(a[1] * (1.0 - t) + b[1] * t)),
            int(round(a[2] * (1.0 - t) + b[2] * t)),
        )

    def render(
        self,
        mode: str = "human",
        trajs: Optional[list[list[tuple[float, float]]]] = None,
        *,
        update_window: bool = True,
        traj_line_width: int = 0,
        traj_point_radius: int = 5,
        traj_line_color: Optional[tuple[int, int, int]] = None,
        traj_colors: Optional[list[tuple[int, int, int]]] = None,
        traj_time_gradient: bool = False,
        traj_gradient_start: tuple[int, int, int] = (55, 110, 230),
        traj_gradient_end: tuple[int, int, int] = (230, 55, 55),
    ) -> np.ndarray:
        """
        Draw the scene onto ``self.screen``. If ``mode == "human"`` and ``update_window``,
        blit to the pygame window and pump events.

        When ``trajs`` is set, each path is drawn as circles of radius ``traj_point_radius``
        (use ``0`` to skip, unless ``traj_time_gradient`` is True — then a default radius is used).
        If ``traj_line_width > 0`` and a path has at least two points,
        ``pygame.draw.lines`` is used between consecutive samples (unless ``traj_time_gradient``).
        If ``traj_colors`` is set, entry ``i`` overrides the line and point color for ``trajs[i]``;
        otherwise ``traj_line_color`` (default black) is used for every path.

        If ``traj_time_gradient`` is True, lines are not drawn; each point is filled with a color
        interpolated from ``traj_gradient_start`` (earlier / near-term samples) to
        ``traj_gradient_end`` (later samples) — default blue toward red along the horizon.

        Returns an RGB uint8 array (H, W, 3).
        """
        if self.screen is None and mode == "human":
            pygame.display.init()
            self.window = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()
        if not self.assets_loaded:
            self.load_assets()
            self.assets_loaded = True

        canvas = pygame.Surface((self.WIDTH, self.HEIGHT))
        self.screen = canvas

        self.draw_background()
        self.draw_deletion_zone()
        self.draw_objects()

        for ax, ay, color, img, img_size in [
            (self.human_x, self.human_y, self.PALE_ORANGE, self.human_img, self.human_img_size),
            (self.robot_x, self.robot_y, self.PALE_BLUE, self.robot_img, self.robot_img_size),
        ]:
            pygame.draw.circle(
                self.screen, (180, 180, 180), (int(ax + 4), int(ay + 4)), int(20 * self.size_multiply)
            )
            pygame.draw.circle(self.screen, color, (int(ax), int(ay)), int(20 * self.size_multiply))
            pygame.draw.circle(self.screen, self.WHITE, (int(ax), int(ay)), int(20 * self.size_multiply), 2)
            if self.using_assets and img is not None:
                self.screen.blit(img, (int(ax - img_size // 2), int(ay - img_size // 2)))

        if trajs is not None:
            default_line = traj_line_color if traj_line_color is not None else self.BLACK
            pr = traj_point_radius
            if traj_time_gradient and pr <= 0:
                pr = 4
            for i, traj in enumerate(trajs):
                line_color = default_line
                if traj_colors is not None and i < len(traj_colors):
                    line_color = traj_colors[i]
                if traj_time_gradient:
                    n = len(traj)
                    if n == 0:
                        continue
                    for k, point in enumerate(traj):
                        u = float(k) / float(max(n - 1, 1))
                        pc = self._lerp_rgb(traj_gradient_start, traj_gradient_end, u)
                        pygame.draw.circle(
                            self.screen,
                            pc,
                            (int(point[0]), int(point[1])),
                            pr,
                        )
                else:
                    if len(traj) >= 2 and traj_line_width > 0:
                        pts = [(int(p[0]), int(p[1])) for p in traj]
                        pygame.draw.lines(self.screen, line_color, False, pts, traj_line_width)
                    if traj_point_radius > 0:
                        for point in traj:
                            pygame.draw.circle(
                                self.screen,
                                line_color,
                                (int(point[0]), int(point[1])),
                                traj_point_radius,
                            )

        if self.show_human_target_marker and self.latest_human_target is not None:
            hx, hy = int(self.latest_human_target[0]), int(self.latest_human_target[1])
            pygame.draw.circle(self.screen, (255, 0, 0), (hx, hy), 6, width=2)

        img = np.transpose(np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)).copy()

        if mode == "human" and self.window is not None and update_window:
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

        return img

    def get_obs(self) -> list[float]:
        """Robot-centric observation (position); extend as needed."""
        return [self.robot_x, self.robot_y]

    def step(self, controls: dict[str, tuple[float, float]], move_absolute: bool = False) -> list[float]:
        self.update_objects()
        if "human" in controls:
            human_x, human_y = controls["human"]
            self.move_human(human_x, human_y, move_absolute = move_absolute)
        if "robot" in controls:
            robot_x, robot_y = controls["robot"]
            self.move_robot(robot_x, robot_y, move_absolute = move_absolute)
        return self.get_obs()

    def get_action(self) -> tuple[int, int]:
        return pygame.mouse.get_pos()

    def get_copy(self) -> "FetchGame":
        new_env = FetchGame(self.objects_locations, dt=self.dt)
        new_env.robot_x, new_env.robot_y = self.robot_x, self.robot_y
        new_env.human_x, new_env.human_y = self.human_x, self.human_y
        new_env.objects = copy.deepcopy(self.objects)
        new_env.completed_tasks = copy.deepcopy(self.completed_tasks)
        new_env.object_timers = copy.deepcopy(self.object_timers)
        new_env.object_completed = copy.deepcopy(self.object_completed)
        new_env.agent_activating_object = copy.deepcopy(self.agent_activating_object)
        new_env.dragging_index_human = self.dragging_index_human
        new_env.dragging_index_robot = self.dragging_index_robot
        new_env.latest_human_target = self.latest_human_target
        new_env.latest_robot_target = self.latest_robot_target
        return new_env


if __name__ == "__main__":
    pygame.init()
    objects = [
        (5 * WIDTH // 15, HEIGHT // 2),
        (6 * WIDTH // 15, HEIGHT // 2),
        (9 * WIDTH // 15, HEIGHT // 2),
        (10 * WIDTH // 15, HEIGHT // 2),
    ]

    env = FetchGame(objects, dt=0.1)
    quit_game = False
    num_games = 1
    for i in range(num_games):
        game_ended = False
        game_started = False
        print("Starting demo game", i)
        if quit_game:
            break
        while not game_ended and not quit_game:
            if env.is_task_done():
                game_ended = True
                continue
            mouse_x, mouse_y = pygame.mouse.get_pos()
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_q
                ):
                    quit_game = True
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
                    if (env.human_x - mouse_x) ** 2 + (env.human_y - mouse_y) ** 2 <= 15**2:
                        game_started = True
            env.render(mode="human")
            if not game_started:
                continue
            env.step({"human": (float(mouse_x), float(mouse_y))})
            if env.clock:
                env.clock.tick(int(1 / max(env.dt, 1e-6)))
        env.set_game()
    pygame.quit()
