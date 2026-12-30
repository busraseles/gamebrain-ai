
import gymnasium as gym
import numpy as np
import pygame

from gymnasium import spaces

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    WINDOW_TITLE,
    WHITE
)

from src.simulation.car import Car
from src.simulation.track import Track
from src.simulation.checkpoint import CheckpointManager
from src.simulation.lidar import LidarSensor
from src.simulation.observation import ObservationBuilder

from src.rewards import RewardCalculator


class RacingEnv(gym.Env):

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 60
    }

    ACTION_MAP = {
        0: (False, False, 0),
        1: (True, False, 0),
        2: (False, True, 0),
        3: (False, False, 1),
        4: (False, False, -1),
        5: (True, False, 1),
        6: (True, False, -1)
    }

    def __init__(
        self,
        render_mode=None,
        max_steps=3000,
        reward_config=None
    ):

        super().__init__()

        if (
            render_mode is not None
            and render_mode not in self.metadata["render_modes"]
        ):
            raise ValueError("Invalid render mode.")

        if max_steps <= 0:
            raise ValueError("Maximum steps must be positive.")

        self.render_mode = render_mode
        self.max_steps = max_steps

        self.track = Track()

        self.car = Car(*self.track.start_position)
        self.car.angle = self.track.start_angle

        self.checkpoints = CheckpointManager(
            self.track
        )

        self.lidar = LidarSensor()

        self.observation_builder = ObservationBuilder(
            self.lidar
        )

        self.reward_calculator = RewardCalculator(
            self.track,
            reward_config
        )

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(
                self.observation_builder.observation_size,
            ),
            dtype=np.float32
        )

        self.action_space = spaces.Discrete(
            len(self.ACTION_MAP)
        )

        self.dt = 1.0 / 60.0

        self.current_step = 0
        self.total_reward = 0.0

        self.last_reward = None

        self.collision = False
        self.episode_finished = True

        self.screen = None
        self.clock = None
        self.font = None

        self.window_closed = False

    def decode_action(self, action):

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        return self.ACTION_MAP[int(action)]

    def _apply_action(self, action):

        throttle, braking, steering = (
            self.decode_action(action)
        )

        self.car.update(
            throttle=throttle,
            braking=braking,
            steering=steering,
            dt=self.dt
        )

    def _get_observation(self):

        return self.observation_builder.build(
            self.car,
            self.track
        )

    def _get_info(self):

        return {
            "speed": float(self.car.speed),

            "position": (
                float(self.car.position.x),
                float(self.car.position.y)
            ),

            "angle": float(self.car.angle),

            "current_step": self.current_step,

            "total_reward": self.total_reward,

            "next_checkpoint":
                self.checkpoints.next_checkpoint,

            "checkpoints_passed":
                self.checkpoints.total_passed,

            "lap_count":
                self.checkpoints.lap_count,

            "collision": self.collision,

            "reward_breakdown": self.last_reward
        }

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.car.reset(
            self.track.start_position,
            self.track.start_angle
        )

        self.checkpoints = CheckpointManager(
            self.track
        )

        self.reward_calculator.reset()

        self.current_step = 0
        self.total_reward = 0.0

        self.last_reward = None

        self.collision = False
        self.episode_finished = False
        self.window_closed = False

        observation = self._get_observation()

        info = self._get_info()

        if self.render_mode == "human":

            self.render()

            if self.window_closed:
                self.episode_finished = True

        return observation, info

    def step(self, action):

        if self.window_closed:

            raise gym.error.ResetNeeded(
                "Window closed. Call reset() before step()."
            )

        if self.episode_finished:

            raise gym.error.ResetNeeded(
                "Call reset() before step()."
            )

        previous_position = self.car.position.copy()

        previous_lap_count = (
            self.checkpoints.lap_count
        )

        self._apply_action(action)

        self.current_step += 1

        self.collision = self.track.check_collision(
            self.car
        )

        checkpoint_passed = False

        if not self.collision:

            checkpoint_passed = self.checkpoints.update(
                previous_position,
                self.car
            )

        lap_completed = (
            self.checkpoints.lap_count
            > previous_lap_count
        )

        # Updates LiDAR distances once per step.
        observation = self._get_observation()

        self.last_reward = (
            self.reward_calculator.calculate(
                previous_position=previous_position,
                current_position=self.car.position,
                speed=self.car.speed,
                max_speed=self.car.max_speed,
                dt=self.dt,
                lidar_distances=self.lidar.distances,
                checkpoint_passed=checkpoint_passed,
                lap_completed=lap_completed,
                collision=self.collision
            )
        )

        reward = self.last_reward["total"]

        self.total_reward += reward

        terminated = bool(
            self.collision or lap_completed
        )

        truncated = bool(
            self.current_step >= self.max_steps
        )

        self.episode_finished = (
            terminated or truncated
        )

        info = self._get_info()

        info["checkpoint_passed"] = bool(
            checkpoint_passed
        )

        info["lap_completed"] = bool(
            lap_completed
        )

        if self.render_mode == "human":

            self.render()

            if self.window_closed:

                truncated = True

                self.episode_finished = True

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )

    def _initialize_rendering(self):

        if self.screen is not None:
            return

        if self.render_mode == "human":

            pygame.display.init()
            pygame.font.init()

            self.screen = pygame.display.set_mode(
                (SCREEN_WIDTH, SCREEN_HEIGHT)
            )

            pygame.display.set_caption(
                WINDOW_TITLE + " - RL Environment"
            )

            self.clock = pygame.time.Clock()

        elif self.render_mode == "rgb_array":

            pygame.font.init()

            self.screen = pygame.Surface(
                (SCREEN_WIDTH, SCREEN_HEIGHT)
            )

        self.font = pygame.font.Font(None, 24)

    def _draw_frame(self):

        self.track.draw(self.screen)

        self.checkpoints.draw(self.screen)

        self.lidar.draw(
            self.screen,
            self.car
        )

        self.car.draw(self.screen)

        hud_items = [
            f"Speed: {self.car.speed:.1f}",
            f"Step: {self.current_step}",
            f"Reward: {self.total_reward:.2f}",
            f"Laps: {self.checkpoints.lap_count}"
        ]

        for index, item in enumerate(hud_items):

            text = self.font.render(
                item,
                True,
                WHITE
            )

            self.screen.blit(
                text,
                (15 + index * 245, 15)
            )

        if self.last_reward is not None:

            components = self.last_reward["components"]

            x = 385
            y = 255

            for name, value in components.items():

                color = (
                    (34, 197, 94)
                    if value > 0
                    else (239, 68, 68)
                    if value < 0
                    else WHITE
                )

                text = self.font.render(
                    f"{name}: {value:+.3f}",
                    True,
                    color
                )

                self.screen.blit(text, (x, y))

                y += 21

    def render(self):

        if self.render_mode is None:
            return None

        if self.window_closed:
            return None

        self._initialize_rendering()

        if self.render_mode == "human":

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    self.close()

                    self.window_closed = True

                    return None

        self._draw_frame()

        if self.render_mode == "human":

            pygame.display.flip()

            self.clock.tick(
                self.metadata["render_fps"]
            )

            return None

        if self.render_mode == "rgb_array":

            frame = pygame.surfarray.array3d(
                self.screen
            )

            return np.transpose(
                frame,
                (1, 0, 2)
            )

    def close(self):

        if (
            self.render_mode == "human"
            and self.screen is not None
        ):

            pygame.display.quit()

        self.screen = None
        self.clock = None
        self.font = None
