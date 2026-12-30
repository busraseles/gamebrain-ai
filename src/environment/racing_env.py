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
        max_steps=3000
    ):

        super().__init__()

        if (
            render_mode is not None
            and render_mode not in self.metadata["render_modes"]
        ):
            raise ValueError("Invalid render mode.")

        if max_steps <= 0:
            raise ValueError(
                "Maximum steps must be positive."
            )

        self.render_mode = render_mode
        self.max_steps = max_steps

        # Simulation components
        self.track = Track()

        self.car = Car(
            *self.track.start_position
        )

        self.car.angle = self.track.start_angle

        self.checkpoints = CheckpointManager(
            self.track
        )

        self.lidar = LidarSensor()

        self.observation_builder = ObservationBuilder(
            self.lidar
        )

        # Observation space
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(
                self.observation_builder.observation_size,
            ),
            dtype=np.float32
        )

        # Action space
        self.action_space = spaces.Discrete(
            len(self.ACTION_MAP)
        )

        # Simulation configuration
        self.dt = 1.0 / 60.0

        # Episode tracking
        self.current_step = 0
        self.total_reward = 0.0
        self.collision = False
        self.episode_finished = True

        # Rendering components
        self.screen = None
        self.clock = None
        self.font = None
        self.window_closed = False

    # -----------------------------------------
    # ACTION MANAGEMENT
    # -----------------------------------------

    def decode_action(self, action):

        if not self.action_space.contains(action):
            raise ValueError(
                f"Invalid action: {action}"
            )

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

    # -----------------------------------------
    # OBSERVATION AND INFORMATION
    # -----------------------------------------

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
            "next_checkpoint": self.checkpoints.next_checkpoint,
            "checkpoints_passed": self.checkpoints.total_passed,
            "lap_count": self.checkpoints.lap_count,
            "collision": self.collision
        }

    # -----------------------------------------
    # EPISODE RESET
    # -----------------------------------------

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        # Reset vehicle
        self.car.reset(
            self.track.start_position,
            self.track.start_angle
        )

        # Reset checkpoint system
        self.checkpoints = CheckpointManager(
            self.track
        )

        # Reset episode state
        self.current_step = 0
        self.total_reward = 0.0
        self.collision = False
        self.episode_finished = False
        self.window_closed = False

        # Generate initial observation
        observation = self._get_observation()

        # Generate diagnostic information
        info = self._get_info()

        # Render initial frame
        if self.render_mode == "human":
            self.render()

            if self.window_closed:
                self.episode_finished = True

        return observation, info

    # -----------------------------------------
    # TEMPORARY REWARD SYSTEM
    # -----------------------------------------

    def _calculate_reward(
        self,
        checkpoint_passed,
        lap_completed
    ):

        if self.collision:
            return -20.0

        reward = 0.0

        if checkpoint_passed:
            reward += 10.0

        if lap_completed:
            reward += 50.0

        return reward

    # -----------------------------------------
    # SIMULATION STEP
    # -----------------------------------------

    def step(self, action):

        # Check window state
        if self.window_closed:
            raise gym.error.ResetNeeded(
                "Window closed. Call reset() before step()."
            )

        # Ensure an active episode
        if self.episode_finished:
            raise gym.error.ResetNeeded(
                "Call reset() before step()."
            )

        # Store previous simulation state
        previous_position = self.car.position.copy()

        previous_lap_count = (
            self.checkpoints.lap_count
        )

        # Apply agent action
        self._apply_action(action)

        # Update step counter
        self.current_step += 1

        # Collision detection
        self.collision = self.track.check_collision(
            self.car
        )

        # Checkpoint detection
        checkpoint_passed = False

        if not self.collision:

            checkpoint_passed = self.checkpoints.update(
                previous_position,
                self.car
            )

        # Lap completion
        lap_completed = (
            self.checkpoints.lap_count
            > previous_lap_count
        )

        # Calculate temporary reward
        reward = self._calculate_reward(
            checkpoint_passed,
            lap_completed
        )

        self.total_reward += reward

        # Natural episode termination
        terminated = bool(
            self.collision or lap_completed
        )

        # External episode limit
        truncated = bool(
            self.current_step >= self.max_steps
        )

        # Update episode state
        self.episode_finished = (
            terminated or truncated
        )

        # Generate updated observation
        observation = self._get_observation()

        # Generate diagnostic information
        info = self._get_info()

        info["checkpoint_passed"] = bool(
            checkpoint_passed
        )

        info["lap_completed"] = bool(
            lap_completed
        )

        # Human mode rendering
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

    # -----------------------------------------
    # RENDERING INITIALIZATION
    # -----------------------------------------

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

    # -----------------------------------------
    # FRAME DRAWING
    # -----------------------------------------

    def _draw_frame(self):

        # Draw racing track
        self.track.draw(self.screen)

        # Draw checkpoints
        self.checkpoints.draw(self.screen)

        # Draw LiDAR rays
        self.lidar.draw(
            self.screen,
            self.car
        )

        # Draw vehicle
        self.car.draw(self.screen)

        # HUD information
        hud_items = [
            f"Speed: {self.car.speed:.1f}",
            f"Step: {self.current_step}",
            f"Reward: {self.total_reward:.1f}",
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

    # -----------------------------------------
    # RENDER MODE CONTROLLER
    # -----------------------------------------

    def render(self):

        # Headless mode
        if self.render_mode is None:
            return None

        if self.window_closed:
            return None

        self._initialize_rendering()

        # Handle window events
        if self.render_mode == "human":

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    self.close()

                    self.window_closed = True

                    return None

        # Draw simulation frame
        self._draw_frame()

        # Human mode
        if self.render_mode == "human":

            pygame.display.flip()

            self.clock.tick(
                self.metadata["render_fps"]
            )

            return None

        # RGB array mode
        if self.render_mode == "rgb_array":

            frame = pygame.surfarray.array3d(
                self.screen
            )

            return np.transpose(
                frame,
                (1, 0, 2)
            )

    # -----------------------------------------
    # RESOURCE CLEANUP
    # -----------------------------------------

    def close(self):

        if (
            self.render_mode == "human"
            and self.screen is not None
        ):
            pygame.display.quit()

        self.screen = None
        self.clock = None
        self.font = None
