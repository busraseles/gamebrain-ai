
import numpy as np
import pygame

from src.simulation.progress import ProgressTracker

from .reward_config import RewardConfig
from .driving_reward import DrivingReward
from .penalty_reward import PenaltyReward


class RewardCalculator:

    def __init__(self, track, config=None):

        self.config = (
            config if config is not None
            else RewardConfig()
        )

        self.progress_tracker = ProgressTracker(track)

        self.driving_reward = DrivingReward(
            self.config
        )

        self.penalty_reward = PenaltyReward(
            self.config
        )

    def reset(self):

        self.penalty_reward.reset()

    def calculate_progress_reward(
        self,
        progress_delta,
        max_step_distance
    ):

        if max_step_distance <= 0:
            raise ValueError(
                "Maximum step distance must be positive."
            )

        if progress_delta <= self.config.progress_epsilon:
            return 0.0

        progress_ratio = float(
            np.clip(
                progress_delta / max_step_distance,
                0.0,
                1.0
            )
        )

        return (
            self.config.progress_weight
            * progress_ratio
        )

    def calculate(
        self,
        previous_position,
        current_position,
        speed,
        max_speed,
        dt,
        lidar_distances,
        checkpoint_passed=False,
        lap_completed=False,
        collision=False
    ):

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid delta time.")

        if not np.isfinite(max_speed) or max_speed <= 0:
            raise ValueError("Invalid maximum speed.")

        if not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid speed.")

        max_step_distance = max_speed * dt

        previous_position = pygame.Vector2(
            previous_position
        )

        current_position = pygame.Vector2(
            current_position
        )

        actual_distance = previous_position.distance_to(
            current_position
        )

        raw_progress_delta = (
            self.progress_tracker.calculate_delta(
                previous_position,
                current_position
            )
        )

        progress_limit = min(
            actual_distance,
            max_step_distance
        )

        progress_delta = float(
            np.clip(
                raw_progress_delta,
                -progress_limit,
                progress_limit
            )
        )

        driving = self.driving_reward.calculate(
            speed=speed,
            max_speed=max_speed,
            progress_delta=progress_delta,
            max_step_distance=max_step_distance,
            lidar_distances=lidar_distances
        )

        penalties = self.penalty_reward.calculate(
            speed=speed,
            progress_delta=progress_delta,
            max_step_distance=max_step_distance,
            collision=collision
        )

        components = {
            "progress_reward":
                self.calculate_progress_reward(
                    progress_delta,
                    max_step_distance
                ),

            "speed_reward":
                driving["speed_reward"],

            "checkpoint_reward":
                self.config.checkpoint_reward
                if checkpoint_passed else 0.0,

            "lap_reward":
                self.config.lap_reward
                if lap_completed else 0.0,

            "safety_penalty":
                driving["safety_penalty"],

            "collision_penalty":
                penalties["collision_penalty"],

            "idle_penalty":
                penalties["idle_penalty"],

            "wrong_direction_penalty":
                penalties["wrong_direction_penalty"],

            "time_penalty":
                penalties["time_penalty"]
        }

        # Collision has priority over other rewards.
        if collision:

            components = {
                name: 0.0
                for name in components
            }

            components["collision_penalty"] = (
                self.config.collision_penalty
            )

        total = float(sum(components.values()))

        return {
            "total": total,
            "components": components,
            "raw_progress_delta": raw_progress_delta,
            "progress_delta": progress_delta,
            "speed_ratio": driving["speed_ratio"],
            "front_clearance": driving["front_clearance"],
            "safety_factor": driving["safety_factor"],
            "idle_steps": penalties["idle_steps"]
        }
