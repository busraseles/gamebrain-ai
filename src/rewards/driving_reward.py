
import numpy as np

from src.rewards.reward_config import RewardConfig


class DrivingReward:

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else RewardConfig()
        )

    def normalize_speed(self, speed, max_speed):

        if max_speed <= 0:
            raise ValueError("Maximum speed must be positive.")

        return float(
            np.clip(speed / max_speed, 0.0, 1.0)
        )

    def get_front_clearance(self, lidar_distances):

        distances = np.asarray(
            lidar_distances,
            dtype=np.float64
        )

        if distances.ndim != 1:
            raise ValueError("LiDAR distances must be one-dimensional.")

        if len(distances) != 9:
            raise ValueError("Expected nine LiDAR distances.")

        if not np.all(np.isfinite(distances)):
            raise ValueError("LiDAR distances must be finite.")

        if np.any(distances < 0):
            raise ValueError("LiDAR distances cannot be negative.")

        return float(np.min(distances[3:6]))

    def calculate_safety_factor(self, clearance):

        critical = self.config.critical_clearance

        safe = self.config.safe_clearance

        factor = (
            (clearance - critical)
            / (safe - critical)
        )

        return float(np.clip(factor, 0.0, 1.0))

    def calculate_speed_reward(
        self,
        speed_ratio,
        progress_delta,
        max_step_distance,
        safety_factor
    ):

        if max_step_distance <= 0:
            raise ValueError("Maximum step distance must be positive.")

        if progress_delta <= self.config.progress_epsilon:
            return 0.0

        progress_ratio = float(
            np.clip(
                progress_delta / max_step_distance,
                0.0,
                1.0
            )
        )

        return float(
            self.config.speed_weight
            * speed_ratio
            * progress_ratio
            * safety_factor
        )

    def calculate_safety_penalty(
        self,
        speed_ratio,
        safety_factor
    ):

        risk = 1.0 - safety_factor

        return float(
            -self.config.safety_penalty_weight
            * risk
            * speed_ratio
        )

    def calculate(
        self,
        speed,
        max_speed,
        progress_delta,
        max_step_distance,
        lidar_distances
    ):

        speed_ratio = self.normalize_speed(
            speed,
            max_speed
        )

        clearance = self.get_front_clearance(
            lidar_distances
        )

        safety_factor = self.calculate_safety_factor(
            clearance
        )

        speed_reward = self.calculate_speed_reward(
            speed_ratio,
            progress_delta,
            max_step_distance,
            safety_factor
        )

        safety_penalty = self.calculate_safety_penalty(
            speed_ratio,
            safety_factor
        )

        return {
            "speed_ratio": speed_ratio,
            "front_clearance": clearance,
            "safety_factor": safety_factor,
            "speed_reward": speed_reward,
            "safety_penalty": safety_penalty,
            "total": speed_reward + safety_penalty
        }
