
import math

from src.rewards.reward_config import RewardConfig


class PenaltyReward:

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else RewardConfig()
        )

        self.idle_steps = 0

    def reset(self):

        self.idle_steps = 0

    def calculate_collision_penalty(self, collision):

        if collision:
            return self.config.collision_penalty

        return 0.0

    def calculate_idle_penalty(self, speed):

     if speed <= self.config.idle_speed_threshold:

        self.idle_steps += 1

     else:

        self.idle_steps = max(
            0,
            self.idle_steps - 1
        )

     if self.idle_steps >= self.config.idle_grace_steps:

        return self.config.idle_penalty

     return 0.0

    def calculate_wrong_direction_penalty(
        self,
        progress_delta,
        max_step_distance
    ):

        if max_step_distance <= 0:
            raise ValueError(
                "Maximum step distance must be positive."
            )

        if progress_delta >= -self.config.progress_epsilon:
            return 0.0

        reverse_ratio = min(
            abs(progress_delta) / max_step_distance,
            1.0
        )

        return (
            -self.config.wrong_direction_weight
            * reverse_ratio
        )

    def calculate_time_penalty(self):

        return self.config.time_penalty

    def calculate(
        self,
        speed,
        progress_delta,
        max_step_distance,
        collision=False
    ):

        if not all(
            math.isfinite(value)
            for value in (
                speed,
                progress_delta,
                max_step_distance
            )
        ):
            raise ValueError("Inputs must be finite.")

        if speed < 0:
            raise ValueError("Speed cannot be negative.")

        if max_step_distance <= 0:
            raise ValueError(
                "Maximum step distance must be positive."
            )

        collision_penalty = (
            self.calculate_collision_penalty(collision)
        )

        idle_penalty = (
            self.calculate_idle_penalty(speed)
        )

        wrong_direction_penalty = (
            self.calculate_wrong_direction_penalty(
                progress_delta,
                max_step_distance
            )
        )

        time_penalty = self.calculate_time_penalty()

        total = (
            collision_penalty
            + idle_penalty
            + wrong_direction_penalty
            + time_penalty
        )

        return {
            "collision_penalty": collision_penalty,
            "idle_penalty": idle_penalty,
            "wrong_direction_penalty": wrong_direction_penalty,
            "time_penalty": time_penalty,
            "idle_steps": self.idle_steps,
            "total": total
        }
