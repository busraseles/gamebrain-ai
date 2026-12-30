
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RewardConfig:

    # Progress and event rewards
    progress_weight: float = 0.20
    checkpoint_reward: float = 10.0
    lap_reward: float = 50.0

    # Driving rewards
    speed_weight: float = 0.05
    safety_penalty_weight: float = 0.10

    safe_clearance: float = 80.0
    critical_clearance: float = 30.0

    progress_epsilon: float = 0.001

    # Penalties
    collision_penalty: float = -30.0

    idle_penalty: float = -0.05
    idle_speed_threshold: float = 5.0
    idle_grace_steps: int = 60

    wrong_direction_weight: float = 0.30

    time_penalty: float = -0.005

    def __post_init__(self):

        for name, value in vars(self).items():

            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        non_negative_fields = (
            "progress_weight",
            "checkpoint_reward",
            "lap_reward",
            "speed_weight",
            "safety_penalty_weight",
            "progress_epsilon",
            "idle_speed_threshold",
            "wrong_direction_weight"
        )

        for name in non_negative_fields:

            if getattr(self, name) < 0:
                raise ValueError(
                    f"{name} must be non-negative."
                )

        non_positive_fields = (
            "collision_penalty",
            "idle_penalty",
            "time_penalty"
        )

        for name in non_positive_fields:

            if getattr(self, name) > 0:
                raise ValueError(
                    f"{name} must be non-positive."
                )

        if not 0 <= self.critical_clearance < self.safe_clearance:
            raise ValueError("Invalid clearance thresholds.")

        if (
            not isinstance(self.idle_grace_steps, int)
            or isinstance(self.idle_grace_steps, bool)
            or self.idle_grace_steps < 1
        ):
            raise ValueError("Invalid idle grace steps.")
