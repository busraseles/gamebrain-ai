
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:

    experiment_name: str = "ppo_racing_v1"

    seed: int = 42

    total_timesteps: int = 100_000

    n_envs: int = 1

    max_episode_steps: int = 3000

    device: str = "cpu"

    checkpoint_freq: int = 25_000

    eval_freq: int = 10_000

    n_eval_episodes: int = 10

    def __post_init__(self):

        positive_fields = (
            "total_timesteps",
            "n_envs",
            "max_episode_steps",
            "checkpoint_freq",
            "eval_freq",
            "n_eval_episodes",
        )

        for field_name in positive_fields:

            value = getattr(self, field_name)

            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"{field_name} must be a positive integer."
                )

        if (
            not isinstance(self.seed, int)
            or isinstance(self.seed, bool)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("Invalid seed.")

        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("Invalid training device.")

        if (
            not self.experiment_name
            or not all(
                char.isascii()
                and (char.isalnum() or char in "_-")
                for char in self.experiment_name
            )
        ):
            raise ValueError("Invalid experiment name.")
