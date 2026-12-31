
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PPOConfig:

    learning_rate: float = 0.0003

    n_steps: int = 2048

    batch_size: int = 64

    n_epochs: int = 10

    gamma: float = 0.99

    gae_lambda: float = 0.95

    clip_range: float = 0.2

    ent_coef: float = 0.01

    vf_coef: float = 0.5

    max_grad_norm: float = 0.5

    actor_layers: tuple = (64, 64)

    critic_layers: tuple = (64, 64)

    def __post_init__(self):

        for name in (
            "n_steps",
            "batch_size",
            "n_epochs",
        ):
            value = getattr(self, name)

            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if self.batch_size < 2:
            raise ValueError(
                "batch_size must be at least 2."
            )

        for name in (
            "learning_rate",
            "gamma",
            "gae_lambda",
            "clip_range",
            "ent_coef",
            "vf_coef",
            "max_grad_norm",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(
                    f"{name} must be finite."
                )

        if self.learning_rate <= 0:
            raise ValueError("Invalid learning rate.")

        if not 0 < self.gamma <= 1:
            raise ValueError("Invalid gamma.")

        if not 0 <= self.gae_lambda <= 1:
            raise ValueError("Invalid GAE lambda.")

        if not 0 < self.clip_range < 1:
            raise ValueError("Invalid clip range.")

        if self.ent_coef < 0 or self.vf_coef < 0:
            raise ValueError("Invalid loss coefficient.")

        if self.max_grad_norm <= 0:
            raise ValueError("Invalid gradient norm.")

        for layers in (
            self.actor_layers,
            self.critic_layers,
        ):
            if not layers or any(
                type(size) is not int or size <= 0
                for size in layers
            ):
                raise ValueError(
                    "Invalid network architecture."
                )
