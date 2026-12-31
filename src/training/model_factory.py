
import torch
from torch import nn

from stable_baselines3 import PPO

from src.training.training_config import TrainingConfig
from src.training.ppo_config import PPOConfig


def create_ppo_model(
    env,
    training_config=None,
    ppo_config=None,
    tensorboard_log=None
):

    if training_config is None:
        training_config = TrainingConfig()

    if ppo_config is None:
        ppo_config = PPOConfig()

    if (
        training_config.device == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA requested but unavailable."
        )

    if env.num_envs != training_config.n_envs:
        raise ValueError(
            "Environment count does not match config."
        )

    buffer_size = (
        ppo_config.n_steps * env.num_envs
    )

    if buffer_size < 2:
        raise ValueError(
            "Rollout buffer must contain at least 2 samples."
        )

    if buffer_size % ppo_config.batch_size != 0:
        raise ValueError(
            "Batch size must divide rollout buffer size."
        )

    policy_kwargs = {
        "activation_fn": nn.Tanh,

        "net_arch": {
            "pi": list(ppo_config.actor_layers),
            "vf": list(ppo_config.critic_layers),
        },
    }

    model = PPO(
        policy="MlpPolicy",

        env=env,

        learning_rate=ppo_config.learning_rate,

        n_steps=ppo_config.n_steps,

        batch_size=ppo_config.batch_size,

        n_epochs=ppo_config.n_epochs,

        gamma=ppo_config.gamma,

        gae_lambda=ppo_config.gae_lambda,

        clip_range=ppo_config.clip_range,

        ent_coef=ppo_config.ent_coef,

        vf_coef=ppo_config.vf_coef,

        max_grad_norm=ppo_config.max_grad_norm,

        policy_kwargs=policy_kwargs,

        tensorboard_log=(
            str(tensorboard_log)
            if tensorboard_log is not None
            else None
        ),

        seed=training_config.seed,

        device=training_config.device,

        verbose=1
    )

    return model
