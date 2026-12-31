
from stable_baselines3.common.monitor import Monitor

from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment import RacingEnv

from src.training.training_config import TrainingConfig


def make_env(config, rank=0):

    def _init():

        env = RacingEnv(
            render_mode=None,
            max_steps=config.max_episode_steps
        )

        env.action_space.seed(
            config.seed + rank
        )

        env = Monitor(env)

        return env

    return _init


def create_training_env(config=None):

    if config is None:
        config = TrainingConfig()

    env_functions = [
        make_env(config, rank=i)
        for i in range(config.n_envs)
    ]

    vec_env = DummyVecEnv(env_functions)

    vec_env.seed(config.seed)

    return vec_env


def create_evaluation_env(config=None):

    if config is None:
        config = TrainingConfig()

    eval_env = DummyVecEnv([
        make_env(config, rank=10_000)
    ])

    eval_env.seed(config.seed + 10_000)

    return eval_env
