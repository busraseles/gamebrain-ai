
import numpy as np
import torch

from src.training import (
    TrainingConfig,
    TrainingPaths,
    create_training_env,
    create_evaluation_env,
)


def main():

    config = TrainingConfig(
        n_envs=4
    )

    paths = TrainingPaths(
        experiment_name=config.experiment_name
    )

    paths.create_directories()

    print("\nTRAINING CONFIGURATION")
    print("=" * 50)

    for name, value in vars(config).items():
        print(f"{name}: {value}")

    print("\nHARDWARE")
    print("=" * 50)

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    print("\nTRAINING PATHS")
    print("=" * 50)

    print(f"Models: {paths.models_dir}")
    print(f"Logs: {paths.logs_dir}")
    print(f"Checkpoints: {paths.checkpoints_dir}")
    print(f"Reports: {paths.reports_dir}")

    env = create_training_env(config)

    try:

        observations = env.reset()

        print("\nVECTORIZED ENVIRONMENT")
        print("=" * 50)

        print(f"Number of environments: {env.num_envs}")
        print(f"Observation space: {env.observation_space}")
        print(f"Action space: {env.action_space}")
        print(f"Observation shape: {observations.shape}")

        assert env.num_envs == 4
        assert observations.shape == (4, 10)

        actions = np.array(
            [0, 1, 2, 5],
            dtype=np.int64
        )

        observations, rewards, dones, infos = env.step(
            actions
        )

        print("\nSTEP TEST")
        print("=" * 50)

        print(f"Actions: {actions}")
        print(f"Observation shape: {observations.shape}")
        print(f"Rewards: {rewards}")
        print(f"Done flags: {dones}")

        assert observations.shape == (4, 10)
        assert rewards.shape == (4,)
        assert dones.shape == (4,)
        assert np.all(np.isfinite(rewards))

    finally:

        env.close()

    eval_env = create_evaluation_env(config)

    try:

        observations = eval_env.reset()

        print("\nEVALUATION ENVIRONMENT")
        print("=" * 50)

        print(f"Number of environments: {eval_env.num_envs}")
        print(f"Observation shape: {observations.shape}")

        assert eval_env.num_envs == 1
        assert observations.shape == (1, 10)

    finally:

        eval_env.close()

    print("\nALL TRAINING SETUP CHECKS PASSED!")


if __name__ == "__main__":
    main()
