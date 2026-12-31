
import numpy as np
import torch

from src.training import (
    TrainingConfig,
    PPOConfig,
    create_training_env,
    create_ppo_model,
)


def main():

    training_config = TrainingConfig(
        n_envs=1,
        device="cpu"
    )

    ppo_config = PPOConfig()

    env = create_training_env(
        training_config
    )

    try:

        model = create_ppo_model(
            env=env,
            training_config=training_config,
            ppo_config=ppo_config
        )

        print("\nPPO MODEL ARCHITECTURE")
        print("=" * 50)

        print(model.policy)

        total_parameters = sum(
            parameter.numel()
            for parameter in model.policy.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.policy.parameters()
            if parameter.requires_grad
        )

        print("\nMODEL INFORMATION")
        print("=" * 50)

        print(f"Device: {model.device}")
        print(f"Total parameters: {total_parameters}")
        print(f"Trainable parameters: {trainable_parameters}")
        print(f"Observation space: {model.observation_space}")
        print(f"Action space: {model.action_space}")

        observations = env.reset()

        actions, _ = model.predict(
            observations,
            deterministic=True
        )

        print("\nPREDICTION TEST")
        print("=" * 50)

        print(f"Observation: {observations}")
        print(f"Predicted action: {actions}")

        assert actions.shape == (1,)

        assert env.action_space.contains(
            int(actions[0])
        )

        observation_tensor, _ = (
            model.policy.obs_to_tensor(
                observations
            )
        )

        with torch.no_grad():

            distribution = (
                model.policy.get_distribution(
                    observation_tensor
                )
            )

            probabilities = (
                distribution.distribution.probs
                .cpu()
                .numpy()
            )

            values = (
                model.policy.predict_values(
                    observation_tensor
                )
                .cpu()
                .numpy()
            )

        print("\nACTOR OUTPUT")
        print("=" * 50)

        print(f"Action probabilities: {probabilities}")
        print(f"Probability sum: {probabilities.sum():.6f}")

        assert probabilities.shape == (1, 7)
        assert np.all(np.isfinite(probabilities))
        assert np.isclose(probabilities.sum(), 1.0)

        print("\nCRITIC OUTPUT")
        print("=" * 50)

        print(f"Estimated state value: {values}")

        assert values.shape == (1, 1)
        assert np.all(np.isfinite(values))

        observations, rewards, dones, infos = (
            env.step(actions)
        )

        print("\nENVIRONMENT INTEGRATION")
        print("=" * 50)

        print(f"Observation shape: {observations.shape}")
        print(f"Reward: {rewards}")
        print(f"Done: {dones}")

        assert observations.shape == (1, 10)
        assert np.all(np.isfinite(rewards))

        print("\nALL PPO MODEL CHECKS PASSED!")

    finally:

        env.close()


if __name__ == "__main__":
    main()
