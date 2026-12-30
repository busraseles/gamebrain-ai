from src.environment import RacingEnv


def main():

    env = RacingEnv(max_steps=1000)

    episode_count = 5

    env.action_space.seed(42)

    for episode in range(episode_count):

        observation, info = env.reset(
            seed=42 + episode
        )

        terminated = False
        truncated = False

        while not (terminated or truncated):

            action = env.action_space.sample()

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

        print(f"\nEpisode: {episode + 1}")
        print(f"Steps: {info['current_step']}")
        print(f"Total Reward: {info['total_reward']}")
        print(f"Checkpoints: {info['checkpoints_passed']}")
        print(f"Laps: {info['lap_count']}")
        print(f"Collision: {info['collision']}")
        print(f"Terminated: {terminated}")
        print(f"Truncated: {truncated}")

    env.close()


if __name__ == "__main__":
    main()
