from src.environment import RacingEnv


def main():

    env = RacingEnv(
        render_mode="human",
        max_steps=3000
    )

    env.action_space.seed(42)

    try:

        for episode in range(5):

            observation, info = env.reset(
                seed=42 + episode
            )

            terminated = False
            truncated = False

            while not (terminated or truncated):

                if env.window_closed:
                    return

                action = env.action_space.sample()

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                if env.window_closed:
                    return

            print(
                f"Episode {episode + 1} | "
                f"Steps: {info['current_step']} | "
                f"Reward: {info['total_reward']} | "
                f"Laps: {info['lap_count']}"
            )

    finally:

        env.close()


if __name__ == "__main__":
    main()
