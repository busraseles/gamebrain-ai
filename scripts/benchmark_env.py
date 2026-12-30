import time

from src.environment import RacingEnv


def main():

    env = RacingEnv(
        render_mode=None,
        max_steps=3000
    )

    env.reset(seed=42)
    env.action_space.seed(42)

    total_steps = 10000
    episode_count = 0

    start_time = time.perf_counter()

    try:

        for _ in range(total_steps):

            action = env.action_space.sample()

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            if terminated or truncated:

                episode_count += 1
                env.reset()

        elapsed_time = (
            time.perf_counter() - start_time
        )

        steps_per_second = (
            total_steps / elapsed_time
        )

        print("\nHEADLESS BENCHMARK")
        print("-" * 35)

        print(f"Total steps: {total_steps}")

        print(
            f"Completed episodes: "
            f"{episode_count}"
        )

        print(
            f"Elapsed time: "
            f"{elapsed_time:.2f} seconds"
        )

        print(
            f"Steps per second: "
            f"{steps_per_second:.2f}"
        )

        print(
            f"Speed ratio vs 60 Hz: "
            f"{steps_per_second / 60:.2f}x"
        )

        print(
            f"Estimated 1M steps: "
            f"{1000000 / steps_per_second / 60:.2f} minutes"
        )

    finally:

        env.close()


if __name__ == "__main__":
    main()
