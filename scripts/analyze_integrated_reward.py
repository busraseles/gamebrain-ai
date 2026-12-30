
import pygame

from src.environment import RacingEnv


def setup_reverse(env):

    env.car.angle = 90


def setup_collision(env):

    env.car.position = pygame.Vector2(10, 10)


def setup_checkpoint(env):

    env.car.position = pygame.Vector2(875, 348)

    env.car.angle = 180

    env.car.speed = 180.0


def setup_lap(env):

    env.checkpoints.next_checkpoint = 3
    env.checkpoints.total_passed = 3

    env.car.position = pygame.Vector2(498, 125)

    env.car.angle = 270

    env.car.speed = 180.0


def run_scenario(name, action, max_steps, setup=None):

    env = RacingEnv(
        render_mode=None,
        max_steps=max_steps
    )

    try:

        env.reset(seed=42)

        if setup is not None:
            setup(env)

        terminated = False
        truncated = False

        component_totals = {}

        nonzero_rewards = 0

        while not (terminated or truncated):

            (
                observation,
                reward,
                terminated,
                truncated,
                info
            ) = env.step(action)

            if reward != 0:
                nonzero_rewards += 1

            breakdown = info["reward_breakdown"]

            for key, value in breakdown["components"].items():

                component_totals[key] = (
                    component_totals.get(key, 0.0)
                    + value
                )

        print(f"\n{name}")
        print("=" * 50)

        print(f"Steps: {info['current_step']}")

        print(
            f"Total reward: "
            f"{info['total_reward']:.4f}"
        )

        print(f"Non-zero rewards: {nonzero_rewards}")

        print(f"Collision: {info['collision']}")

        print(f"Checkpoints: {info['checkpoints_passed']}")

        print(f"Laps: {info['lap_count']}")

        print("\nREWARD BREAKDOWN")

        for key, value in component_totals.items():

            print(f"{key:<30}: {value:+.4f}")

        assert abs(
            sum(component_totals.values())
            - info["total_reward"]
        ) < 1e-6

        return info["total_reward"]

    finally:

        env.close()


def main():

    print("\nINTEGRATED REWARD ANALYSIS")

    scenarios = [
        ("IDLE VEHICLE", 0, 100, None),
        ("FORWARD MOVEMENT", 1, 100, None),
        ("WRONG DIRECTION", 1, 100, setup_reverse),
        ("COLLISION", 0, 1, setup_collision),
        ("CHECKPOINT PASSED", 1, 1, setup_checkpoint),
        ("LAP COMPLETED", 1, 1, setup_lap)
    ]

    results = []

    for name, action, steps, setup in scenarios:

        total = run_scenario(
            name,
            action,
            steps,
            setup
        )

        results.append((name, total))

    print("\nFINAL COMPARISON")
    print("=" * 50)

    for name, total in results:

        print(f"{name:<30}: {total:+.4f}")


if __name__ == "__main__":
    main()
