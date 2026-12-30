
import pygame

from src.rewards import RewardConfig

from src.environment import RacingEnv


baseline_config = RewardConfig(
    progress_weight=0.0,
    speed_weight=0.0,
    safety_penalty_weight=0.0,
    wrong_direction_weight=0.0,
    idle_penalty=0.0,
    time_penalty=0.0,
    collision_penalty=-20.0
)

def run_scenario(name, action, max_steps, setup=None):
    env = RacingEnv(
        render_mode=None,
        max_steps=max_steps,
        reward_config=baseline_config
    )

    try:
        env.reset(seed=42)

        if setup is not None:
            setup(env)

        rewards = []
        terminated = False
        truncated = False

        while not (terminated or truncated):
            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            rewards.append(reward)

        result = {
            "scenario": name,
            "steps": len(rewards),
            "total_reward": sum(rewards),
            "average_reward": sum(rewards) / len(rewards),
            "nonzero_rewards": sum(r != 0 for r in rewards),
            "checkpoints": info["checkpoints_passed"],
            "laps": info["lap_count"],
            "collision": info["collision"],
            "terminated": terminated,
            "truncated": truncated,
        }

        return result

    finally:
        env.close()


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


def print_result(result):
    print("\n" + "=" * 45)
    print(result["scenario"])
    print("=" * 45)

    print(f"Steps: {result['steps']}")
    print(f"Total reward: {result['total_reward']:.4f}")
    print(f"Average reward: {result['average_reward']:.4f}")
    print(f"Non-zero rewards: {result['nonzero_rewards']}")
    print(f"Checkpoints: {result['checkpoints']}")
    print(f"Laps: {result['laps']}")
    print(f"Collision: {result['collision']}")
    print(f"Terminated: {result['terminated']}")
    print(f"Truncated: {result['truncated']}")


def main():
    scenarios = [
        run_scenario(
            name="IDLE VEHICLE",
            action=0,
            max_steps=100
        ),
        run_scenario(
            name="FORWARD MOVEMENT",
            action=1,
            max_steps=100
        ),
        run_scenario(
            name="WRONG DIRECTION",
            action=1,
            max_steps=100,
            setup=setup_reverse
        ),
        run_scenario(
            name="COLLISION",
            action=0,
            max_steps=1,
            setup=setup_collision
        ),
        run_scenario(
            name="CHECKPOINT PASSED",
            action=1,
            max_steps=1,
            setup=setup_checkpoint
        ),
        run_scenario(
            name="LAP COMPLETED",
            action=1,
            max_steps=1,
            setup=setup_lap
        ),
    ]

    print("\nBASELINE REWARD ANALYSIS")

    for result in scenarios:
        print_result(result)

    print("\nREWARD COMPARISON")
    print("-" * 45)

    for result in scenarios:
        print(
            f"{result['scenario']:<25}"
            f"{result['total_reward']:>10.2f}"
        )


if __name__ == "__main__":
    main()
