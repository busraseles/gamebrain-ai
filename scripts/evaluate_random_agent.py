
import json
from pathlib import Path

import numpy as np

from src.environment import RacingEnv
from src.rewards import RewardConfig


def evaluate(episodes=20, seed=42):

    config = RewardConfig()

    env = RacingEnv(
        render_mode=None,
        max_steps=3000,
        reward_config=config
    )

    records = []

    try:

        for episode in range(episodes):

            episode_seed = seed + episode

            env.action_space.seed(episode_seed)

            observation, info = env.reset(
                seed=episode_seed
            )

            terminated = False
            truncated = False

            component_totals = {}

            speeds = []

            while not (terminated or truncated):

                action = env.action_space.sample()

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                speeds.append(info["speed"])

                components = info[
                    "reward_breakdown"
                ]["components"]

                for key, value in components.items():

                    component_totals[key] = (
                        component_totals.get(key, 0.0)
                        + value
                    )

            record = {
                "episode": episode + 1,
                "seed": episode_seed,
                "steps": info["current_step"],
                "reward": info["total_reward"],
                "collision": info["collision"],
                "checkpoints": info["checkpoints_passed"],
                "laps": info["lap_count"],
                "mean_speed": float(np.mean(speeds)),
                "terminated": terminated,
                "truncated": truncated,
                "components": component_totals
            }

            records.append(record)

            print(
                f"Episode {episode + 1:02d} | "
                f"Steps: {record['steps']:4d} | "
                f"Reward: {record['reward']:+8.3f} | "
                f"Collision: {record['collision']} | "
                f"Checkpoints: {record['checkpoints']} | "
                f"Laps: {record['laps']}"
            )

    finally:

        env.close()

    rewards = [r["reward"] for r in records]

    summary = {
        "agent": "random",
        "episodes": episodes,
        "base_seed": seed,
        "max_steps": 3000,
        "reward_config": vars(config).copy(),
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "min_reward": float(np.min(rewards)),
        "max_reward": float(np.max(rewards)),
        "mean_steps": float(np.mean(
            [r["steps"] for r in records]
        )),
        "mean_speed": float(np.mean(
            [r["mean_speed"] for r in records]
        )),
        "collision_rate": sum(
            r["collision"] for r in records
        ) / episodes,
        "lap_completion_rate": sum(
            r["laps"] > 0 for r in records
        ) / episodes,
        "mean_checkpoints": float(np.mean(
            [r["checkpoints"] for r in records]
        ))
    }

    print("\nRANDOM AGENT EVALUATION")
    print("=" * 55)

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key:<25}: {value:.4f}")

        elif key != "reward_config":
            print(f"{key:<25}: {value}")

    output_dir = Path("reports")

    output_dir.mkdir(exist_ok=True)

    output_file = (
        output_dir / "random_agent_baseline.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "summary": summary,
                "episodes": records
            },
            file,
            indent=4
        )

    print(f"\nReport saved: {output_file}")


if __name__ == "__main__":
    evaluate()
