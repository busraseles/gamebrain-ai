
from src.simulation.track import Track
from src.rewards import RewardConfig, RewardCalculator

from scripts.analyze_reward_hacking import (
    analyze_oscillation,
    analyze_idle_timer,
    analyze_collision_tradeoff
)


def main():

    track = Track()

    configurations = {
        "V1 WEIGHTS": RewardConfig(
            wrong_direction_weight=0.20,
            collision_penalty=-20.0
        ),

        "V2 WEIGHTS": RewardConfig(
            wrong_direction_weight=0.30,
            collision_penalty=-30.0
        )
    }

    for name, config in configurations.items():

        print("\n" + "#" * 55)
        print(name)
        print("#" * 55)

        calculator = RewardCalculator(
            track,
            config
        )

        analyze_oscillation(calculator)

        analyze_idle_timer(calculator)

        analyze_collision_tradeoff(calculator)


if __name__ == "__main__":
    main()
