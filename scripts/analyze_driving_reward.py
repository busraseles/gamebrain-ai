
from src.rewards import DrivingReward


def create_lidar_distances(front_clearance):

    distances = [250.0] * 9

    distances[3] = front_clearance
    distances[4] = front_clearance
    distances[5] = front_clearance

    return distances


def main():

    calculator = DrivingReward()

    scenarios = [
        ("SAFE FAST DRIVING", 300, 5, 120),
        ("SAFE SLOW DRIVING", 60, 1, 120),
        ("WRONG DIRECTION", 300, -5, 120),
        ("IDLE VEHICLE", 0, 0, 120),
        ("FAST WITHOUT PROGRESS", 300, 0, 120),
        ("MODERATE RISK", 300, 5, 55),
        ("DANGEROUS FAST DRIVING", 300, 5, 20),
        ("DANGEROUS SLOW DRIVING", 60, 1, 20),
    ]

    print("\nDRIVING REWARD ANALYSIS")
    print("=" * 55)

    for name, speed, progress, clearance in scenarios:

        result = calculator.calculate(
            speed=speed,
            max_speed=300.0,
            progress_delta=progress,
            max_step_distance=5.0,
            lidar_distances=create_lidar_distances(
                clearance
            )
        )

        print(f"\n{name}")
        print("-" * 45)

        for key, value in result.items():
            print(f"{key:<25}: {value:.4f}")


if __name__ == "__main__":
    main()
