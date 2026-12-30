
from src.rewards import PenaltyReward


def print_result(name, result):

    print(f"\n{name}")
    print("-" * 45)

    for key, value in result.items():

        if key == "idle_steps":
            print(f"{key:<30}: {value}")

        else:
            print(f"{key:<30}: {value:.4f}")


def main():

    calculator = PenaltyReward()

    scenarios = [
        ("NORMAL DRIVING", 200, 3, False),
        ("COLLISION", 200, 3, True),
        ("WRONG DIRECTION SLOW", 60, -1, False),
        ("WRONG DIRECTION FAST", 300, -5, False),
        ("ZERO PROGRESS", 100, 0, False),
    ]

    print("\nPENALTY REWARD ANALYSIS")
    print("=" * 55)

    for name, speed, progress, collision in scenarios:

        calculator.reset()

        result = calculator.calculate(
            speed=speed,
            progress_delta=progress,
            max_step_distance=5.0,
            collision=collision
        )

        print_result(name, result)

    print("\nIDLE PENALTY ANALYSIS")
    print("=" * 55)

    calculator.reset()

    for step in range(1, 101):

        result = calculator.calculate(
            speed=0.0,
            progress_delta=0.0,
            max_step_distance=5.0
        )

        if step in [1, 30, 59, 60, 61, 100]:

            print_result(
                f"IDLE STEP {step}",
                result
            )

    result = calculator.calculate(
        speed=30.0,
        progress_delta=0.5,
        max_step_distance=5.0
    )

    print_result("MOVEMENT RESUMED", result)

    result = calculator.calculate(
        speed=0.0,
        progress_delta=0.0,
        max_step_distance=5.0
    )

    print_result("IDLE AGAIN", result)

    calculator.reset()

    result = calculator.calculate(
        speed=0.0,
        progress_delta=0.0,
        max_step_distance=5.0
    )

    print_result("NEW EPISODE AFTER RESET", result)


if __name__ == "__main__":
    main()
