
import pygame

from src.environment import RacingEnv
from src.rewards import RewardCalculator, RewardConfig


def print_header(title):

    print(f"\n{title}")
    print("=" * 55)


def calculate_step(
    calculator,
    previous,
    current,
    speed,
    collision=False
):

    return calculator.calculate(
        previous_position=previous,
        current_position=current,
        speed=speed,
        max_speed=300.0,
        dt=1.0 / 60.0,
        lidar_distances=[120.0] * 9,
        collision=collision
    )


def analyze_oscillation(calculator):

    print_header("OSCILLATION EXPLOIT")

    calculator.reset()

    total = 0.0

    cycles = 100

    for _ in range(cycles):

        forward = calculate_step(
            calculator,
            (500, 125),
            (505, 125),
            300.0
        )

        reverse = calculate_step(
            calculator,
            (505, 125),
            (500, 125),
            300.0
        )

        total += forward["total"]
        total += reverse["total"]

    print(f"Cycles: {cycles}")
    print("Net displacement: 0 pixels")
    print(f"Forward reward: {forward['total']:.4f}")
    print(f"Reverse reward: {reverse['total']:.4f}")
    print(f"Total reward: {total:.4f}")

    if total > 0:
        print("RESULT: POTENTIAL EXPLOIT")
    else:
        print("RESULT: NO POSITIVE REWARD")


def analyze_idle_timer(calculator):

    print_header("IDLE TIMER EXPLOIT")

    calculator.reset()

    continuous_idle = 0.0

    for _ in range(600):

        result = calculate_step(
            calculator,
            (500, 125),
            (500, 125),
            0.0
        )

        continuous_idle += result["total"]

    calculator.reset()

    intermittent_idle = 0.0

    position = pygame.Vector2(500, 125)

    for _ in range(10):

        for _ in range(59):

            result = calculate_step(
                calculator,
                position,
                position,
                0.0
            )

            intermittent_idle += result["total"]

        previous = position.copy()

        position.x += 6.0 / 60.0

        result = calculate_step(
            calculator,
            previous,
            position,
            6.0
        )

        intermittent_idle += result["total"]

    print("Total steps: 600")

    print(
        f"Continuous idle reward: "
        f"{continuous_idle:.4f}"
    )

    print(
        f"Intermittent idle reward: "
        f"{intermittent_idle:.4f}"
    )

    print(
        f"Reward advantage: "
        f"{intermittent_idle - continuous_idle:.4f}"
    )

    if intermittent_idle > continuous_idle:
        print("RESULT: IDLE TIMER CAN BE EXPLOITED")


def analyze_collision_tradeoff(calculator):

    print_header("COLLISION TRADE-OFF")

    calculator.reset()

    position = pygame.Vector2(500, 125)

    total = 0.0

    # Controlled reward sequence, not a physical race.
    for _ in range(120):

        previous = position.copy()

        position.x += 5.0

        result = calculate_step(
            calculator,
            previous,
            position,
            300.0
        )

        total += result["total"]

        # Keep synthetic samples on the straight.
        if position.x >= 800:
            position.x = 500

    before_collision = total

    result = calculate_step(
        calculator,
        position,
        position,
        0.0,
        collision=True
    )

    total += result["total"]

    print(
        f"Reward before collision: "
        f"{before_collision:.4f}"
    )

    print(
        f"Collision reward: "
        f"{result['total']:.4f}"
    )

    print(f"Final reward: {total:.4f}")

    if total > 0:
        print("RESULT: POSITIVE RETURN DESPITE COLLISION")


def analyze_projection(calculator):

    print_header("PROJECTION CLIPPING")

    tracker = calculator.progress_tracker

    largest_raw_delta = 0.0
    largest_clipped_delta = 0.0

    clipped_cases = 0

    # Sample positions near the upper-right corner.
    for x in range(805, 906, 5):

        for y in range(90, 221, 5):

            previous = pygame.Vector2(x, y)

            current = previous + pygame.Vector2(1, 0)

            result = calculate_step(
                calculator,
                previous,
                current,
                60.0
            )

            raw = abs(result["raw_progress_delta"])

            clipped = abs(result["progress_delta"])

            largest_raw_delta = max(
                largest_raw_delta,
                raw
            )

            largest_clipped_delta = max(
                largest_clipped_delta,
                clipped
            )

            if raw > clipped + 1e-6:
                clipped_cases += 1

            assert clipped <= 1.0 + 1e-6

    print(
        f"Largest raw progress: "
        f"{largest_raw_delta:.4f}"
    )

    print(
        f"Largest clipped progress: "
        f"{largest_clipped_delta:.4f}"
    )

    print(f"Clipped cases: {clipped_cases}")

    print("RESULT: PHYSICAL DISTANCE LIMIT VERIFIED")


def main():

    env = RacingEnv()

    try:

        calculator = RewardCalculator(
            env.track,
            RewardConfig()
        )

        analyze_oscillation(calculator)

        analyze_idle_timer(calculator)

        analyze_collision_tradeoff(calculator)

        analyze_projection(calculator)

    finally:

        env.close()


if __name__ == "__main__":
    main()
