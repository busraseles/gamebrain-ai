
import pytest
import pygame

from src.rewards import RewardCalculator
from src.simulation.track import Track


@pytest.fixture
def calculator():
    return RewardCalculator(Track())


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


def test_oscillation_exploit(calculator):

    total = 0.0

    for _ in range(100):

        forward = calculate_step(
            calculator,
            (500, 125),
            (505, 125),
            300
        )

        reverse = calculate_step(
            calculator,
            (505, 125),
            (500, 125),
            300
        )

        total += forward["total"]
        total += reverse["total"]

    assert total == pytest.approx(-6.0)
    assert total <= 0


def test_idle_timer_exploit_reduction(calculator):

    continuous_idle = 0.0

    for _ in range(600):

        result = calculate_step(
            calculator,
            (500, 125),
            (500, 125),
            0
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
                0
            )

            intermittent_idle += result["total"]

        previous = position.copy()

        position.x += 0.1

        result = calculate_step(
            calculator,
            previous,
            position,
            6
        )

        intermittent_idle += result["total"]

    advantage = intermittent_idle - continuous_idle

    assert continuous_idle == pytest.approx(-30.05)

    assert advantage == pytest.approx(
        0.1402,
        abs=0.0001
    )

    assert advantage < 0.2


def test_collision_tradeoff(calculator):

    total = 0.0

    position = pygame.Vector2(500, 125)

    for _ in range(120):

        previous = position.copy()

        position.x += 5

        result = calculate_step(
            calculator,
            previous,
            position,
            300
        )

        total += result["total"]

        if position.x >= 800:
            position.x = 500

    collision = calculate_step(
        calculator,
        position,
        position,
        0,
        collision=True
    )

    total += collision["total"]

    assert total == pytest.approx(-0.6)
    assert total < 0


def test_projection_clipping(calculator):

    clipped_cases = 0

    for x in range(805, 906, 5):

        for y in range(90, 221, 5):

            previous = pygame.Vector2(x, y)

            current = previous + pygame.Vector2(1, 0)

            result = calculate_step(
                calculator,
                previous,
                current,
                60
            )

            raw = abs(result["raw_progress_delta"])

            clipped = abs(result["progress_delta"])

            assert clipped <= 1.0 + 1e-6

            if raw > clipped + 1e-6:
                clipped_cases += 1

    assert clipped_cases > 0
