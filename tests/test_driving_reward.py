
import pytest

from src.rewards import DrivingReward


@pytest.fixture
def calculator():
    return DrivingReward()


@pytest.mark.parametrize(
    "speed,expected",
    [
        (0, 0.0),
        (150, 0.5),
        (300, 1.0),
        (400, 1.0)
    ]
)
def test_speed_normalization(
    calculator,
    speed,
    expected
):
    assert calculator.normalize_speed(
        speed,
        300
    ) == pytest.approx(expected)


def test_invalid_max_speed(calculator):

    with pytest.raises(ValueError):
        calculator.normalize_speed(100, 0)


def test_front_clearance(calculator):

    distances = [
        250, 250, 250,
        100, 50, 80,
        250, 250, 250
    ]

    assert calculator.get_front_clearance(
        distances
    ) == 50.0


def test_invalid_lidar_count(calculator):

    with pytest.raises(ValueError):
        calculator.get_front_clearance(
            [100] * 8
        )


def test_negative_lidar_distance(calculator):

    with pytest.raises(ValueError):
        calculator.get_front_clearance(
            [-1] * 9
        )


def test_nonfinite_lidar_distance(calculator):

    with pytest.raises(ValueError):
        calculator.get_front_clearance(
            [float("nan")] * 9
        )


@pytest.mark.parametrize(
    "clearance,expected",
    [
        (20, 0.0),
        (30, 0.0),
        (55, 0.5),
        (80, 1.0),
        (120, 1.0)
    ]
)
def test_safety_factor(
    calculator,
    clearance,
    expected
):
    assert calculator.calculate_safety_factor(
        clearance
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "speed,progress,clearance,expected",
    [
        (300, 5, 120, 0.05),
        (60, 1, 120, 0.002),
        (300, -5, 120, 0.0),
        (0, 0, 120, 0.0),
        (300, 0, 120, 0.0),
        (300, 5, 55, -0.025),
        (300, 5, 20, -0.10),
        (60, 1, 20, -0.02)
    ]
)
def test_driving_scenarios(
    calculator,
    speed,
    progress,
    clearance,
    expected
):

    result = calculator.calculate(
        speed=speed,
        max_speed=300,
        progress_delta=progress,
        max_step_distance=5,
        lidar_distances=[clearance] * 9
    )

    assert result["total"] == pytest.approx(
        expected
    )
