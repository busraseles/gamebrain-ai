
import pytest

from src.rewards import PenaltyReward


@pytest.fixture
def calculator():
    return PenaltyReward()


def test_initial_idle_steps(calculator):
    assert calculator.idle_steps == 0


def test_collision_penalty(calculator):
    assert calculator.calculate_collision_penalty(
        True
    ) == -30.0


def test_no_collision_penalty(calculator):
    assert calculator.calculate_collision_penalty(
        False
    ) == 0.0


def test_time_penalty(calculator):
    assert calculator.calculate_time_penalty() == -0.005


@pytest.mark.parametrize(
    "progress,expected",
    [
        (5, 0.0),
        (0, 0.0),
        (-1, -0.06),
        (-5, -0.30),
        (-10, -0.30)
    ]
)
def test_wrong_direction_penalty(
    calculator,
    progress,
    expected
):
    assert calculator.calculate_wrong_direction_penalty(
        progress,
        5
    ) == pytest.approx(expected)


def test_idle_grace_period(calculator):

    for _ in range(59):

        penalty = calculator.calculate_idle_penalty(0)

        assert penalty == 0.0

    assert calculator.idle_steps == 59


def test_idle_penalty_activation(calculator):

    for _ in range(59):
        calculator.calculate_idle_penalty(0)

    penalty = calculator.calculate_idle_penalty(0)

    assert penalty == -0.05
    assert calculator.idle_steps == 60


def test_idle_counter_decay(calculator):

    for _ in range(59):
        calculator.calculate_idle_penalty(0)

    calculator.calculate_idle_penalty(6)

    assert calculator.idle_steps == 58


def test_idle_counter_never_negative(calculator):

    for _ in range(100):
        calculator.calculate_idle_penalty(100)

    assert calculator.idle_steps == 0


def test_idle_penalty_during_recovery(calculator):

    for _ in range(100):
        calculator.calculate_idle_penalty(0)

    penalty = calculator.calculate_idle_penalty(100)

    assert calculator.idle_steps == 99
    assert penalty == -0.05


def test_idle_reset(calculator):

    for _ in range(100):
        calculator.calculate_idle_penalty(0)

    calculator.reset()

    assert calculator.idle_steps == 0


def test_normal_penalty(calculator):

    result = calculator.calculate(
        speed=200,
        progress_delta=3,
        max_step_distance=5
    )

    assert result["total"] == pytest.approx(-0.005)


def test_combined_collision_penalty(calculator):

    result = calculator.calculate(
        speed=200,
        progress_delta=3,
        max_step_distance=5,
        collision=True
    )

    assert result["total"] == pytest.approx(-30.005)


def test_negative_speed(calculator):

    with pytest.raises(ValueError):

        calculator.calculate(
            speed=-1,
            progress_delta=0,
            max_step_distance=5
        )


def test_invalid_step_distance(calculator):

    with pytest.raises(ValueError):

        calculator.calculate(
            speed=100,
            progress_delta=0,
            max_step_distance=0
        )


def test_nonfinite_input(calculator):

    with pytest.raises(ValueError):

        calculator.calculate(
            speed=float("nan"),
            progress_delta=0,
            max_step_distance=5
        )
