
import pytest

from src.rewards import RewardCalculator, RewardConfig
from src.simulation.track import Track


@pytest.fixture
def calculator():
    return RewardCalculator(Track())


def calculate(calculator, **kwargs):

    parameters = {
        "previous_position": (500, 125),
        "current_position": (505, 125),
        "speed": 300.0,
        "max_speed": 300.0,
        "dt": 1.0 / 60.0,
        "lidar_distances": [120.0] * 9
    }

    parameters.update(kwargs)

    return calculator.calculate(**parameters)


def test_default_configuration(calculator):

    assert calculator.config.progress_weight == 0.20
    assert calculator.config.collision_penalty == -30.0
    assert calculator.config.wrong_direction_weight == 0.30


def test_shared_configuration(calculator):

    assert calculator.driving_reward.config is calculator.config

    assert calculator.penalty_reward.config is calculator.config


def test_forward_reward(calculator):

    result = calculate(calculator)

    assert result["total"] == pytest.approx(0.245)


def test_reverse_reward(calculator):

    result = calculate(
        calculator,
        previous_position=(505, 125),
        current_position=(500, 125)
    )

    assert result["total"] == pytest.approx(-0.305)


def test_idle_reward(calculator):

    result = calculate(
        calculator,
        current_position=(500, 125),
        speed=0.0
    )

    assert result["total"] == pytest.approx(-0.005)


def test_checkpoint_bonus(calculator):

    result = calculate(
        calculator,
        checkpoint_passed=True
    )

    assert result["total"] == pytest.approx(10.245)


def test_lap_bonus(calculator):

    result = calculate(
        calculator,
        checkpoint_passed=True,
        lap_completed=True
    )

    assert result["total"] == pytest.approx(60.245)


def test_collision_override(calculator):

    result = calculate(
        calculator,
        checkpoint_passed=True,
        lap_completed=True,
        collision=True
    )

    assert result["total"] == -30.0


def test_collision_component_override(calculator):

    result = calculate(
        calculator,
        collision=True
    )

    components = result["components"]

    for name, value in components.items():

        if name == "collision_penalty":
            assert value == -30.0

        else:
            assert value == 0.0


def test_reward_breakdown_consistency(calculator):

    result = calculate(calculator)

    assert result["total"] == pytest.approx(
        sum(result["components"].values())
    )


def test_component_count(calculator):

    result = calculate(calculator)

    assert len(result["components"]) == 9


def test_progress_physical_limit(calculator):

    result = calculate(
        calculator,
        current_position=(550, 125)
    )

    assert abs(result["progress_delta"]) <= 5.0


def test_progress_displacement_limit(calculator):

    result = calculate(
        calculator,
        current_position=(501, 125)
    )

    assert abs(result["progress_delta"]) <= 1.0


def test_calculator_reset(calculator):

    for _ in range(100):

        calculate(
            calculator,
            current_position=(500, 125),
            speed=0.0
        )

    calculator.reset()

    assert calculator.penalty_reward.idle_steps == 0


def test_custom_configuration():

    calculator = RewardCalculator(
        Track(),
        RewardConfig(collision_penalty=-50)
    )

    result = calculate(
        calculator,
        collision=True
    )

    assert result["total"] == -50.0


@pytest.mark.parametrize(
    "parameters",
    [
        {"dt": 0},
        {"dt": -1},
        {"max_speed": 0},
        {"speed": -1},
        {"speed": float("nan")}
    ]
)
def test_invalid_inputs(calculator, parameters):

    with pytest.raises(ValueError):
        calculate(calculator, **parameters)


@pytest.mark.parametrize(
    "parameters",
    [
        {"progress_weight": -1},
        {"speed_weight": -1},
        {"checkpoint_reward": -1},
        {"lap_reward": -1},
        {"collision_penalty": 1},
        {"idle_penalty": 1},
        {"time_penalty": 1},
        {"wrong_direction_weight": -1},
        {"safe_clearance": 20},
        {"idle_grace_steps": 0},
        {"idle_grace_steps": 1.5},
        {"idle_grace_steps": True},
        {"progress_weight": float("nan")}
    ]
)
def test_invalid_configuration(parameters):

    with pytest.raises(ValueError):
        RewardConfig(**parameters)
