import numpy as np
import pytest

from src.simulation.car import Car
from src.simulation.track import Track
from src.simulation.lidar import LidarSensor
from src.simulation.observation import ObservationBuilder


@pytest.fixture
def track():
    return Track()


@pytest.fixture
def car(track):
    vehicle = Car(*track.start_position)
    vehicle.angle = track.start_angle
    return vehicle


@pytest.fixture
def builder():
    return ObservationBuilder(LidarSensor())


def test_observation_size(builder):
    assert builder.observation_size == 10


def test_dynamic_observation_size():
    lidar = LidarSensor(ray_count=17)
    builder = ObservationBuilder(lidar)

    assert builder.observation_size == 18


def test_distance_normalization(builder):
    builder.lidar.distances[:] = 125

    normalized = builder.normalize_distances()

    np.testing.assert_allclose(
        normalized,
        0.5
    )


def test_distance_normalization_limits(builder):
    builder.lidar.distances[0] = -10
    builder.lidar.distances[1] = 300

    normalized = builder.normalize_distances()

    assert normalized[0] == 0.0
    assert normalized[1] == 1.0


def test_zero_speed(builder, car):
    car.speed = 0

    assert builder.normalize_speed(car) == 0.0


def test_half_speed(builder, car):
    car.speed = car.max_speed / 2

    assert builder.normalize_speed(car) == 0.5


def test_maximum_speed(builder, car):
    car.speed = car.max_speed

    assert builder.normalize_speed(car) == 1.0


def test_speed_clipping(builder, car):
    car.speed = car.max_speed * 2

    assert builder.normalize_speed(car) == 1.0

    car.speed = -50

    assert builder.normalize_speed(car) == 0.0


def test_observation_shape(builder, car, track):
    observation = builder.build(car, track)

    assert observation.shape == (10,)


def test_observation_dtype(builder, car, track):
    observation = builder.build(car, track)

    assert observation.dtype == np.float32


def test_observation_range(builder, car, track):
    observation = builder.build(car, track)

    assert np.all(observation >= 0.0)
    assert np.all(observation <= 1.0)
    assert np.all(np.isfinite(observation))


def test_observation_feature_order(builder, car, track):
    car.speed = 150

    observation = builder.build(car, track)

    expected = np.array([
        0.264,
        0.288,
        0.368,
        0.680,
        1.000,
        0.680,
        0.368,
        0.288,
        0.264,
        0.500
    ], dtype=np.float32)

    np.testing.assert_allclose(
        observation,
        expected,
        atol=0.008
    )
