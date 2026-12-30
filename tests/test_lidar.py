import pygame
import numpy as np
import pytest

from src.simulation.car import Car
from src.simulation.track import Track
from src.simulation.lidar import LidarSensor


@pytest.fixture
def sensor():
    return LidarSensor()


@pytest.fixture
def track():
    return Track()


@pytest.fixture
def car(track):
    vehicle = Car(*track.start_position)
    vehicle.angle = track.start_angle
    return vehicle


def test_default_ray_count(sensor):
    assert sensor.ray_count == 9


def test_default_fov(sensor):
    assert sensor.fov == 180.0


def test_default_max_range(sensor):
    assert sensor.max_range == 250.0


def test_invalid_ray_count():
    with pytest.raises(ValueError):
        LidarSensor(ray_count=1)


def test_invalid_fov():
    with pytest.raises(ValueError):
        LidarSensor(fov=0)


def test_invalid_max_range():
    with pytest.raises(ValueError):
        LidarSensor(max_range=0)


def test_invalid_step_size():
    with pytest.raises(ValueError):
        LidarSensor(step_size=0)


def test_ray_angles(sensor):
    expected = [
        -90, -67.5, -45, -22.5,
        0,
        22.5, 45, 67.5, 90
    ]

    np.testing.assert_allclose(
        sensor.ray_angles,
        expected
    )


def test_initial_distances(sensor):
    assert np.all(
        sensor.distances == sensor.max_range
    )


def test_forward_direction(sensor):
    direction = sensor.get_ray_direction(0, 0)

    assert direction.x == pytest.approx(0)
    assert direction.y == pytest.approx(-1)


def test_rotated_direction(sensor):
    direction = sensor.get_ray_direction(270, 0)

    assert direction.x == pytest.approx(1)
    assert direction.y == pytest.approx(0)


def test_unit_direction_vectors(sensor):
    directions = sensor.get_ray_directions(45)

    for direction in directions:
        assert direction.length() == pytest.approx(1)


def test_ray_hits_obstacle(sensor):
    mask = pygame.mask.Mask((500, 500))

    mask.draw(
        pygame.mask.Mask((10, 500), fill=True),
        (150, 0)
    )

    origin = pygame.Vector2(100, 100)
    direction = pygame.Vector2(1, 0)

    distance, point = sensor.cast_ray(
        origin,
        direction,
        mask
    )

    assert distance == pytest.approx(50)
    assert point.x == pytest.approx(150)


def test_ray_maximum_range(sensor):
    mask = pygame.mask.Mask((500, 500))

    origin = pygame.Vector2(100, 100)
    direction = pygame.Vector2(1, 0)

    distance, point = sensor.cast_ray(
        origin,
        direction,
        mask
    )

    assert distance == sensor.max_range
    assert point.x == pytest.approx(350)


def test_ray_screen_boundary(sensor):
    mask = pygame.mask.Mask((100, 100))

    origin = pygame.Vector2(50, 50)
    direction = pygame.Vector2(1, 0)

    distance, point = sensor.cast_ray(
        origin,
        direction,
        mask
    )

    assert distance == pytest.approx(50)
    assert point.x == pytest.approx(100)


def test_sensor_update(sensor, car, track):
    distances = sensor.update(car, track)

    assert distances.shape == (9,)
    assert distances.dtype == np.float32

    assert np.all(distances >= 0)
    assert np.all(distances <= sensor.max_range)


def test_start_position_measurements(sensor, car, track):
    distances = sensor.update(car, track)

    expected = [
        66, 72, 92, 170, 250,
        170, 92, 72, 66
    ]

    np.testing.assert_allclose(
        distances,
        expected,
        atol=2
    )


def test_hit_points_and_flags(sensor, car, track):
    sensor.update(car, track)

    assert len(sensor.hit_points) == 9
    assert len(sensor.hit_flags) == 9

    assert sensor.hit_flags == [
        True, True, True, True,
        False,
        True, True, True, True
    ]
