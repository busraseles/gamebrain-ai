import pytest

from src.simulation.car import Car
from src.config import CAR_SPEED, CAR_ROTATION_SPEED


def test_initial_position():
    car = Car(500, 350)

    assert car.position.x == 500
    assert car.position.y == 350


def test_initial_angle():
    car = Car(500, 350)

    assert car.angle == 0


def test_move_forward():
    car = Car(500, 350)

    car.move(1)

    assert car.position.y == pytest.approx(
        350 - CAR_SPEED
    )


def test_move_backward():
    car = Car(500, 350)

    car.move(-1)

    assert car.position.y == pytest.approx(
        350 + CAR_SPEED
    )


def test_rotate_left():
    car = Car(500, 350)

    car.rotate(1)

    assert car.angle == CAR_ROTATION_SPEED


def test_rotate_right():
    car = Car(500, 350)

    car.rotate(-1)

    assert car.angle == 360 - CAR_ROTATION_SPEED


def test_move_after_rotation():
    car = Car(500, 350)
    car.angle = 90

    car.move(1)

    assert car.position.x == pytest.approx(
        500 - CAR_SPEED
    )
    assert car.position.y == pytest.approx(350)


def test_angle_normalization():
    car = Car(500, 350)
    car.angle = 359

    car.rotate(1)

    assert car.angle == (
        359 + CAR_ROTATION_SPEED
    ) % 360
