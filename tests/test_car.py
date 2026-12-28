import pytest
import pygame

from src.simulation.car import Car

from src.config import (
    CAR_MAX_SPEED,
    CAR_ACCELERATION,
    CAR_BRAKE_FORCE,
    CAR_FRICTION,
    CAR_STEERING_SPEED,
)


def test_initial_position():

    car = Car(500, 350)

    assert car.position.x == 500
    assert car.position.y == 350


def test_initial_speed():

    car = Car(500, 350)

    assert car.speed == 0


def test_initial_angle():

    car = Car(500, 350)

    assert car.angle == 0


def test_acceleration():

    car = Car(500, 350)

    car.accelerate(0.5)

    assert car.speed == pytest.approx(
        CAR_ACCELERATION * 0.5
    )


def test_maximum_speed():

    car = Car(500, 350)

    car.accelerate(100)

    assert car.speed == CAR_MAX_SPEED


def test_braking():

    car = Car(500, 350)
    car.speed = 200

    car.brake(0.2)

    assert car.speed == pytest.approx(
        200 - CAR_BRAKE_FORCE * 0.2
    )


def test_braking_cannot_produce_negative_speed():

    car = Car(500, 350)
    car.speed = 10

    car.brake(1)

    assert car.speed == 0


def test_friction():

    car = Car(500, 350)
    car.speed = 200

    car.apply_friction(0.5)

    assert car.speed == pytest.approx(
        200 - CAR_FRICTION * 0.5
    )


def test_friction_cannot_produce_negative_speed():

    car = Car(500, 350)
    car.speed = 10

    car.apply_friction(1)

    assert car.speed == 0


def test_steering_while_stationary():

    car = Car(500, 350)

    car.steer(1, 1)

    assert car.angle == 0


def test_steering_left():

    car = Car(500, 350)
    car.speed = CAR_MAX_SPEED

    car.steer(1, 0.5)

    assert car.angle == pytest.approx(
        CAR_STEERING_SPEED * 0.5
    )


def test_steering_right():

    car = Car(500, 350)
    car.speed = CAR_MAX_SPEED

    car.steer(-1, 0.5)

    assert car.angle == pytest.approx(
        360 - CAR_STEERING_SPEED * 0.5
    )


def test_angle_normalization():

    car = Car(500, 350)
    car.speed = CAR_MAX_SPEED
    car.angle = 350

    car.steer(1, 1)

    assert car.angle == pytest.approx(
        (350 + CAR_STEERING_SPEED) % 360
    )


def test_forward_movement():

    car = Car(500, 350)
    car.speed = 100

    car.move(0.5)

    assert car.position.x == pytest.approx(500)
    assert car.position.y == pytest.approx(300)


def test_movement_after_rotation():

    car = Car(500, 350)
    car.speed = 100
    car.angle = 90

    car.move(0.5)

    assert car.position.x == pytest.approx(450)
    assert car.position.y == pytest.approx(350)


def test_delta_time_consistency():

    car1 = Car(500, 350)
    car2 = Car(500, 350)

    car1.speed = 100
    car2.speed = 100

    for _ in range(30):
        car1.move(1 / 30)

    for _ in range(60):
        car2.move(1 / 60)

    assert car1.position.x == pytest.approx(
        car2.position.x
    )

    assert car1.position.y == pytest.approx(
        car2.position.y
    )


def test_reset():

    car = Car(500, 350)

    car.speed = 200
    car.angle = 180

    car.reset((100, 200), 270)

    assert car.position == pygame.Vector2(100, 200)
    assert car.angle == 270
    assert car.speed == 0


def test_collision_data():

    car = Car(500, 350)

    mask, rect = car.get_collision_data()

    assert mask.count() > 0
    assert mask.get_size() == rect.size
    assert rect.center == (500, 350)


def test_braking_has_priority():

    car = Car(500, 350)
    car.speed = 200

    car.update(
        throttle=True,
        braking=True,
        steering=0,
        dt=0.2
    )

    assert car.speed == pytest.approx(
        200 - CAR_BRAKE_FORCE * 0.2
    )
