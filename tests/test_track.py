import pygame

from src.simulation.car import Car
from src.simulation.track import Track

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    TRACK_WIDTH,
)


def test_track_dimensions():

    track = Track()

    assert track.outer_rect.width > 0
    assert track.outer_rect.height > 0


def test_inner_track_dimensions():

    track = Track()

    assert track.inner_rect.width == (
        track.outer_rect.width - 2 * TRACK_WIDTH
    )

    assert track.inner_rect.height == (
        track.outer_rect.height - 2 * TRACK_WIDTH
    )


def test_track_center_alignment():

    track = Track()

    assert track.outer_rect.center == (
        track.inner_rect.center
    )


def test_collision_mask_dimensions():

    track = Track()

    assert track.collision_mask.get_size() == (
        SCREEN_WIDTH,
        SCREEN_HEIGHT
    )


def test_start_position_is_safe():

    track = Track()

    car = Car(*track.start_position)
    car.angle = track.start_angle

    assert track.check_collision(car) is False


def test_outer_grass_collision():

    track = Track()
    car = Car(20, 20)

    assert track.check_collision(car) is True


def test_inner_grass_collision():

    track = Track()

    car = Car(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT // 2
    )

    assert track.check_collision(car) is True


def test_screen_boundary_collision():

    track = Track()
    car = Car(-100, -100)

    assert track.check_collision(car) is True


def test_rotated_car_on_road():

    track = Track()

    car = Car(*track.start_position)
    car.angle = 45

    assert track.check_collision(car) is False


def test_partial_collision():

    track = Track()

    car = Car(
        track.outer_rect.centerx,
        track.outer_rect.top + 5
    )

    assert track.check_collision(car) is True
