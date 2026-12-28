import pytest
import pygame

from src.simulation.car import Car
from src.simulation.track import Track
from src.simulation.checkpoint import CheckpointManager


@pytest.fixture
def simulation():

    track = Track()
    car = Car(*track.start_position)
    manager = CheckpointManager(track)

    return car, manager


def cross_checkpoint(
    car,
    manager,
    index,
    reverse=False
):

    center = pygame.Vector2(
        manager.checkpoints[index].center
    )

    direction = manager.directions[index]

    if reverse:
        direction = -direction

    previous_position = center - direction * 20

    car.position = center + direction * 20

    return manager.update(
        previous_position,
        car
    )


def test_initial_checkpoint(simulation):

    car, manager = simulation

    assert manager.next_checkpoint == 0


def test_initial_lap_count(simulation):

    car, manager = simulation

    assert manager.lap_count == 0


def test_checkpoint_count(simulation):

    car, manager = simulation

    assert len(manager.checkpoints) == 4


def test_valid_checkpoint_crossing(simulation):

    car, manager = simulation

    result = cross_checkpoint(
        car, manager, 0
    )

    assert result is True
    assert manager.next_checkpoint == 1
    assert manager.total_passed == 1


def test_wrong_checkpoint_order(simulation):

    car, manager = simulation

    result = cross_checkpoint(
        car, manager, 1
    )

    assert result is False
    assert manager.next_checkpoint == 0


def test_reverse_crossing(simulation):

    car, manager = simulation

    result = cross_checkpoint(
        car, manager, 0, reverse=True
    )

    assert result is False
    assert manager.next_checkpoint == 0


def test_crossing_outside_checkpoint(simulation):

    car, manager = simulation

    center = pygame.Vector2(
        manager.checkpoints[0].center
    )

    previous_position = center + pygame.Vector2(
        -200, -20
    )

    car.position = center + pygame.Vector2(
        -200, 20
    )

    assert manager.update(
        previous_position,
        car
    ) is False


def test_repeated_checkpoint(simulation):

    car, manager = simulation

    assert cross_checkpoint(
        car, manager, 0
    ) is True

    assert cross_checkpoint(
        car, manager, 0
    ) is False

    assert manager.total_passed == 1


def test_complete_lap(simulation):

    car, manager = simulation

    for index in range(4):

        assert cross_checkpoint(
            car, manager, index
        ) is True

    assert manager.lap_count == 1
    assert manager.next_checkpoint == 0
    assert manager.total_passed == 4


def test_multiple_laps(simulation):

    car, manager = simulation

    for _ in range(3):

        for index in range(4):

            assert cross_checkpoint(
                car, manager, index
            ) is True

    assert manager.lap_count == 3
    assert manager.total_passed == 12


def test_finish_without_checkpoints(simulation):

    car, manager = simulation

    result = cross_checkpoint(
        car, manager, 3
    )

    assert result is False
    assert manager.lap_count == 0


def test_reset_progress(simulation):

    car, manager = simulation

    cross_checkpoint(car, manager, 0)
    cross_checkpoint(car, manager, 1)

    manager.reset_progress()

    assert manager.next_checkpoint == 0


def test_reset_preserves_completed_laps(simulation):

    car, manager = simulation

    for index in range(4):
        cross_checkpoint(car, manager, index)

    manager.reset_progress()

    assert manager.lap_count == 1
    assert manager.next_checkpoint == 0
