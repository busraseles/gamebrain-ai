
import pytest
import pygame

from src.simulation.track import Track
from src.simulation.progress import ProgressTracker


@pytest.fixture
def tracker():
    return ProgressTracker(Track())


def test_waypoint_count(tracker):
    assert len(tracker.waypoints) == 9


def test_segment_count(tracker):
    assert len(tracker.segments) == 9


def test_total_track_length(tracker):
    assert tracker.total_length > 0


def test_segment_lengths(tracker):
    assert all(
        length > 0
        for length in tracker.segment_lengths
    )


def test_total_length_consistency(tracker):
    assert tracker.total_length == pytest.approx(
        sum(tracker.segment_lengths)
    )


def test_start_progress(tracker):
    assert tracker.get_progress(
        (500, 125)
    ) == pytest.approx(0.0)


def test_forward_progress(tracker):
    assert tracker.calculate_delta(
        (500, 125),
        (550, 125)
    ) == pytest.approx(50.0)


def test_reverse_progress(tracker):
    assert tracker.calculate_delta(
        (550, 125),
        (500, 125)
    ) == pytest.approx(-50.0)


def test_idle_progress(tracker):
    assert tracker.calculate_delta(
        (500, 125),
        (500, 125)
    ) == pytest.approx(0.0)


def test_lateral_movement(tracker):
    assert tracker.calculate_delta(
        (600, 125),
        (600, 140)
    ) == pytest.approx(0.0)


def test_right_side_progress(tracker):
    assert tracker.calculate_delta(
        (875, 300),
        (875, 350)
    ) == pytest.approx(50.0)


def test_finish_line_wrap_forward(tracker):
    assert tracker.calculate_delta(
        (490, 125),
        (510, 125)
    ) == pytest.approx(20.0)


def test_finish_line_wrap_reverse(tracker):
    assert tracker.calculate_delta(
        (510, 125),
        (490, 125)
    ) == pytest.approx(-20.0)


def test_normalized_progress(tracker):

    for waypoint in tracker.waypoints:

        progress = tracker.get_normalized_progress(
            waypoint
        )

        assert 0.0 <= progress < 1.0


def test_segment_projection(tracker):

    point, ratio = tracker.project_to_segment(
        pygame.Vector2(5, 3),
        pygame.Vector2(0, 0),
        pygame.Vector2(10, 0)
    )

    assert point == pygame.Vector2(5, 0)
    assert ratio == pytest.approx(0.5)


def test_projection_before_segment(tracker):

    point, ratio = tracker.project_to_segment(
        (-5, 0),
        pygame.Vector2(0, 0),
        pygame.Vector2(10, 0)
    )

    assert point == pygame.Vector2(0, 0)
    assert ratio == 0.0


def test_projection_after_segment(tracker):

    point, ratio = tracker.project_to_segment(
        (15, 0),
        pygame.Vector2(0, 0),
        pygame.Vector2(10, 0)
    )

    assert point == pygame.Vector2(10, 0)
    assert ratio == 1.0


def test_zero_length_segment(tracker):

    point, ratio = tracker.project_to_segment(
        (5, 5),
        pygame.Vector2(0, 0),
        pygame.Vector2(0, 0)
    )

    assert point == pygame.Vector2(0, 0)
    assert ratio == 0.0
