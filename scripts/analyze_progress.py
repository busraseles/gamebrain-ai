
import pygame

from src.simulation.track import Track
from src.simulation.progress import ProgressTracker


def main():

    track = Track()

    tracker = ProgressTracker(track)

    print("\nPROGRESS TRACKER ANALYSIS")
    print("-" * 45)

    print(f"Waypoints: {len(tracker.waypoints)}")

    print(f"Segments: {len(tracker.segments)}")

    print(
        f"Track length: "
        f"{tracker.total_length:.2f} pixels"
    )

    scenarios = [
        (
            "FORWARD MOVEMENT",
            (500, 125),
            (550, 125)
        ),
        (
            "WRONG DIRECTION",
            (550, 125),
            (500, 125)
        ),
        (
            "IDLE VEHICLE",
            (500, 125),
            (500, 125)
        ),
        (
            "LATERAL MOVEMENT",
            (600, 125),
            (600, 140)
        ),
        (
            "RIGHT SIDE FORWARD",
            (875, 300),
            (875, 350)
        ),
        (
            "FINISH LINE FORWARD",
            (490, 125),
            (510, 125)
        ),
        (
            "FINISH LINE REVERSE",
            (510, 125),
            (490, 125)
        ),
    ]

    print("\nSCENARIO RESULTS")
    print("-" * 45)

    for name, previous, current in scenarios:

        previous = pygame.Vector2(previous)

        current = pygame.Vector2(current)

        old_progress = tracker.get_progress(
            previous
        )

        new_progress = tracker.get_progress(
            current
        )

        delta = tracker.calculate_delta(
            previous,
            current
        )

        print(f"\n{name}")

        print(f"Old progress: {old_progress:.2f}")

        print(f"New progress: {new_progress:.2f}")

        print(f"Delta: {delta:+.2f}")

    print("\nNORMALIZED PROGRESS")
    print("-" * 45)

    for waypoint in tracker.waypoints:

        progress = tracker.get_normalized_progress(
            waypoint
        )

        print(
            f"Position: {str(waypoint):<20}"
            f"Progress: {progress:.4f}"
        )


if __name__ == "__main__":
    main()
