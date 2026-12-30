
import pygame

from src.config import TRACK_WIDTH


class ProgressTracker:

    def __init__(self, track):
        self.track = track

        self.waypoints = self.create_waypoints()

        self.segments = []
        self.segment_lengths = []
        self.cumulative_lengths = []

        self.total_length = 0.0

        self.build_segments()

    def create_waypoints(self):
        outer = self.track.outer_rect

        offset = TRACK_WIDTH / 2

        left = outer.left + offset
        right = outer.right - offset

        top = outer.top + offset
        bottom = outer.bottom - offset

        center_x = outer.centerx

        corner = 35.0

        return [
            pygame.Vector2(center_x, top),

            pygame.Vector2(right - corner, top),
            pygame.Vector2(right, top + corner),

            pygame.Vector2(right, bottom - corner),
            pygame.Vector2(right - corner, bottom),

            pygame.Vector2(left + corner, bottom),
            pygame.Vector2(left, bottom - corner),

            pygame.Vector2(left, top + corner),
            pygame.Vector2(left + corner, top),
        ]

    def build_segments(self):
        waypoint_count = len(self.waypoints)

        for index in range(waypoint_count):

            start = self.waypoints[index]

            end = self.waypoints[
                (index + 1) % waypoint_count
            ]

            length = start.distance_to(end)

            self.segments.append((start, end))
            self.segment_lengths.append(length)

            self.cumulative_lengths.append(
                self.total_length
            )

            self.total_length += length

    def project_to_segment(self, position, start, end):

        position = pygame.Vector2(position)

        segment = end - start

        relative_position = position - start

        length_squared = segment.length_squared()

        if length_squared == 0:
            return start.copy(), 0.0

        t = (
            relative_position.dot(segment)
            / length_squared
        )

        t = max(0.0, min(1.0, t))

        projected_point = start + t * segment

        return projected_point, t

    def get_progress(self, position):

        position = pygame.Vector2(position)

        best_distance = float("inf")

        best_progress = 0.0

        for index, (start, end) in enumerate(
            self.segments
        ):

            projected_point, t = (
                self.project_to_segment(
                    position,
                    start,
                    end
                )
            )

            distance = (
                position.distance_squared_to(
                    projected_point
                )
            )

            if distance < best_distance:

                best_distance = distance

                best_progress = (
                    self.cumulative_lengths[index]
                    + t * self.segment_lengths[index]
                )

        return best_progress % self.total_length

    def calculate_delta(
        self,
        previous_position,
        current_position
    ):

        previous_progress = self.get_progress(
            previous_position
        )

        current_progress = self.get_progress(
            current_position
        )

        delta = current_progress - previous_progress

        half_length = self.total_length / 2

        if delta > half_length:
            delta -= self.total_length

        elif delta < -half_length:
            delta += self.total_length

        return delta

    def get_normalized_progress(self, position):

        return (
            self.get_progress(position)
            / self.total_length
        )
