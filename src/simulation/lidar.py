import pygame
import numpy as np

from src.config import (
    LIDAR_RAY_COUNT,
    LIDAR_FOV,
    LIDAR_MAX_RANGE,
    LIDAR_STEP_SIZE,
    LIDAR_RAY_COLOR,
    LIDAR_HIT_COLOR,
    LIDAR_RAY_WIDTH,
    LIDAR_HIT_RADIUS,
)


class LidarSensor:

    def __init__(
        self,
        ray_count=LIDAR_RAY_COUNT,
        fov=LIDAR_FOV,
        max_range=LIDAR_MAX_RANGE,
        step_size=LIDAR_STEP_SIZE
    ):

        if ray_count < 2:
            raise ValueError(
                "Ray count must be at least 2."
            )

        if not 0 < fov <= 360:
            raise ValueError(
                "FOV must be between 0 and 360 degrees."
            )

        if max_range <= 0:
            raise ValueError(
                "Maximum range must be positive."
            )

        if step_size <= 0:
            raise ValueError(
                "Step size must be positive."
            )

        self.ray_count = ray_count
        self.fov = fov
        self.max_range = max_range
        self.step_size = step_size

        self.ray_angles = self.create_ray_angles()

        self.distances = np.full(
            self.ray_count,
            self.max_range,
            dtype=np.float32
        )

        self.hit_points = []
        self.hit_flags = []

    def create_ray_angles(self):

        return np.linspace(
            -self.fov / 2,
            self.fov / 2,
            self.ray_count
        )

    def get_ray_direction(self, car_angle, ray_angle):

        forward = pygame.Vector2(0, -1)

        total_angle = car_angle + ray_angle

        return forward.rotate(-total_angle)

    def get_ray_directions(self, car_angle):

        return [
            self.get_ray_direction(
                car_angle,
                ray_angle
            )
            for ray_angle in self.ray_angles
        ]

    def is_obstacle(self, point, collision_mask):

        width, height = collision_mask.get_size()

        if not (
            0 <= point.x < width
            and 0 <= point.y < height
        ):
            return True

        return bool(
            collision_mask.get_at(
                (int(point.x), int(point.y))
            )
        )

    def cast_ray(self, origin, direction, collision_mask):

        distance = 0.0

        while True:

            point = origin + direction * distance

            if self.is_obstacle(point, collision_mask):
                return distance, point

            if distance >= self.max_range:
                return self.max_range, point

            distance = min(
                distance + self.step_size,
                self.max_range
            )

    def update(self, car, track):

        origin = car.position.copy()

        directions = self.get_ray_directions(
            car.angle
        )

        self.hit_points = []
        self.hit_flags = []

        for index, direction in enumerate(directions):

            distance, hit_point = self.cast_ray(
                origin,
                direction,
                track.collision_mask
            )

            self.distances[index] = distance

            self.hit_points.append(hit_point)

            self.hit_flags.append(
                self.is_obstacle(
                    hit_point,
                    track.collision_mask
                )
            )

        return self.distances.copy()

    def draw(self, screen, car):

        origin = car.position

        for hit_point, has_hit in zip(
            self.hit_points,
            self.hit_flags
        ):

            pygame.draw.line(
                screen,
                LIDAR_RAY_COLOR,
                origin,
                hit_point,
                LIDAR_RAY_WIDTH
            )

            if has_hit:

                pygame.draw.circle(
                    screen,
                    LIDAR_HIT_COLOR,
                    (int(hit_point.x), int(hit_point.y)),
                    LIDAR_HIT_RADIUS
                )
