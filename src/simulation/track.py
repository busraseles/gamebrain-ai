import pygame

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    GRASS_COLOR,
    ROAD_COLOR,
    BORDER_COLOR,
    TRACK_MARGIN,
    TRACK_WIDTH,
    TRACK_RADIUS,
    BORDER_WIDTH,
)


class Track:

    def __init__(self):

        self.outer_rect = pygame.Rect(
            TRACK_MARGIN,
            TRACK_MARGIN,
            SCREEN_WIDTH - 2 * TRACK_MARGIN,
            SCREEN_HEIGHT - 2 * TRACK_MARGIN
        )

        self.inner_rect = self.outer_rect.inflate(
            -2 * TRACK_WIDTH,
            -2 * TRACK_WIDTH
        )

        self.inner_radius = max(
            0,
            TRACK_RADIUS - TRACK_WIDTH
        )

        self.start_position = (
            SCREEN_WIDTH // 2,
            TRACK_MARGIN + TRACK_WIDTH // 2
        )

        self.start_angle = 270

        # Create collision mask
        self.collision_mask = self.create_collision_mask()

    def create_collision_mask(self):

        surface = pygame.Surface(
            (SCREEN_WIDTH, SCREEN_HEIGHT),
            pygame.SRCALPHA
        )

        # Entire screen is initially an obstacle
        surface.fill((255, 255, 255, 255))

        # Clear the outer track area
        pygame.draw.rect(
            surface,
            (0, 0, 0, 0),
            self.outer_rect,
            border_radius=TRACK_RADIUS
        )

        # Inner grass is also an obstacle
        pygame.draw.rect(
            surface,
            (255, 255, 255, 255),
            self.inner_rect,
            border_radius=self.inner_radius
        )

        return pygame.mask.from_surface(surface)

    def check_collision(self, car):

        car_mask, car_rect = car.get_collision_data()

        screen_rect = pygame.Rect(
            0, 0, SCREEN_WIDTH, SCREEN_HEIGHT
        )

        # Check screen boundaries
        if not screen_rect.contains(car_rect):
            return True

        # Check obstacle overlap
        offset = (car_rect.x, car_rect.y)

        collision_point = self.collision_mask.overlap(
            car_mask,
            offset
        )

        return collision_point is not None

    def draw(self, screen):

        screen.fill(GRASS_COLOR)

        pygame.draw.rect(
            screen,
            ROAD_COLOR,
            self.outer_rect,
            border_radius=TRACK_RADIUS
        )

        pygame.draw.rect(
            screen,
            GRASS_COLOR,
            self.inner_rect,
            border_radius=self.inner_radius
        )

        pygame.draw.rect(
            screen,
            BORDER_COLOR,
            self.outer_rect,
            width=BORDER_WIDTH,
            border_radius=TRACK_RADIUS
        )

        pygame.draw.rect(
            screen,
            BORDER_COLOR,
            self.inner_rect,
            width=BORDER_WIDTH,
            border_radius=self.inner_radius
        )
