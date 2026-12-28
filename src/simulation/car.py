import pygame

from src.config import (
    CAR_WIDTH,
    CAR_HEIGHT,
    CAR_COLOR,
    CAR_SPEED,
    CAR_ROTATION_SPEED,
)


class Car:

    def __init__(self, x, y):
        self.position = pygame.Vector2(x, y)
        self.angle = 0
        self.speed = CAR_SPEED

        self.image = pygame.Surface(
            (CAR_WIDTH, CAR_HEIGHT),
            pygame.SRCALPHA
        )

        pygame.draw.rect(
            self.image,
            CAR_COLOR,
            (0, 0, CAR_WIDTH, CAR_HEIGHT),
            border_radius=6
        )

        # Front windshield
        pygame.draw.rect(
            self.image,
            (191, 219, 254),
            (5, 7, CAR_WIDTH - 10, 12),
            border_radius=3
        )

    def move(self, direction):
        forward = pygame.Vector2(0, -1)
        forward = forward.rotate(-self.angle)

        self.position += forward * self.speed * direction

    def rotate(self, direction):
        self.angle += CAR_ROTATION_SPEED * direction
        self.angle %= 360

    def handle_input(self):
        keys = pygame.key.get_pressed()

        if keys[pygame.K_a]:
            self.rotate(1)

        if keys[pygame.K_d]:
            self.rotate(-1)

        if keys[pygame.K_w]:
            self.move(1)

        if keys[pygame.K_s]:
            self.move(-1)

    def draw(self, screen):
        rotated_image = pygame.transform.rotate(
            self.image,
            self.angle
        )

        rect = rotated_image.get_rect(
            center=self.position
        )

        screen.blit(rotated_image, rect)
