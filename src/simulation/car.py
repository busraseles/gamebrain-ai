import pygame

from src.config import (
    CAR_WIDTH,
    CAR_HEIGHT,
    CAR_COLOR,
    CAR_MAX_SPEED,
    CAR_ACCELERATION,
    CAR_BRAKE_FORCE,
    CAR_FRICTION,
    CAR_STEERING_SPEED,
)


class Car:

    def __init__(self, x, y):

        self.position = pygame.Vector2(x, y)
        self.angle = 0.0

        self.speed = 0.0
        self.max_speed = CAR_MAX_SPEED
        self.acceleration = CAR_ACCELERATION
        self.brake_force = CAR_BRAKE_FORCE
        self.friction = CAR_FRICTION
        self.steering_speed = CAR_STEERING_SPEED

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

        pygame.draw.rect(
            self.image,
            (191, 219, 254),
            (5, 7, CAR_WIDTH - 10, 12),
            border_radius=3
        )

    def accelerate(self, dt):

        self.speed += self.acceleration * dt
        self.speed = min(self.speed, self.max_speed)

    def brake(self, dt):

        self.speed -= self.brake_force * dt
        self.speed = max(self.speed, 0.0)

    def apply_friction(self, dt):

        self.speed -= self.friction * dt
        self.speed = max(self.speed, 0.0)

    def steer(self, direction, dt):

        if self.speed > 0:

            speed_ratio = self.speed / self.max_speed

            self.angle += (
                direction
                * self.steering_speed
                * speed_ratio
                * dt
            )

            self.angle %= 360

    def move(self, dt):

        forward = pygame.Vector2(0, -1)
        forward = forward.rotate(-self.angle)

        self.position += forward * self.speed * dt

    def update(self, throttle, braking, steering, dt):

        if braking:
            self.brake(dt)

        elif throttle:
            self.accelerate(dt)

        else:
            self.apply_friction(dt)

        self.steer(steering, dt)
        self.move(dt)

    def handle_input(self, dt):

        keys = pygame.key.get_pressed()

        throttle = keys[pygame.K_w]
        braking = keys[pygame.K_s]

        steering = (
            int(keys[pygame.K_a])
            - int(keys[pygame.K_d])
        )

        self.update(throttle, braking, steering, dt)

    def get_rotated_image(self):

        rotated_image = pygame.transform.rotate(
            self.image,
            self.angle
        )

        rect = rotated_image.get_rect(
            center=self.position
        )

        return rotated_image, rect

    def get_collision_data(self):

        rotated_image, rect = self.get_rotated_image()

        mask = pygame.mask.from_surface(rotated_image)

        return mask, rect

    def reset(self, position, angle):

        self.position = pygame.Vector2(position)
        self.angle = angle
        self.speed = 0.0

    def draw(self, screen):

        rotated_image, rect = self.get_rotated_image()

        screen.blit(rotated_image, rect)
