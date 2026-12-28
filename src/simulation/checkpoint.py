import pygame

from src.config import (
    CHECKPOINT_COLOR,
    CHECKPOINT_PASSED_COLOR,
    CHECKPOINT_INACTIVE_COLOR,
    CHECKPOINT_THICKNESS,
    TRACK_WIDTH,
    WHITE,
)


class CheckpointManager:

    def __init__(self, track):

        self.track = track

        self.checkpoints = self.create_checkpoints()

        self.next_checkpoint = 0
        self.total_passed = 0
        self.lap_count = 0

        self.directions = [
            pygame.Vector2(0, 1),
            pygame.Vector2(-1, 0),
            pygame.Vector2(0, -1),
            pygame.Vector2(1, 0),
        ]

    def create_checkpoints(self):

        outer = self.track.outer_rect
        thickness = CHECKPOINT_THICKNESS

        # Right checkpoint
        cp1 = pygame.Rect(
            outer.right - TRACK_WIDTH,
            outer.centery - thickness // 2,
            TRACK_WIDTH,
            thickness
        )

        # Bottom checkpoint
        cp2 = pygame.Rect(
            outer.centerx - thickness // 2,
            outer.bottom - TRACK_WIDTH,
            thickness,
            TRACK_WIDTH
        )

        # Left checkpoint
        cp3 = pygame.Rect(
            outer.left,
            outer.centery - thickness // 2,
            TRACK_WIDTH,
            thickness
        )

        # Start / Finish
        finish = pygame.Rect(
            outer.centerx - thickness // 2,
            outer.top,
            thickness,
            TRACK_WIDTH
        )

        return [cp1, cp2, cp3, finish]

    def update(self, previous_position, car):

        checkpoint = self.checkpoints[
            self.next_checkpoint
        ]

        direction = self.directions[
            self.next_checkpoint
        ]

        center = pygame.Vector2(checkpoint.center)

        previous_side = (
            previous_position - center
        ).dot(direction)

        current_side = (
            car.position - center
        ).dot(direction)

        # Check correct crossing direction
        if not (previous_side < 0 <= current_side):
            return False

        # Find the crossing point
        ratio = -previous_side / (
            current_side - previous_side
        )

        crossing_point = previous_position.lerp(
            car.position,
            ratio
        )

        # Check whether the crossing is on the checkpoint
        if not checkpoint.collidepoint(
            crossing_point.x,
            crossing_point.y
        ):
            return False

        self.total_passed += 1
        self.next_checkpoint += 1

        if self.next_checkpoint == len(self.checkpoints):

            self.lap_count += 1
            self.next_checkpoint = 0

            print(f"Lap completed! Total: {self.lap_count}")

        return True

    def reset_progress(self):

        self.next_checkpoint = 0

    def draw(self, screen):

        for index, checkpoint in enumerate(self.checkpoints):

            if index == len(self.checkpoints) - 1:

                self.draw_finish_line(screen, checkpoint)
                continue

            if index == self.next_checkpoint:

                color = CHECKPOINT_COLOR

            elif index < self.next_checkpoint:

                color = CHECKPOINT_PASSED_COLOR

            else:

                color = CHECKPOINT_INACTIVE_COLOR

            pygame.draw.rect(
                screen,
                color,
                checkpoint
            )

    def draw_finish_line(self, screen, checkpoint):

        tile_size = max(1, checkpoint.width // 2)

        for y in range(
            0, checkpoint.height, tile_size
        ):

            for x in range(
                0, checkpoint.width, tile_size
            ):

                color = (
                    WHITE
                    if (x // tile_size + y // tile_size) % 2 == 0
                    else (0, 0, 0)
                )

                pygame.draw.rect(
                    screen,
                    color,
                    (
                        checkpoint.x + x,
                        checkpoint.y + y,
                        min(tile_size, checkpoint.width - x),
                        min(tile_size, checkpoint.height - y)
                    )
                )
