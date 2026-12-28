import pygame

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    WINDOW_TITLE,
    FPS,
    WHITE,
)

from src.simulation.car import Car
from src.simulation.track import Track
from src.simulation.checkpoint import CheckpointManager


def main():

    pygame.init()

    screen = pygame.display.set_mode(
        (SCREEN_WIDTH, SCREEN_HEIGHT)
    )

    pygame.display.set_caption(WINDOW_TITLE)

    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)

    track = Track()
    checkpoints = CheckpointManager(track)

    car = Car(*track.start_position)
    car.angle = track.start_angle

    collision_count = 0
    running = True

    while running:

        dt = min(clock.tick(FPS) / 1000.0, 0.05)

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

        # Save previous position
        previous_position = car.position.copy()

        # Update vehicle physics
        car.handle_input(dt)

        # Collision detection
        if track.check_collision(car):

            collision_count += 1

            print(
                f"Collision detected! Total: {collision_count}"
            )

            car.reset(
                track.start_position,
                track.start_angle
            )

            checkpoints.reset_progress()

        else:

            # Update checkpoint progress
            checkpoints.update(
                previous_position,
                car
            )

        # Render simulation
        track.draw(screen)
        checkpoints.draw(screen)
        car.draw(screen)

        # HUD
        hud_items = [
            f"Speed: {car.speed:.1f} px/s",
            f"Collisions: {collision_count}",
            f"Laps: {checkpoints.lap_count}",
            f"Checkpoint: {checkpoints.next_checkpoint + 1}/4",
        ]

        for index, item in enumerate(hud_items):

            text = font.render(
                item,
                True,
                WHITE
            )

            screen.blit(
                text,
                (15 + index * 240, 15)
            )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
