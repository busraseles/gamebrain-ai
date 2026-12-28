import pygame

from src.config import (
    SCREEN_WIDTH,
    SCREEN_HEIGHT,
    WINDOW_TITLE,
    FPS,
    BACKGROUND_COLOR,
)

from src.simulation.car import Car


def main():
    pygame.init()

    # Create window
    screen = pygame.display.set_mode(
        (SCREEN_WIDTH, SCREEN_HEIGHT)
    )
    pygame.display.set_caption(WINDOW_TITLE)

    # FPS controller
    clock = pygame.time.Clock()

    # Create car
    car = Car(
        SCREEN_WIDTH // 2,
        SCREEN_HEIGHT // 2
    )

    running = True

    print("GameBrain AI started successfully!")

    # Game loop
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        # Update car
        car.handle_input()

        # Draw background
        screen.fill(BACKGROUND_COLOR)

        # Draw car
        car.draw(screen)

        # Update display
        pygame.display.flip()

        # Limit FPS
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
