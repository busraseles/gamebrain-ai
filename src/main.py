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
from src.simulation.lidar import LidarSensor


def draw_sensor_hud(screen, font, sensor):

    panel_width = 420
    panel_height = 110

    panel_x = (SCREEN_WIDTH - panel_width) // 2
    panel_y = (SCREEN_HEIGHT - panel_height) // 2

    panel_rect = pygame.Rect(
        panel_x,
        panel_y,
        panel_width,
        panel_height
    )

    pygame.draw.rect(
        screen,
        (24, 38, 33),
        panel_rect,
        border_radius=8
    )

    title = font.render(
        "VIRTUAL LiDAR",
        True,
        WHITE
    )

    screen.blit(
        title,
        (panel_x + 15, panel_y + 10)
    )

    bar_width = 30
    bar_gap = 14
    max_bar_height = 40

    for index, distance in enumerate(sensor.distances):

        normalized = float(distance) / sensor.max_range

        bar_height = int(
            normalized * max_bar_height
        )

        x = panel_x + 15 + index * (
            bar_width + bar_gap
        )

        bottom = panel_y + 80

        pygame.draw.rect(
            screen,
            (55, 65, 60),
            (x, bottom - max_bar_height,
             bar_width, max_bar_height),
            border_radius=3
        )

        color = (
            (239, 68, 68)
            if normalized < 0.2
            else (34, 197, 94)
        )

        if bar_height > 0:

            pygame.draw.rect(
                screen,
                color,
                (x, bottom - bar_height,
                 bar_width, bar_height),
                border_radius=3
            )

        label = font.render(
            str(int(distance)),
            True,
            WHITE
        )

        label_rect = label.get_rect(
            center=(x + bar_width // 2, bottom + 14)
        )

        screen.blit(label, label_rect)


def main():

    pygame.init()

    screen = pygame.display.set_mode(
        (SCREEN_WIDTH, SCREEN_HEIGHT)
    )

    pygame.display.set_caption(WINDOW_TITLE)

    clock = pygame.time.Clock()

    font = pygame.font.Font(None, 28)
    small_font = pygame.font.Font(None, 20)

    track = Track()

    checkpoints = CheckpointManager(track)

    car = Car(*track.start_position)
    car.angle = track.start_angle

    lidar = LidarSensor()

    show_lidar = True

    collision_count = 0

    running = True

    while running:

        dt = min(
            clock.tick(FPS) / 1000.0,
            0.05
        )

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_l:
                    show_lidar = not show_lidar

        previous_position = car.position.copy()

        car.handle_input(dt)

        if track.check_collision(car):

            collision_count += 1

            print(
                f"Collision detected! "
                f"Total: {collision_count}"
            )

            car.reset(
                track.start_position,
                track.start_angle
            )

            checkpoints.reset_progress()

        else:

            checkpoints.update(
                previous_position,
                car
            )

        # Update sensor measurements
        lidar.update(car, track)

        # Render environment
        track.draw(screen)

        checkpoints.draw(screen)

        # Render sensor visualization
        if show_lidar:
            lidar.draw(screen, car)

        car.draw(screen)

        # Main HUD
        hud_items = [
            f"Speed: {car.speed:.1f} px/s",
            f"Collisions: {collision_count}",
            f"Laps: {checkpoints.lap_count}",
            f"Checkpoint: "
            f"{checkpoints.next_checkpoint + 1}/4"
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

        # Sensor HUD
        if show_lidar:

            draw_sensor_hud(
                screen,
                small_font,
                lidar
            )

        lidar_status = (
            "ON" if show_lidar else "OFF"
        )

        controls = small_font.render(
            f"WASD: Drive | "
            f"L: Toggle LiDAR ({lidar_status})",
            True,
            WHITE
        )

        screen.blit(
            controls,
            (15, SCREEN_HEIGHT - 25)
        )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
