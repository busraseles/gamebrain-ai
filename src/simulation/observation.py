import numpy as np


class ObservationBuilder:

    def __init__(self, lidar):

        self.lidar = lidar

        self.observation_size = (
            self.lidar.ray_count + 1
        )

    def normalize_distances(self):

        normalized = (
            self.lidar.distances
            / self.lidar.max_range
        )

        return np.clip(
            normalized,
            0.0,
            1.0
        ).astype(np.float32)

    def normalize_speed(self, car):

        normalized = (
            car.speed / car.max_speed
        )

        return float(
            np.clip(normalized, 0.0, 1.0)
        )

    def build(self, car, track):

        # Update LiDAR measurements
        self.lidar.update(car, track)

        # Normalize sensor distances
        distances = self.normalize_distances()

        # Normalize vehicle speed
        speed = self.normalize_speed(car)

        # Combine all features
        observation = np.concatenate(
            (
                distances,
                np.array(
                    [speed],
                    dtype=np.float32
                )
            )
        )

        return observation.astype(np.float32)
