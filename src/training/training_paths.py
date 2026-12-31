
from pathlib import Path


class TrainingPaths:

    def __init__(
        self,
        root_dir=None,
        experiment_name="ppo_racing_v1"
    ):

        if root_dir is None:
            root_dir = Path(__file__).resolve().parents[2]

        self.root_dir = Path(root_dir).resolve()

        self.experiment_name = experiment_name

        self.models_dir = (
            self.root_dir / "models" / experiment_name
        )

        self.logs_dir = (
            self.root_dir / "logs" / experiment_name
        )

        self.checkpoints_dir = (
            self.root_dir / "checkpoints" / experiment_name
        )

        self.reports_dir = (
            self.root_dir / "reports" / experiment_name
        )

    def create_directories(self):

        directories = (
            self.models_dir,
            self.logs_dir,
            self.checkpoints_dir,
            self.reports_dir,
        )

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

    def get_final_model_path(self):

        return self.models_dir / "final_model.zip"

    def get_best_model_path(self):

        return self.models_dir / "best_model.zip"

    def get_config_path(self):

        return self.reports_dir / "training_config.json"
