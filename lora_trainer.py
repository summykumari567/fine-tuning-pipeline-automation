"""LoRA Supervised Fine-Tuning via Axolotl."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import yaml

from src.tracking.mlflow_tracker import MLflowTracker

logger = logging.getLogger(__name__)


class LoRATrainer:
    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(self.config_path)
        with self.config_path.open() as f:
            self.config = yaml.safe_load(f)

    def train(self) -> str:
        output_dir = Path(self.config["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        with MLflowTracker(
            experiment=self.config.get("mlflow_experiment_name", "ft-pipeline"),
            run_name=self.config.get("mlflow_run_name", "lora_sft"),
        ) as tracker:
            tracker.log_params(self._flat_params())
            tracker.log_artifact(str(self.config_path))

            cmd = [sys.executable, "-m", "axolotl.cli.train", str(self.config_path)]
            logger.info("Launching Axolotl: %s", " ".join(cmd))

            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Axolotl exited with code {proc.returncode}")

            tracker.log_artifacts(str(output_dir), artifact_path="lora_adapter")

        logger.info("LoRA training complete → %s", output_dir)
        return str(output_dir)

    def _flat_params(self) -> dict:
        out = {}
        for k, v in self.config.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                out[k] = v
            else:
                out[k] = str(v)
        return out


def train_lora(config_path: str) -> str:
    return LoRATrainer(config_path).train()