"""CLI: launch DPO alignment."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.dpo_trainer import train_dpo

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dpo_config.yaml")
    args = p.parse_args()
    print(f"DPO adapter saved to: {train_dpo(args.config)}")


if __name__ == "__main__":
    main()