"""CLI: launch LoRA SFT via Axolotl."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.lora_trainer import train_lora

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/axolotl_lora.yaml")
    args = p.parse_args()
    print(f"Adapter saved to: {train_lora(args.config)}")


if __name__ == "__main__":
    main()