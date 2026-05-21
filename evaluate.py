"""CLI: run evaluation suite."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.evaluator import evaluate

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval_config.yaml")
    args = p.parse_args()
    print(json.dumps(evaluate(args.config), indent=2))


if __name__ == "__main__":
    main()