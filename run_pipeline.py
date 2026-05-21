"""End-to-end pipeline orchestrator."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.curation import curate
from src.data.preference_builder import build_preferences
from src.evaluation.evaluator import evaluate
from src.training.dpo_trainer import train_dpo
from src.training.lora_trainer import train_lora

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pipeline")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the full FT pipeline.")
    p.add_argument("--raw-data", required=True)
    p.add_argument("--raw-preferences", default=None)
    p.add_argument("--lora-config", default="configs/axolotl_lora.yaml")
    p.add_argument("--dpo-config", default="configs/dpo_config.yaml")
    p.add_argument("--eval-config", default="configs/eval_config.yaml")
    p.add_argument("--output-dir", default="runs/exp_001")
    p.add_argument("--skip", nargs="*", default=[],
                   choices=["curate", "lora", "preferences", "dpo", "eval"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    curated_sft = Path("data/curated/sft.jsonl")
    curated_pref = Path("data/curated/preferences.jsonl")

    if "curate" not in args.skip:
        logger.info("=== Stage 1/5: Data curation ===")
        curate(args.raw_data, str(curated_sft))

    if "lora" not in args.skip:
        logger.info("=== Stage 2/5: LoRA SFT ===")
        train_lora(args.lora_config)

    if "preferences" not in args.skip and args.raw_preferences:
        logger.info("=== Stage 3/5: Build preference triples ===")
        build_preferences(args.raw_preferences, str(curated_pref))

    if "dpo" not in args.skip:
        logger.info("=== Stage 4/5: DPO alignment ===")
        train_dpo(args.dpo_config)

    if "eval" not in args.skip:
        logger.info("=== Stage 5/5: Evaluation ===")
        results = evaluate(args.eval_config)
        logger.info("Final metrics: %s", results)

    logger.info("Pipeline complete. Outputs in %s", out)


if __name__ == "__main__":
    main()