"""CLI: run data curation on a raw JSONL file."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.curation import curate

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-tokens", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--lang", default="en")
    p.add_argument("--no-pii-scrub", action="store_true")
    args = p.parse_args()

    stats = curate(
        args.input, args.output,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        lang=args.lang,
        scrub_pii=not args.no_pii_scrub,
    )
    print(stats)


if __name__ == "__main__":
    main()