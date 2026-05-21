"""Build (prompt, chosen, rejected) triples for DPO from rated samples."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class PreferenceBuilder:
    def __init__(self, min_score_gap: float = 0.5):
        self.min_score_gap = min_score_gap

    def build(self, in_path: str | Path, out_path: str | Path) -> int:
        in_path, out_path = Path(in_path), Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_written = 0

        with in_path.open() as fin, out_path.open("w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                rec = json.loads(line)
                triple = self._extract_triple(rec)
                if triple is None:
                    continue
                fout.write(json.dumps(triple, ensure_ascii=False) + "\n")
                n_written += 1

        logger.info("Wrote %d preference triples → %s", n_written, out_path)
        return n_written

    def _extract_triple(self, rec: dict) -> dict | None:
        if {"prompt", "chosen", "rejected"} <= rec.keys():
            return {
                "prompt":   rec["prompt"],
                "chosen":   rec["chosen"],
                "rejected": rec["rejected"],
            }

        responses = rec.get("responses")
        if not responses or len(responses) < 2:
            return None

        scored = [r for r in responses if "score" in r and "text" in r]
        if len(scored) < 2:
            return None

        scored.sort(key=lambda r: r["score"], reverse=True)
        best, worst = scored[0], scored[-1]
        if best["score"] - worst["score"] < self.min_score_gap:
            return None

        return {
            "prompt":   rec.get("prompt", ""),
            "chosen":   best["text"],
            "rejected": worst["text"],
        }


def build_preferences(input_path: str, output_path: str, **kwargs) -> int:
    return PreferenceBuilder(**kwargs).build(input_path, output_path)