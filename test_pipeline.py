"""Lightweight tests that don't require GPU / heavy deps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.curation import DataCurator
from src.data.preference_builder import PreferenceBuilder


def test_curator_length_filter(tmp_path):
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    records = [
        {"text": "too short"},
        {"text": "this is a perfectly fine sentence " * 10},
    ]
    in_path.write_text("\n".join(json.dumps(r) for r in records))
    stats = DataCurator(min_tokens=10, max_tokens=10_000, lang="en") \
        .curate_file(in_path, out_path)
    assert stats["total"] == 2
    assert stats["kept"] == 1


def test_curator_pii_scrub(tmp_path):
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    txt = ("Please contact john.doe@example.com or call 555-123-4567. " * 5
           + "This document discusses fine-tuning of language models in depth.")
    in_path.write_text(json.dumps({"text": txt}))
    DataCurator(min_tokens=5, lang="en").curate_file(in_path, out_path)
    out_text = json.loads(out_path.read_text().strip())["text"]
    assert "<EMAIL>" in out_text
    assert "<PHONE>" in out_text


def test_curator_dedup(tmp_path):
    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "out.jsonl"
    dup_text = "fine tuning large language models with low rank adaptation " * 8
    records = [{"text": dup_text}, {"text": dup_text}]
    in_path.write_text("\n".join(json.dumps(r) for r in records))
    stats = DataCurator(min_tokens=5, lang="en").curate_file(in_path, out_path)
    assert stats["kept"] == 1
    assert stats["dropped_dup"] == 1


def test_preference_explicit_pairs(tmp_path):
    in_path = tmp_path / "pref.jsonl"
    out_path = tmp_path / "out.jsonl"
    in_path.write_text(json.dumps({
        "prompt": "Explain LoRA.",
        "chosen": "LoRA injects low-rank update matrices...",
        "rejected": "LoRA is a thing.",
    }))
    n = PreferenceBuilder().build(in_path, out_path)
    assert n == 1


def test_preference_from_scores(tmp_path):
    in_path = tmp_path / "pref.jsonl"
    out_path = tmp_path / "out.jsonl"
    in_path.write_text(json.dumps({
        "prompt": "Explain DPO.",
        "responses": [
            {"text": "Bad answer.",  "score": 0.1},
            {"text": "Good answer.", "score": 0.9},
        ],
    }))
    n = PreferenceBuilder(min_score_gap=0.5).build(in_path, out_path)
    assert n == 1
    rec = json.loads(out_path.read_text().strip())
    assert rec["chosen"] == "Good answer."


def test_preference_skips_small_gap(tmp_path):
    in_path = tmp_path / "pref.jsonl"
    out_path = tmp_path / "out.jsonl"
    in_path.write_text(json.dumps({
        "prompt": "Q?",
        "responses": [
            {"text": "A1", "score": 0.5},
            {"text": "A2", "score": 0.51},
        ],
    }))
    n = PreferenceBuilder(min_score_gap=0.5).build(in_path, out_path)
    assert n == 0


def test_mlflow_tracker_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
    from src.tracking.mlflow_tracker import MLflowTracker
    with MLflowTracker(experiment="test-exp", run_name="smoke") as t:
        t.log_params({"lr": 1e-4, "batch_size": 8})
        t.log_metric("loss", 0.5, step=1)
        assert t.run_id is not None