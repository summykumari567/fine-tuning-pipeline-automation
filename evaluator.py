"""Evaluation: perplexity, win-rate vs base, task metrics."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import yaml

from src.tracking.mlflow_tracker import MLflowTracker

logger = logging.getLogger(__name__)


class Evaluator:
    def __init__(self, config_path: str | Path):
        with Path(config_path).open() as f:
            self.cfg = yaml.safe_load(f)

    def run(self) -> dict[str, Any]:
        cfg = self.cfg
        metrics_to_run = set(cfg.get("metrics", ["perplexity"]))
        results: dict[str, Any] = {}

        with MLflowTracker(
            experiment=cfg.get("mlflow_experiment", "ft-pipeline"),
            run_name=cfg.get("mlflow_run_name", "evaluation"),
        ) as tracker:

            if "perplexity" in metrics_to_run:
                ppl = self._perplexity()
                results["perplexity"] = ppl
                tracker.log_metric("perplexity", ppl)

            if "win_rate" in metrics_to_run and cfg.get("judge", {}).get("enabled"):
                wr = self._win_rate()
                results["win_rate"] = wr
                tracker.log_metric("win_rate", wr)

            if "task_accuracy" in metrics_to_run:
                acc = self._task_accuracy()
                results["task_accuracy"] = acc
                tracker.log_metric("task_accuracy", acc)

            out_path = Path(cfg.get("output_report", "eval_report.json"))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2))
            tracker.log_artifact(str(out_path))

        logger.info("Eval results: %s", results)
        return results

    def _load_model(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.cfg["base_model"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            self.cfg["base_model"], torch_dtype=torch.bfloat16, device_map="auto"
        )
        model = PeftModel.from_pretrained(base, self.cfg["adapter_path"])
        model.eval()
        return model, tok

    def _perplexity(self) -> float:
        import torch
        from datasets import load_dataset

        model, tok = self._load_model()
        ds = load_dataset("json", data_files=self.cfg["eval_dataset"], split="train")

        total_loss, total_tokens = 0.0, 0
        for ex in ds:
            text = ex.get("text") or ex.get("prompt", "")
            if not text:
                continue
            enc = tok(text, return_tensors="pt", truncation=True, max_length=2048)
            input_ids = enc.input_ids.to(model.device)
            with torch.no_grad():
                out = model(input_ids, labels=input_ids)
            n_tok = input_ids.numel()
            total_loss += out.loss.item() * n_tok
            total_tokens += n_tok

        return math.exp(total_loss / max(total_tokens, 1))

    def _win_rate(self) -> float:
        logger.warning("win_rate uses a placeholder judge. "
                       "Wire src/evaluation/evaluator.py:_win_rate to your API.")
        return 0.0

    def _task_accuracy(self) -> float:
        import torch
        from datasets import load_dataset

        model, tok = self._load_model()
        ds = load_dataset("json", data_files=self.cfg["eval_dataset"], split="train")
        gen_cfg = self.cfg.get("generation", {})

        correct, total = 0, 0
        for ex in ds:
            if "prompt" not in ex or "expected" not in ex:
                continue
            inputs = tok(ex["prompt"], return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=gen_cfg.get("max_new_tokens", 256),
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            gen = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            if ex["expected"].strip().lower() in gen.strip().lower():
                correct += 1
            total += 1

        return correct / max(total, 1)


def evaluate(config_path: str) -> dict:
    return Evaluator(config_path).run()