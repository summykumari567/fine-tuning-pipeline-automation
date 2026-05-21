"""Direct Preference Optimization on top of an SFT LoRA adapter."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from datasets import load_dataset

from src.tracking.mlflow_tracker import MLflowTracker

logger = logging.getLogger(__name__)


class DPOTrainerRunner:
    def __init__(self, config_path: str | Path):
        with Path(config_path).open() as f:
            self.cfg = yaml.safe_load(f)
        self.config_path = str(config_path)

    def train(self) -> str:
        import torch
        from peft import LoraConfig, PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer

        cfg = self.cfg
        output_dir = Path(cfg["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        logger.info("Loading base model: %s", cfg["base_model"])
        base = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        policy = PeftModel.from_pretrained(
            base, cfg["sft_adapter_path"], is_trainable=True
        )

        ds = load_dataset("json", data_files=cfg["preference_dataset"], split="train")
        ds = ds.train_test_split(test_size=0.05, seed=42)

        peft_config = LoraConfig(
            r=cfg.get("lora_r", 16),
            lora_alpha=cfg.get("lora_alpha", 32),
            lora_dropout=cfg.get("lora_dropout", 0.05),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ) if cfg.get("use_peft", True) else None

        dpo_args = DPOConfig(
            output_dir=str(output_dir),
            beta=cfg.get("beta", 0.1),
            loss_type=cfg.get("loss_type", "sigmoid"),
            label_smoothing=cfg.get("label_smoothing", 0.0),
            max_length=cfg.get("max_length", 2048),
            max_prompt_length=cfg.get("max_prompt_length", 1024),
            num_train_epochs=cfg.get("num_train_epochs", 1),
            per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
            gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 16),
            learning_rate=cfg.get("learning_rate", 5e-7),
            lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=cfg.get("warmup_ratio", 0.1),
            optim=cfg.get("optim", "adamw_torch_fused"),
            bf16=cfg.get("bf16", True),
            gradient_checkpointing=cfg.get("gradient_checkpointing", True),
            eval_strategy=cfg.get("eval_strategy", "steps"),
            eval_steps=cfg.get("eval_steps", 100),
            save_strategy=cfg.get("save_strategy", "steps"),
            save_steps=cfg.get("save_steps", 200),
            save_total_limit=cfg.get("save_total_limit", 2),
            logging_steps=cfg.get("logging_steps", 10),
            report_to=["mlflow"],
        )

        with MLflowTracker(
            experiment=cfg.get("mlflow_experiment", "ft-pipeline"),
            run_name=cfg.get("mlflow_run_name", "dpo_align"),
        ) as tracker:
            tracker.log_params({k: v for k, v in cfg.items()
                                if isinstance(v, (str, int, float, bool))})
            tracker.log_artifact(self.config_path)

            trainer = DPOTrainer(
                model=policy,
                ref_model=None,
                args=dpo_args,
                train_dataset=ds["train"],
                eval_dataset=ds["test"],
                tokenizer=tokenizer,
                peft_config=peft_config,
            )
            trainer.train()
            trainer.save_model(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
            tracker.log_artifacts(str(output_dir), artifact_path="dpo_adapter")

        logger.info("DPO training complete → %s", output_dir)
        return str(output_dir)


def train_dpo(config_path: str) -> str:
    return DPOTrainerRunner(config_path).train()