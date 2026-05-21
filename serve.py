"""FastAPI inference server."""

from __future__ import annotations

import logging
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

app = FastAPI(title="Fine-Tuning Pipeline — Inference", version="0.1.0")
_state: dict[str, Any] = {"model": None, "tokenizer": None}


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(256, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    do_sample: bool = True


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    completion_tokens: int


def _load():
    if _state["model"] is not None:
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = os.getenv("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    adapter   = os.getenv("ADAPTER_PATH", "runs/exp_001/dpo_adapter")

    logger.info("Loading base=%s adapter=%s", base_model, adapter)
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model = PeftModel.from_pretrained(base, adapter) if os.path.exists(adapter) else base
    model.eval()

    _state["model"] = model
    _state["tokenizer"] = tok


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state["model"] is not None}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    try:
        _load()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load error: {e}")

    import torch
    model, tok = _state["model"], _state["tokenizer"]

    inputs = tok(req.prompt, return_tensors="pt").to(model.device)
    prompt_len = inputs.input_ids.shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.do_sample,
            pad_token_id=tok.pad_token_id,
        )

    completion_ids = out[0][prompt_len:]
    text = tok.decode(completion_ids, skip_special_tokens=True)

    return GenerateResponse(
        text=text,
        prompt_tokens=prompt_len,
        completion_tokens=int(completion_ids.numel()),
    )