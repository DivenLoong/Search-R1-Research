"""Quantized and full-precision model loading with mandatory left-padding."""

from __future__ import annotations

import torch
import transformers


def load_generator(model_dir: str, precision: str = "4bit"):
    """Load a Search-R1 causal LM generator with left-padding enforced.

    Args:
        model_dir: Path or HuggingFace ID of the checkpoint.
        precision: One of '4bit' (NF4, ~2.0 GB for 3B), '8bit' (~3.1 GB for 3B),
            or 'bf16' (~5.85 GB for 3B; exceeds 8 GB VRAM during 4-turn rollouts).
    """
    if precision not in {"4bit", "8bit", "bf16"}:
        raise ValueError(f"Unsupported precision: {precision}")

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # Decoder-only batched generation must use left padding so next-token logits
    # align at the right boundary across variable-length prompts.
    tokenizer.padding_side = "left"

    kwargs: dict = {"device_map": "auto", "trust_remote_code": True}
    if precision == "4bit":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    elif precision == "8bit":
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
    model.eval()
    return tokenizer, model
