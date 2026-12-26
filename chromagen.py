"""Shared inference and color-metric utilities for ChromaGen."""

from __future__ import annotations

import math
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HEX_PATTERN = re.compile(r"(?<![0-9A-Fa-f])#([0-9A-Fa-f]{8}|[0-9A-Fa-f]{6})(?![0-9A-Fa-f])")


def load_model(model_path: str | Path):
    """Load a locally saved fine-tuned checkpoint (not the base model)."""
    model_path = Path(model_path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found: {model_path}. "
            "Set CHROMAGEN_MODEL_PATH to the directory created by trainer.save_model()."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


def generate_color(description: str, tokenizer, model, max_new_tokens: int = 32) -> str:
    """Generate the model's raw completion for a natural-language color prompt."""
    description = description.strip()
    if not description:
        raise ValueError("Enter a non-empty color description.")

    messages = [{"role": "user", "content": description}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    model.config.use_cache = True
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    completion_ids = output_ids[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def extract_hex(text: str) -> str | None:
    """Return RGB from a six-digit RGB or eight-digit RGBA hex code."""
    match = HEX_PATTERN.search(text)
    if not match:
        return None
    # CSS-style #RRGGBBAA: discard the trailing alpha channel for RGB metrics/swatches.
    return f"#{match.group(1)[:6].upper()}"


def hex_to_lab(hex_color: str) -> tuple[float, float, float]:
    """Convert #RRGGBB to CIELAB (D65), for a simple Delta-E 1976 metric."""
    match = re.fullmatch(r"#?([0-9A-Fa-f]{6})", hex_color.strip())
    if not match:
        raise ValueError(f"Expected a six-digit RGB hex color, got {hex_color!r}")

    value = match.group(1)
    channels = [int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linearize(c) for c in channels)

    # sRGB to CIE XYZ, D65 reference white.
    x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
    y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
    z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883

    delta = 6 / 29

    def lab_f(component: float) -> float:
        return component ** (1 / 3) if component > delta**3 else component / (3 * delta**2) + 4 / 29

    fx, fy, fz = lab_f(x), lab_f(y), lab_f(z)
    return (116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz))


def delta_e_76(predicted_hex: str, reference_hex: str) -> float:
    """Compute Euclidean CIELAB distance (Delta-E 1976)."""
    predicted = hex_to_lab(predicted_hex)
    reference = hex_to_lab(reference_hex)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(predicted, reference)))
