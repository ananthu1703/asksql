"""Load the fine-tuned model once and turn questions into SQL."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from .prompt import extract_sql, messages

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = os.environ.get("ASKSQL_MODEL", str(ROOT / "models/asksql-1.5b-selftrain"))


@lru_cache(maxsize=1)
def _load():
    from mlx_lm import load

    return load(MODEL_PATH)


def _generate(model, tok, schema: str, questions: list[str], batch_size: int) -> list[str]:
    from mlx_lm import batch_generate

    prompts = [tok.encode(tok.apply_chat_template(messages(schema, q), add_generation_prompt=True, tokenize=False),
                          add_special_tokens=False) for q in questions]
    out: list[str] = []
    for i in range(0, len(prompts), batch_size):
        out += batch_generate(model, tok, prompts[i:i + batch_size], max_tokens=256).texts
    return [extract_sql(t) for t in out]


def generate_sql(schema: str, questions: list[str], batch_size: int = 16) -> list[str]:
    """The fused model at MODEL_PATH. Used by the evaluation scripts."""
    model, tok = _load()
    return _generate(model, tok, schema, questions, batch_size)


# --- Demo: one base model, with the LoRA weights of each training stage swapped in ------------------
# Three fused 1.5B models would take about 9 GB. Swapping 42 MB adapters keeps it to one model in memory.

BASE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
VARIANTS = {
    "base": ("Base model", None),
    "finetuned": ("Fine-tuned", "adapters/r16-ex3"),
    "selftrained": ("Self-trained", "adapters/selftrain"),
}
DEFAULT_VARIANT = "selftrained"
_active = {"variant": None}


@lru_cache(maxsize=1)
def _load_switchable():
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    model, tok = load(BASE_MODEL, adapter_path=str(ROOT / VARIANTS[DEFAULT_VARIANT][1]))
    weights = {name: list(mx.load(str(ROOT / path / "adapters.safetensors")).items())
               for name, (_, path) in VARIANTS.items() if path}
    # LoRA adds scale * (x @ A) @ B to each layer, so a zero B gives back the base model exactly.
    weights["base"] = [(k, mx.zeros_like(v)) for k, v in tree_flatten(model.parameters()) if k.endswith(".lora_b")]
    # Materialise everything now. MLX streams belong to the thread that made them, and requests are
    # served from worker threads, so the swap below must not need any new computation.
    mx.eval([v for w in weights.values() for _, v in w])
    _active["variant"] = DEFAULT_VARIANT
    return model, tok, weights


def generate_sql_as(variant: str, schema: str, questions: list[str], batch_size: int = 16) -> list[str]:
    """Generate with one training stage: 'base', 'finetuned' or 'selftrained'."""
    model, tok, weights = _load_switchable()
    if _active["variant"] != variant:
        model.load_weights(weights[variant], strict=False)
        _active["variant"] = variant
    return _generate(model, tok, schema, questions, batch_size)
