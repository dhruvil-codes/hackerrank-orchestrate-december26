"""Configuration, paths, model defaults, and exact Anthropic pricing table."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
MEDIA_DIR = DATASET_DIR / "media"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"

CACHE_DIR = CODE_DIR / "cache"
MEDIA_INDEX_PATH = CACHE_DIR / "media_index.json"
VLM_LIVE_CACHE_PATH = CACHE_DIR / "vlm_live_cache.json"

TRACES_DIR = CODE_DIR / "traces"
CHECKPOINTS_DIR = CODE_DIR / "checkpoints"
EVALUATION_DIR = CODE_DIR / "evaluation"
USAGE_LEDGER_PATH = TRACES_DIR / "usage_ledger.jsonl"

DEFAULT_AGENT_MODEL = "claude-sonnet-4-6"
DEFAULT_FALLBACK_MODEL = "claude-sonnet-4-6"
DEFAULT_VLM_MODEL = "claude-sonnet-4-6"
DEFAULT_EVAL_MODEL = "claude-haiku-4-5-20251001"

# Anthropic API pricing in USD per 1,000,000 tokens:
# (input, cache_write_5m, cache_read, output)
ANTHROPIC_PRICING_PER_MTOK: Dict[str, Tuple[float, float, float, float]] = {
    "claude-sonnet-4-6": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-4-5-20250929": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-4-5": (3.00, 3.75, 0.30, 15.00),
    "claude-sonnet-4-20250514": (3.00, 3.75, 0.30, 15.00),
    "claude-haiku-4-5-20251001": (1.00, 1.25, 0.10, 5.00),
    "claude-haiku-4-5": (1.00, 1.25, 0.10, 5.00),
    "claude-3-5-haiku-20241022": (0.80, 1.00, 0.08, 4.00),
    "claude-opus-4-6": (5.00, 6.25, 0.50, 25.00),
    "claude-opus-4-5": (5.00, 6.25, 0.50, 25.00),
}


def get_model_pricing(model: str) -> Tuple[float, float, float, float]:
    """Return (input, cache_write, cache_read, output) USD per 1M tokens."""
    if model in ANTHROPIC_PRICING_PER_MTOK:
        return ANTHROPIC_PRICING_PER_MTOK[model]
    lower = model.lower()
    if "haiku" in lower:
        return (1.00, 1.25, 0.10, 5.00)
    if "opus" in lower:
        return (5.00, 6.25, 0.50, 25.00)
    return (3.00, 3.75, 0.30, 15.00)


def compute_cost_usd(
    model: str,
    input_tokens: int,
    cache_creation_input_tokens: int,
    cache_read_input_tokens: int,
    output_tokens: int,
) -> float:
    """Compute exact USD cost for a single Anthropic Messages API call."""
    p_in, p_cw, p_cr, p_out = get_model_pricing(model)
    return (
        input_tokens * p_in
        + cache_creation_input_tokens * p_cw
        + cache_read_input_tokens * p_cr
        + output_tokens * p_out
    ) / 1_000_000.0


def load_env_files() -> None:
    """Load key=value pairs from local .env files without overwriting existing env vars."""
    candidates = [
        REPO_ROOT / ".env",
        CODE_DIR / ".env",
        Path("/home/factory-user/.anthropic_env"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue


@dataclass
class RuntimeConfig:
    anthropic_api_key: str
    agent_model: str
    fallback_model: str
    vlm_model: str
    eval_model: str
    agent_concurrency: int
    eval_concurrency: int
    max_agent_turns: int
    max_verify_retries: int
    dataset_dir: Path
    traces_dir: Path
    checkpoints_dir: Path
    usage_ledger_path: Path

    @classmethod
    def from_env(
        cls,
        agent_model: str | None = None,
        vlm_model: str | None = None,
        eval_model: str | None = None,
        concurrency: int | None = None,
        dataset_dir: Path | None = None,
    ) -> "RuntimeConfig":
        load_env_files()
        return cls(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY", "").strip(),
            agent_model=agent_model or os.environ.get("AGENT_MODEL") or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_AGENT_MODEL,
            fallback_model=os.environ.get("AGENT_FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL,
            vlm_model=vlm_model or os.environ.get("VLM_MODEL") or agent_model or os.environ.get("AGENT_MODEL") or DEFAULT_VLM_MODEL,
            eval_model=eval_model or os.environ.get("EVAL_MODEL") or DEFAULT_EVAL_MODEL,
            agent_concurrency=concurrency or int(os.environ.get("AGENT_CONCURRENCY", "6")),
            eval_concurrency=int(os.environ.get("EVAL_CONCURRENCY", "10")),
            max_agent_turns=int(os.environ.get("MAX_AGENT_TURNS", "10")),
            max_verify_retries=int(os.environ.get("MAX_VERIFY_RETRIES", "3")),
            dataset_dir=dataset_dir or DATASET_DIR,
            traces_dir=TRACES_DIR,
            checkpoints_dir=CHECKPOINTS_DIR,
            usage_ledger_path=USAGE_LEDGER_PATH,
        )
