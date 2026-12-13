"""Async Anthropic Messages API client with prompt caching, retries, and exact usage ledger."""

from __future__ import annotations

import asyncio
import inspect
import json
import random
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import anthropic

from config import RuntimeConfig, compute_cost_usd


@dataclass
class UsageRecord:
    timestamp: str
    provider: str
    model: str
    call_type: str  # vlm_index | agent | vlm_tool | evaluator
    case_id: str
    input_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int


class UsageLedger:
    """Thread-safe append-only JSONL ledger of every API call's tokens and cost."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.records: List[UsageRecord] = []

    def append(self, rec: UsageRecord) -> None:
        line = json.dumps(asdict(rec), ensure_ascii=False)
        with self._lock:
            self.records.append(rec)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    @staticmethod
    def load_all(path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def _mark_cache_control_on_tools(tools: Optional[Sequence[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Attach Anthropic ephemeral cache_control to the final tool definition so all tools cache."""
    if not tools:
        return None
    cloned = [dict(t) for t in tools]
    cloned[-1] = {**cloned[-1], "cache_control": {"type": "ephemeral"}}
    return cloned


def _mark_cache_control_on_system(system: Optional[str | List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Convert system prompt string into cached text block."""
    if not system:
        return None
    if isinstance(system, str):
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    blocks = [dict(b) for b in system]
    if blocks:
        blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
    return blocks


def _mark_cache_control_on_messages(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Cache the latest prior user/tool_result turn in multi-turn loops for maximum cache hit rate."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            clean_blocks = []
            for blk in content:
                if isinstance(blk, dict):
                    b = {k: v for k, v in blk.items() if k != "cache_control"}
                    clean_blocks.append(b)
                else:
                    clean_blocks.append(blk)
            out.append({"role": msg["role"], "content": clean_blocks})
        else:
            out.append({"role": msg["role"], "content": content})

    # Place a single ephemeral breakpoint ONLY on the first tool_result user turn (index 2)
    # when conversation has >= 3 messages so Turn 1 retrieval results are cached for Turns 2..N
    # without paying 1.25x cache-write surcharge on one-shot final turns.
    if len(out) >= 3 and out[2]["role"] == "user":
        c = out[2]["content"]
        if isinstance(c, str):
            out[2]["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
        elif isinstance(c, list) and c and isinstance(c[-1], dict):
            c[-1] = {**c[-1], "cache_control": {"type": "ephemeral"}}
    return out


class AnthropicClient:
    """Async Anthropic client with prompt caching, retry backoff, fallback model, and ledger."""

    def __init__(
        self,
        config: RuntimeConfig,
        ledger: Optional[UsageLedger] = None,
        max_concurrent_requests: Optional[int] = None,
    ) -> None:
        self.config = config
        self.ledger = ledger or UsageLedger(config.usage_ledger_path)
        self._semaphore = asyncio.Semaphore(max_concurrent_requests or max(config.agent_concurrency, config.eval_concurrency, 6))
        self._client: Optional[anthropic.AsyncAnthropic] = None

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            if not self.config.anthropic_api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Export ANTHROPIC_API_KEY or place it in .env / /home/factory-user/.anthropic_env."
                )
            self._client = anthropic.AsyncAnthropic(
                api_key=self.config.anthropic_api_key,
                max_retries=0,  # handled explicitly below for custom backoff & logging
                timeout=120.0,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def create_message(
        self,
        *,
        model: str,
        messages: Sequence[Dict[str, Any]],
        call_type: str,
        case_id: str,
        system: Optional[str | List[Dict[str, Any]]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        tool_choice: Optional[Dict[str, Any]] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        enable_cache: bool = True,
        max_attempts: int = 6,
    ) -> Tuple[anthropic.types.Message, UsageRecord]:
        """Call Anthropic Messages API with prompt caching, retries, and usage ledger logging."""
        client = self._get_client()
        active_model = model

        kwargs: Dict[str, Any] = {
            "max_tokens": max_tokens,
            "messages": _mark_cache_control_on_messages(messages) if enable_cache else list(messages),
        }
        if "temperature" in inspect.signature(client.messages.create).parameters:
            kwargs["temperature"] = temperature
        if system is not None:
            kwargs["system"] = _mark_cache_control_on_system(system) if enable_cache else system
        if tools:
            kwargs["tools"] = _mark_cache_control_on_tools(tools) if enable_cache else list(tools)
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            try:
                async with self._semaphore:
                    response = await client.messages.create(model=active_model, **kwargs)
                latency_ms = int((time.monotonic() - t0) * 1000)

                usage = response.usage
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                cw_tok = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
                cr_tok = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                cost = compute_cost_usd(active_model, in_tok, cw_tok, cr_tok, out_tok)

                rec = UsageRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    provider="anthropic",
                    model=active_model,
                    call_type=call_type,
                    case_id=case_id,
                    input_tokens=in_tok,
                    cache_creation_input_tokens=cw_tok,
                    cache_read_input_tokens=cr_tok,
                    output_tokens=out_tok,
                    cost_usd=round(cost, 8),
                    latency_ms=latency_ms,
                )
                self.ledger.append(rec)
                return response, rec

            except anthropic.NotFoundError as exc:
                # Model alias not enabled on account: fall back once to configured fallback model
                if active_model != self.config.fallback_model and "sonnet" in active_model.lower():
                    active_model = self.config.fallback_model
                    last_err = exc
                    continue
                raise

            except (
                anthropic.RateLimitError,
                anthropic.InternalServerError,
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
            ) as exc:
                last_err = exc
                if attempt >= max_attempts:
                    raise
                base_wait = min(45.0, (2.0 ** (attempt - 1)) * 1.5)
                jitter = random.uniform(0.2, 1.2)
                await asyncio.sleep(base_wait + jitter)

            except anthropic.APIStatusError as exc:
                if exc.status_code in (429, 500, 502, 503, 504, 529):
                    last_err = exc
                    if attempt >= max_attempts:
                        raise
                    base_wait = min(45.0, (2.0 ** (attempt - 1)) * 1.5)
                    jitter = random.uniform(0.2, 1.2)
                    await asyncio.sleep(base_wait + jitter)
                else:
                    raise

        assert last_err is not None
        raise last_err
