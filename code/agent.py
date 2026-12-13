"""Multi-turn Anthropic tool-calling Campaign Agent with verify_plan self-correction and trace recording."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import RuntimeConfig
from db import CampaignDB
from llm_client import AnthropicClient
from prompts import SYSTEM_PROMPT, build_user_prompt
from tools import AGENT_TOOLS, ToolDispatcher, serialize_tool_result
from verifier import verify_plan


def _clean_number(val: Any) -> Any:
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, float):
        r = round(val, 2)
        if abs(r - round(r)) < 1e-9:
            return int(round(r))
        return r
    return val


_TOOL_XML_ARTIFACT_RE = re.compile(
    r"</?(?:anionale|rationale|invoke|parameter|function_calls|antml:[^>s]+)[^>]*>"
)
_TRAILING_XML_TAG_RE = re.compile(r"(?:s*</[a-zA-Z][a-zA-Z0-9_:-]*>)+s*$")


def strip_tool_xml_artifacts(obj: Any) -> Any:
    """Recursively remove stray model tool-call XML artifacts from plan strings."""
    if isinstance(obj, str):
        cleaned = _TOOL_XML_ARTIFACT_RE.sub("", obj)
        cleaned = _TRAILING_XML_TAG_RE.sub("", cleaned)
        return cleaned.strip()
    if isinstance(obj, list):
        return [strip_tool_xml_artifacts(v) for v in obj]
    if isinstance(obj, dict):
        return {k: strip_tool_xml_artifacts(v) for k, v in obj.items()}
    return obj


def normalize_plan_for_csv(case_id: str, plan: Dict[str, Any]) -> Dict[str, str]:
    """Convert a verified plan dict into exact CSV row fields (compact single-line JSON)."""
    clean_plan = strip_tool_xml_artifacts(plan)
    unalloc = _clean_number(float(clean_plan["unallocated_budget_usd"]))
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(clean_plan["allocations_json"], ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(unalloc),
        "decision_metrics_json": json.dumps(clean_plan["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            clean_plan["creative_recommendations_json"], ensure_ascii=False, separators=(",", ":")
        ),
        "comparisons_json": json.dumps(clean_plan["comparisons_json"], ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(clean_plan["evidence_refs_json"], ensure_ascii=False, separators=(",", ":")),
        "rationale": " ".join(str(clean_plan["rationale"]).splitlines()).strip(),
    }


def _extract_fallback_json_plan(text: str) -> Optional[Dict[str, Any]]:
    """Fallback parser if model emits raw JSON text instead of calling submit_campaign_plan."""
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        for part in parts:
            cand = part.strip()
            if cand.startswith("json"):
                cand = cand[4:].strip()
            if cand.startswith("{") and cand.endswith("}"):
                try:
                    obj = json.loads(cand)
                    if "allocations_json" in obj and "rationale" in obj:
                        return obj
                except json.JSONDecodeError:
                    continue
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if "allocations_json" in obj and "rationale" in obj:
                return obj
        except json.JSONDecodeError:
            pass
    return None


COMPLEX_QUESTION_MARKERS = (
    "crop",
    "storefront",
    "bundle",
    "unresolved",
    "worst-case",
    "worst case",
    "creative brief",
    "new creative",
    "borrow",
    "indivisible",
    "full-budget",
    "full budget",
    "reservation",
    "roster",
    "shared cap",
    "shared spend",
    "dashboard",
    "misrout",
    "pool",
    "placement review",
    "can go live",
    "timestamp",
    "opening shot",
    "opening scene",
    "silent",
    "visual",
    "artwork",
    "edition",
    "side-profile",
    "forward-facing",
    "start date",
    "review window",
    "settle in time",
    "engagement target",
    "contribution",
)


def select_case_model(
    *,
    db: CampaignDB,
    case_id: str,
    config: RuntimeConfig,
    routing: str = "auto",
) -> str:
    """Route ~160-185 hard multimodal/A/B/bundle/bounds/finance/calendar cases to Sonnet and routine SQL cases to Haiku (auto-escalating on verify fail or VLM call)."""
    if routing == "sonnet":
        return config.agent_model
    if routing == "haiku":
        return config.eval_model
    ctx = db.get_case_context(case_id)
    req = ctx["request"]
    flags = ctx["available_signal_flags"]
    q_low = req["question"].lower()

    # Always Sonnet for VLM/video-window, A/B tests, multi-delivery arms, dual >= secondary,
    # incentive/net_value/max_confirmed_outcomes with special constraints, or complex prose traps
    if (
        flags["has_ab_tests"]
        or flags["has_video_segments"]
        or bool(flags["multi_delivery_ad_scope_pairs"])
        or req["secondary_operator"] != "<="
        or req["incentive_cost_usd"] is not None
        or any(tok in q_low for tok in COMPLEX_QUESTION_MARKERS)
    ):
        return config.agent_model

    # Route active ad_limits with complex prose rules (indivisible blocks, signed finance terms, test slots/rosters/dates, visual/crop/trafficking handoffs) to Sonnet
    if flags["has_ad_limits"]:
        lim = db.get_ad_limits(case_id)
        for entry in lim["by_scope_ad"]:
            al = entry.get("active_limit")
            if al:
                reason_low = str(al.get("reason", "")).lower()
                if any(
                    k in reason_low
                    for k in (
                        "indivisible",
                        "no partial",
                        "crop",
                        "finance",
                        "contribution",
                        "slot",
                        "roster",
                        "handoff",
                        "traffick",
                        "edition",
                        "silent",
                        "profile",
                        "address",
                        "storefront",
                        "per arm",
                        "setup fee",
                    )
                ):
                    return config.agent_model

    return config.eval_model


class CampaignAgent:
    """Runs the multi-turn Claude tool-calling loop for one marketing request case."""

    def __init__(
        self,
        *,
        db: CampaignDB,
        llm_client: AnthropicClient,
        config: RuntimeConfig,
        media_index: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.config = config
        self.media_index = media_index or {}

    async def solve_case(
        self,
        case_id: str,
        *,
        traces_dir: Optional[Path] = None,
        routing: str = "auto",
    ) -> Dict[str, Any]:
        t_start = time.monotonic()
        req = self.db.get_request(case_id)
        active_model = select_case_model(db=self.db, case_id=case_id, config=self.config, routing=routing)
        dispatcher = ToolDispatcher(
            db=self.db,
            case_id=case_id,
            llm_client=self.llm_client,
            media_index=self.media_index,
        )

        messages: List[Dict[str, Any]] = [
            {"role": "user", "content": build_user_prompt(req)}
        ]
        trace_turns: List[Dict[str, Any]] = []
        usage_records: List[Dict[str, Any]] = []
        verify_failures = 0
        called_live_vlm = False
        final_plan: Optional[Dict[str, Any]] = None
        final_verification: Optional[Dict[str, Any]] = None

        max_turns = self.config.max_agent_turns
        for turn_idx in range(1, max_turns + 1):
            # Escalate to Sonnet automatically if Haiku failed verification OR invoked live VLM inspection
            turn_model = self.config.agent_model if (verify_failures > 0 or called_live_vlm) else active_model
            resp, usage = await self.llm_client.create_message(
                model=turn_model,
                system=SYSTEM_PROMPT,
                tools=AGENT_TOOLS,
                messages=messages,
                call_type="agent",
                case_id=case_id,
                max_tokens=4096,
                temperature=0.0,
                enable_cache=True,
            )
            usage_records.append(asdict(usage))

            assistant_blocks: List[Dict[str, Any]] = []
            tool_uses: List[Dict[str, Any]] = []
            text_parts: List[str] = []

            for blk in resp.content:
                btype = getattr(blk, "type", None)
                if btype == "text":
                    text_parts.append(blk.text)
                    assistant_blocks.append({"type": "text", "text": blk.text})
                elif btype == "tool_use":
                    tu = {
                        "type": "tool_use",
                        "id": blk.id,
                        "name": blk.name,
                        "input": blk.input,
                    }
                    assistant_blocks.append(tu)
                    tool_uses.append(tu)

            messages.append({"role": "assistant", "content": assistant_blocks})

            turn_record: Dict[str, Any] = {
                "turn": turn_idx,
                "stop_reason": resp.stop_reason,
                "assistant_text": "\n".join(text_parts).strip(),
                "tool_calls": [],
                "usage": asdict(usage),
            }

            if not tool_uses:
                # Model responded in text without tool call: check if it emitted raw JSON plan
                raw_text = "\n".join(text_parts).strip()
                cand = _extract_fallback_json_plan(raw_text)
                if cand is not None:
                    vres = verify_plan(case_id, cand, self.db)
                    final_verification = vres
                    turn_record["fallback_verify"] = vres
                    if vres["passed"]:
                        final_plan = cand
                        trace_turns.append(turn_record)
                        break
                    verify_failures += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your JSON plan failed verify_plan with errors:\n"
                                + "\n".join(f"- {e}" for e in vres["errors"])
                                + "\nFix every error and call `submit_campaign_plan`."
                            ),
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Please call `submit_campaign_plan` now with the verified 7-field campaign plan.",
                        }
                    )
                trace_turns.append(turn_record)
                continue

            # Execute tool calls requested in this turn
            tool_result_blocks: List[Dict[str, Any]] = []
            for tu in tool_uses:
                tname = tu["name"]
                tinput = tu["input"] if isinstance(tu["input"], dict) else {}
                try:
                    tresult = await dispatcher.dispatch(tname, tinput)
                except Exception as exc:
                    tresult = {"error": f"Tool {tname} raised {type(exc).__name__}: {exc}"}

                serialized = serialize_tool_result(tresult)
                turn_record["tool_calls"].append(
                    {
                        "id": tu["id"],
                        "name": tname,
                        "input": tinput,
                        "output_summary": serialized[:2000] + ("..." if len(serialized) > 2000 else ""),
                        "output_bytes": len(serialized),
                    }
                )
                tool_result_blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu["id"],
                        "content": serialized,
                    }
                )

                if tname == "inspect_creative_media":
                    called_live_vlm = True
                if tname == "submit_campaign_plan":
                    final_verification = tresult.get("verification")
                    if tresult.get("accepted"):
                        final_plan = dispatcher.accepted_plan
                    else:
                        verify_failures += 1

            trace_turns.append(turn_record)

            if final_plan is not None:
                break

            if verify_failures > self.config.max_verify_retries and turn_idx >= max_turns - 1:
                # Allow one last attempt on final turn
                pass

            messages.append({"role": "user", "content": tool_result_blocks})

        # If loop exhausted without accepted plan, capture last attempted submit_campaign_plan input if any
        if final_plan is None:
            for tr in reversed(trace_turns):
                for tc in reversed(tr["tool_calls"]):
                    if tc["name"] == "submit_campaign_plan":
                        final_plan = tc["input"]
                        final_verification = verify_plan(case_id, final_plan, self.db)
                        break
                if final_plan is not None:
                    break

        if final_plan is None:
            raise RuntimeError(f"Agent failed to produce any campaign plan for {case_id} within {max_turns} turns.")

        final_plan = strip_tool_xml_artifacts(final_plan)
        if final_verification is None:
            final_verification = verify_plan(case_id, final_plan, self.db)

        elapsed_ms = int((time.monotonic() - t_start) * 1000)
        csv_row = normalize_plan_for_csv(case_id, final_plan)

        total_cost = round(sum(u["cost_usd"] for u in usage_records), 8)
        total_in = sum(u["input_tokens"] for u in usage_records)
        total_cw = sum(u["cache_creation_input_tokens"] for u in usage_records)
        total_cr = sum(u["cache_read_input_tokens"] for u in usage_records)
        total_out = sum(u["output_tokens"] for u in usage_records)

        trace_obj = {
            "case_id": case_id,
            "campaign_id": req["campaign_id"],
            "as_of": req["as_of"],
            "dataset_kind": req["dataset_kind"],
            "model": usage_records[-1]["model"] if usage_records else active_model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_ms": elapsed_ms,
            "turns_used": len(trace_turns),
            "verify_failures": verify_failures,
            "verification": final_verification,
            "tools_invoked": [tc["name"] for tr in trace_turns for tc in tr["tool_calls"]],
            "usage_summary": {
                "calls": len(usage_records),
                "input_tokens": total_in,
                "cache_creation_input_tokens": total_cw,
                "cache_read_input_tokens": total_cr,
                "output_tokens": total_out,
                "cost_usd": total_cost,
            },
            "turns": trace_turns,
            "final_plan": final_plan,
            "csv_row": csv_row,
        }

        out_traces_dir = traces_dir or self.config.traces_dir
        out_traces_dir.mkdir(parents=True, exist_ok=True)
        trace_path = out_traces_dir / f"{case_id}.json"
        trace_path.write_text(json.dumps(trace_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        return trace_obj
