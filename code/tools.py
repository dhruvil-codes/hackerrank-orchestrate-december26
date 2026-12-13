"""Anthropic tool definitions and async dispatcher for the Campaign Agent."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from db import CampaignDB
from llm_client import AnthropicClient
from math_tools import compute_plan_math
from media_tools import inspect_creative_media
from verifier import verify_plan

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "get_case_context",
        "description": (
            "Retrieve the marketing request row, full campaign brief markdown, all case scopes "
            "(eligibility, spend caps, dimensions), and available_signal_flags showing whether "
            "ad_limits, ab_tests, video_segment_metrics, peer ads, or cited reference deliveries exist by as_of."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "The case_id from the request."}
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "get_deliveries_and_performance",
        "description": (
            "Query delivery_report, outcome_reports, and secondary_reports strictly at reported_on <= as_of. "
            "Excludes non-qualifying Operational dashboard exports/placeholders from controlling outcome reports, "
            "distinguishes funnel vs outcome stages and pending vs settled zero, surfaces ALL secondary metrics "
            "(including dual secondary metrics), and lists exact eligible_delivered_ad_scope_pairs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "The case_id from the request."}
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "get_ad_limits",
        "description": (
            "Query ad_limits strictly at reported_on <= as_of and partition per (scope_id, ad_id) into: "
            "active_limit (latest effective_on <= as_of), superseded_provisional_limits, and "
            "future_effective_limits (effective_on > as_of — NOT active today). Always read active_limit.reason "
            "verbatim for indivisible block quotes, signed finance contribution terms, test slot pricing/rosters/dates, "
            "crop rules, and visual/language trafficking handoffs."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "The case_id from the request."}
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "get_ab_tests",
        "description": (
            "Query completed ab_tests for this case with reported_on <= as_of. Returns assignment_method, "
            "changed_element, held_fixed, per-delivery and pooled arm metrics, and programmatic arm_diff_diagnostics "
            "flagging any hidden confounders (CTA, copy, media, video playback window, spend, scope, date)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "The case_id from the request."}
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "get_creatives_and_video_segments",
        "description": (
            "Retrieve ad copy, CTAs, media paths, pre-indexed VLM visual summaries, and video_segment_metrics "
            "(reported_on <= as_of) with exact MM:SS–MM:SS.s timestamps, retention %, CTA clicks per 100 starts, "
            "and served_playback_window [start_ms, end_ms]."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "The case_id from the request."},
                "include_peers": {
                    "type": "boolean",
                    "description": "Set true to also retrieve peer/competitor ads for this campaign_id.",
                    "default": False,
                },
            },
            "required": ["case_id"],
        },
    },
    {
        "name": "get_reference_delivery",
        "description": (
            "Look up an explicitly referenced peer or past campaign delivery_id (including case_id IS NULL peer scopes) "
            "strictly filtered by delivery_date <= as_of and reported_on <= as_of, to evaluate benchmark comparability."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "delivery_id": {"type": "string", "description": "Explicit delivery_id referenced in the request (e.g. delivery_1963)."},
                "case_id": {"type": "string", "description": "Current case_id (binds as_of cutoff)."},
            },
            "required": ["delivery_id", "case_id"],
        },
    },
    {
        "name": "inspect_creative_media",
        "description": (
            "Live multimodal VLM inspection on actual image pixels or ffmpeg-extracted video keyframes. "
            "Use whenever a case requires verifying an exact image crop (crop_top_pct / crop_bottom_pct / crop_box), "
            "a served video playback window ([start_ms, end_ms] from video_segment_metrics), or fine-grained visual/OCR "
            "verification (store addresses, edition text, poses, quantities, silent opening text, UI selectors)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ad_id": {"type": "string", "description": "The ad_id whose media asset to inspect."},
                "mode": {
                    "type": "string",
                    "enum": ["full", "crop", "video_window"],
                    "description": "Inspection mode.",
                    "default": "full",
                },
                "crop_top_pct": {
                    "type": "number",
                    "description": "Keep top N% of image height (e.g. 76) and also inspect the removed bottom strip.",
                },
                "crop_bottom_pct": {"type": "number", "description": "Keep bottom N% of image height."},
                "crop_box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Optional [left_pct, top_pct, right_pct, bottom_pct] in 0..100.",
                },
                "start_ms": {"type": "integer", "description": "Video window start in milliseconds."},
                "end_ms": {"type": "integer", "description": "Video window end in milliseconds."},
                "focus_question": {
                    "type": "string",
                    "description": "Specific visual/OCR question to answer from the exact pixels/frames.",
                },
            },
            "required": ["ad_id", "focus_question"],
        },
    },
    {
        "name": "compute_plan_math",
        "description": (
            "Deterministic Python calculator. Key param schemas:\n"
            "- greedy_allocate: {budget_usd, objective, scope_caps:{scope_id:cap}, shared_caps:{grp:cap}, candidates:[{ad_variant_id, scope_id, spend_usd, qualifying_outcomes, primary_value, scope_cap_usd, ad_cap_usd, shared_cap_group}]}\n"
            "- indivisible_block_forecast: {budget_usd, blocks:[{ad_variant_id, scope_id, quote_usd, hist_spend_usd, hist_outcomes, meets_secondary}]}\n"
            "- net_value_reservation: {budget_usd, options:[{ad_variant_id, scope_id, price_usd, hist_spend_usd, hist_outcomes, signed_contribution_usd, incentive_cost_usd, meets_secondary}]}\n"
            "- cohort_bounds: {adjudicated_failures, adjudicated_total, unresolved_count, limit_pct, operator}\n"
            "- bundle_optimizer: {budget_usd, account_limit_pct, per_market_limit_pct?, scope_caps?, ad_caps?, options:[{id, markets, allocations:[{ad_variant_id,scope_id,allocation_usd}], total_cost_usd, projected_outcomes, secondary_numerator, secondary_denominator, per_market_checks?}]}\n"
            "- test_feasibility: {available_for_test_usd, media_per_arm_usd|total_slot_cost_usd, setup_fee_usd?, start_date?, required_per_arm?, available_per_arm?, daily_per_arm?, review_days?, target_deadline?}\n"
            "- sensitivity_metrics: {secondary_numerator?, secondary_denominator?, secondary_limit_pct?, spend_usd?, qualifying_outcomes?}"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": [
                        "greedy_allocate",
                        "indivisible_block_forecast",
                        "net_value_reservation",
                        "cohort_bounds",
                        "bundle_optimizer",
                        "test_feasibility",
                        "sensitivity_metrics",
                    ],
                },
                "params": {
                    "type": "object",
                    "description": "Operation-specific numeric parameters matching the description above.",
                },
            },
            "required": ["operation", "params"],
        },
    },
    {
        "name": "submit_campaign_plan",
        "description": (
            "Submit the final 7-field campaign plan. Automatically runs verify_plan first: if any hard invariant fails, "
            "returns the exact errors so you can fix and re-submit; if all invariants pass, finalizes the case."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "allocations_json": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of {ad_variant_id, scope: {scope_id}, allocation_usd} for funded eligible placements (allocation_usd > 0).",
                },
                "unallocated_budget_usd": {
                    "type": "number",
                    "description": "Exact remaining rollout budget: budget_usd - sum(allocations_json). Do NOT subtract proposed test cost.",
                },
                "decision_metrics_json": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Every delivered (ad_id, scope_id) pair in eligible scopes with spend_usd, qualifying_outcomes, primary, secondary.",
                },
                "creative_recommendations_json": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Actionable creative edits/keeps/new-briefs (or [] if pure budget allocation with no creative question).",
                },
                "comparisons_json": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Completed A/B analyses (status='analyzed') and/or proposed follow-up tests (status='proposed'), or [].",
                },
                "evidence_refs_json": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of {source_id, detail} strictly from records with reported_on <= as_of.",
                },
                "rationale": {
                    "type": "string",
                    "description": "Concise plain-text explanation directly answering every sub-question in the request.",
                },
            },
            "required": [
                "allocations_json",
                "unallocated_budget_usd",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
                "rationale",
            ],
        },
    },
]


class ToolDispatcher:
    """Executes tool calls bound strictly to the active case_id and its as_of cutoff."""

    def __init__(
        self,
        *,
        db: CampaignDB,
        case_id: str,
        llm_client: Optional[AnthropicClient] = None,
        media_index: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.db = db
        self.case_id = case_id
        self.llm_client = llm_client
        self.media_index = media_index or {}
        self.accepted_plan: Optional[Dict[str, Any]] = None
        self.last_verify_result: Optional[Dict[str, Any]] = None

    async def dispatch(self, name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        # Always bind case_id to self.case_id so the model can never query a different case's as_of
        cid = self.case_id

        if name == "get_case_context":
            return self.db.get_case_context(cid)

        if name == "get_deliveries_and_performance":
            raw = self.db.get_deliveries_and_performance(cid)
            compact_delivs = []
            for d in raw["deliveries"]:
                dl = d["delivery"]
                co = d["controlling_outcome_report"]
                cs = d["controlling_secondary_report"]
                if not d["scope_eligible"]:
                    # Compact summary for ineligible scopes (excluded from decision_metrics_json)
                    entry = {
                        "delivery_id": dl["delivery_id"],
                        "scope_id": dl["scope_id"],
                        "scope_eligible": False,
                        "ad_id": dl["ad_id"],
                        "spend_usd": dl["spend_usd"],
                        "outcome_report_id": co["report_id"] if co else None,
                        "qualifying_outcomes": d["qualifying_outcomes"],
                        "primary_value": d["primary_computed"]["value"],
                        "primary_status": d["primary_computed"]["status"],
                        "secondary_report_id": cs["report_id"] if cs else None,
                        "secondary_value": d["secondary_computed"]["value"],
                        "secondary_meets_limit": d["secondary_computed"]["meets_limit"],
                    }
                    compact_delivs.append(entry)
                    continue
                entry = {
                    "delivery_id": dl["delivery_id"],
                    "scope_id": dl["scope_id"],
                    "scope_eligible": True,
                    "scope_max_spend_usd": d["scope_max_spend_usd"],
                    "ad_id": dl["ad_id"],
                    "delivery_date": dl["delivery_date"],
                    "historical_spend_usd": dl["spend_usd"],
                    "outcome_report_id": co["report_id"] if co else None,
                    "outcome_reported_on": co["reported_on"] if co else None,
                    "outcome_settles_on": co.get("settles_on") if co else None,
                    "outcome_definition": co.get("measurement_definition") if co else None,
                    "qualifying_outcomes": d["qualifying_outcomes"],
                    "primary": d["primary_computed"],
                    "secondary_report_id": cs["report_id"] if cs else None,
                    "secondary_reported_on": cs["reported_on"] if cs else None,
                    "secondary_settles_on": cs.get("settles_on") if cs else None,
                    "secondary": d["secondary_computed"],
                    "rates": d["historical_rates"],
                }
                if d["other_secondary_reports"]:
                    entry["other_secondary_reports"] = d["other_secondary_reports"]
                if d["non_qualifying_dashboard_reports"]:
                    entry["non_qualifying_dashboard_reports"] = [
                        {
                            "report_id": r["report_id"],
                            "count": r["count"],
                            "reported_on": r["reported_on"],
                            "definition": r.get("measurement_definition"),
                        }
                        for r in d["non_qualifying_dashboard_reports"]
                    ]
                if d["funnel_reports"]:
                    entry["funnel_reports"] = [
                        {"report_id": r["report_id"], "event": r["event"], "count": r["count"], "reported_on": r["reported_on"], "definition": r.get("measurement_definition")}
                        for r in d["funnel_reports"]
                    ]
                if d["superseded_outcome_reports"]:
                    entry["superseded_outcome_count"] = len(d["superseded_outcome_reports"])
                compact_delivs.append(entry)
            out = {
                "case_id": raw["case_id"],
                "as_of": raw["as_of"],
                "deliveries": compact_delivs,
                "eligible_delivered_ad_scope_pairs": raw["eligible_delivered_ad_scope_pairs"],
            }
            if raw["multi_delivery_pooled_summaries"]:
                out["multi_delivery_pooled_summaries"] = raw["multi_delivery_pooled_summaries"]
            return out

        if name == "get_ad_limits":
            return self.db.get_ad_limits(cid)

        if name == "get_ab_tests":
            return self.db.get_ab_tests(cid)

        if name == "get_creatives_and_video_segments":
            return self.db.get_creatives_and_video_segments(
                cid,
                include_peers=bool(tool_input.get("include_peers", False)),
                media_index=self.media_index,
            )

        if name == "get_reference_delivery":
            did = str(tool_input.get("delivery_id", "")).strip()
            if not did:
                return {"error": "delivery_id is required"}
            return self.db.get_reference_delivery(did, cid, media_index=self.media_index)

        if name == "inspect_creative_media":
            return await inspect_creative_media(
                db=self.db,
                llm_client=self.llm_client,
                ad_id=str(tool_input["ad_id"]),
                case_id=cid,
                mode=str(tool_input.get("mode", "full")),
                crop_top_pct=tool_input.get("crop_top_pct"),
                crop_bottom_pct=tool_input.get("crop_bottom_pct"),
                crop_box=tool_input.get("crop_box"),
                start_ms=tool_input.get("start_ms"),
                end_ms=tool_input.get("end_ms"),
                focus_question=str(tool_input.get("focus_question", "")),
                media_index=self.media_index,
            )

        if name == "compute_plan_math":
            return compute_plan_math(str(tool_input["operation"]), dict(tool_input.get("params") or {}))

        if name == "verify_plan":
            plan = dict(tool_input.get("plan") or {})
            res = verify_plan(cid, plan, self.db)
            self.last_verify_result = res
            return res

        if name == "submit_campaign_plan":
            plan = {
                "allocations_json": tool_input.get("allocations_json", []),
                "unallocated_budget_usd": tool_input.get("unallocated_budget_usd", 0),
                "decision_metrics_json": tool_input.get("decision_metrics_json", []),
                "creative_recommendations_json": tool_input.get("creative_recommendations_json", []),
                "comparisons_json": tool_input.get("comparisons_json", []),
                "evidence_refs_json": tool_input.get("evidence_refs_json", []),
                "rationale": tool_input.get("rationale", ""),
            }
            res = verify_plan(cid, plan, self.db)
            self.last_verify_result = res
            if res["passed"]:
                self.accepted_plan = plan
                return {"accepted": True, "verification": res}
            return {
                "accepted": False,
                "message": "Submission rejected by verify_plan. Fix ALL errors below and call submit_campaign_plan again.",
                "verification": res,
            }

        return {"error": f"Unknown tool: {name}"}


def serialize_tool_result(result: Dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
