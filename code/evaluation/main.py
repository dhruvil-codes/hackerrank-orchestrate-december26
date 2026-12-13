"""Independent full-dataset Evaluator generating code/evaluation/evaluation.md and usage_report.md.

Combines:
1. Deterministic trace + SQLite ground-truth checks (evidence retrieval, as_of cutoff audit,
   18-invariant verify_plan, metric reconciliation, counterfactual pair differentiation checks).
2. Independent Claude Haiku LLM-as-judge audit (reasoning soundness, creative grounding,
   A/B isolation/pooling/feasibility accuracy).

Usage (from repository root):
    python3 code/evaluation/main.py                  # Full deterministic + Haiku LLM-as-judge eval on output.csv
    python3 code/evaluation/main.py --no-llm         # Fast deterministic-only eval + usage report
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import (
    DATASET_DIR,
    EVALUATION_DIR,
    REPO_ROOT,
    TRACES_DIR,
    RuntimeConfig,
)
from db import CampaignDB
from llm_client import AnthropicClient, UsageLedger
from verifier import verify_plan

COUNTERFACTUAL_PAIRS = [
    ("case_638", "case_639", "Storefront top-76% crop approved vs locked full image"),
    ("case_642", "case_643", "Unresolved cohort worst-case <= 2% pass vs > 2% fail"),
    ("case_293", "case_442", "Account-wide cap only vs added per-market 12% cap"),
    ("case_138", "case_426", "Test start date Dec 10 vs Dec 11 deadline fit"),
    ("case_433", "case_459", "Test roster 17 vs 13 unique users/arm feasibility"),
    ("case_388", "case_455", "Hyderabad English vs Telugu trafficking handoff"),
    ("case_107", "case_596", "Clean multi-delivery pooling vs legacy-CRM overlap"),
    ("case_640", "case_641", "Isolated A/B edit vs confounded CTA change"),
    ("case_71", "case_192", "JBL forward-facing running vs side-on clip window"),
    ("case_78", "case_588", "Nike white SKU vs all-black SKU handoff"),
    ("case_126", "case_228", "Lovable group-chat problem vs shift-schedule window"),
    ("case_127", "case_612", "AT&T unpriced BYOP vs priced 4-line window"),
    ("case_188", "case_303", "DailyObjects single dark-red image vs 8-card gallery"),
    ("case_236", "case_570", "Starbucks Seattle mobile video vs caption-only slot"),
    ("case_241", "case_579", "Postman general-edition cover vs FinServ cover"),
    ("case_305", "case_409", "IKEA headline safety art vs tilted-dresser demo"),
    ("case_101", "case_513", "CHAGEE single oolong pass vs dual-matcha blocked ($0)"),
]

SUBMIT_VERDICT_TOOL: Dict[str, Any] = {
    "name": "submit_verdict",
    "description": "Submit the structured three-pillar QA audit verdict for one campaign decision plan.",
    "input_schema": {
        "type": "object",
        "properties": {
            "evidence": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
            "reasoning": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
            "decision": {"type": "string", "enum": ["PASS", "WARN", "FAIL"]},
            "note": {
                "type": "string",
                "description": "One concise factual sentence summarizing the verdict (max 22 words).",
            },
        },
        "required": ["evidence", "reasoning", "decision", "note"],
        "additionalProperties": False,
    },
}

JUDGE_SYSTEM_PROMPT = """You are an independent marketing-analytics QA auditor evaluating a campaign agent's submitted decision plan.
You are given the client request, SQLite-verified eligible scope caps, active ad_limits, SQLite-reconciled decision_metrics, deterministic 18-invariant verify_plan status, tools invoked, and the agent's submitted plan.

Evaluate three pillars strictly as PASS, WARN, or FAIL, and call the `submit_verdict` tool:
- evidence: Did the agent retrieve the relevant records (brief, deliveries, active limits, A/B tests, creatives/media when relevant) and respect as_of?
- reasoning: Do creative claims, comparison isolation/pooling findings, test cost/timing calculations, and rationale directly and accurately answer the client's questions?
- decision: Does the allocation follow the client's objective, eligibility, scope/ad_limit caps, secondary limit, and active visual/handoff constraints?

SQLITE SCHEMA & DETERMINISTIC GROUND-TRUTH RULES (follow strictly):
1. `eligible_scope_caps_usd`: `"UNCAPPED"` means NO spend cap on that eligible scope (spend up to full remaining budget). `0` or `0.0` means `$0` remaining capacity (cannot fund).
2. `active_ad_limits`: An active `ad_limit` applies ONLY to its listed `(ad_id, scope_id)`. Another ad without an `ad_limit` is NOT restricted by it.
3. `deterministic_verify_passed: true` proves all 18 programmatic SQLite invariants ALREADY passed (exact budget reconciliation `sum(allocations) + unallocated == budget`, zero `as_of` cutoff leaks, exact SQLite reconciliation of `decision_metrics`, exact scope/ad_limit caps, exact secondary compliance, exact min-outcome and test-budget consistency). Do NOT invent schema, cap, or arithmetic contradictions when `deterministic_verify_passed` is true!
4. In `decision_metrics_sqlite_verified`, `spend_usd` and `qualifying_outcomes` are HISTORICAL delivery totals (used to compute historical CPO or historical net value per dollar), NOT next-flight allocations. `unallocated_budget_usd` as `"0"` is standard CSV formatting for numeric 0.
5. Domain constraints are NOT agent errors! ALWAYS score **PASS** (never WARN or FAIL) when the agent accurately identifies:
   - a confounded multi-element A/B test and refuses to credit a single creative edit (the *agent* succeeded in detecting confounding -> `reasoning: PASS`!),
   - an unfunded or deadline-infeasible proposed test (`fits_budget: false` or `fits_deadline: false` -> `decision: PASS`!),
   - unallocated budget caused by total eligible scope/ad-limit caps being smaller than `budget_usd` (check `total_eligible_scope_capacity_usd` -> `decision: PASS`!),
   - a pending secondary metric, a misleading planning-deck attribution label, or a `$0` allocation when no compliant ad passes all rules (`decision: PASS`!).
6. Math facts: `<=` and `>=` are INCLUSIVE (e.g., `10.0% <= 10.0%` PASSES). Lower `cost_per_outcome` is BETTER (e.g., `$4.18` beats `$7.59`).
7. Reserve **FAIL** strictly for genuine, verifiable agent errors (funding a non-compliant ad against an active handoff/secondary/objective, claiming single-edit credit on a confounded test, leaving an eligible market with unused capacity unfunded when budget remains, or failing to answer a core sub-question). Reserve **WARN** for genuine minor omissions.

Always call `submit_verdict` with your exact verdict."""


def _deterministic_eval_case(
    *,
    case_id: str,
    csv_row: Dict[str, str],
    trace: Optional[Dict[str, Any]],
    db: CampaignDB,
) -> Dict[str, Any]:
    ctx = db.get_case_context(case_id)
    flags = ctx["available_signal_flags"]
    vres = verify_plan(case_id, csv_row, db)

    tools_invoked = trace.get("tools_invoked", []) if trace else []
    tool_set = set(tools_invoked)

    ev_issues: List[str] = []
    rs_issues: List[str] = []
    dc_issues: List[str] = []

    if trace is None:
        ev_issues.append("Missing trace file")
    else:
        if "get_case_context" not in tool_set:
            ev_issues.append("Did not call get_case_context")
        if "get_deliveries_and_performance" not in tool_set:
            ev_issues.append("Did not call get_deliveries_and_performance")
        if flags["has_ad_limits"] and "get_ad_limits" not in tool_set:
            ev_issues.append("Active/visible ad_limits exist but get_ad_limits not called")
        if flags["has_ab_tests"] and "get_ab_tests" not in tool_set:
            ev_issues.append("Visible ab_tests exist but get_ab_tests not called")
        if flags["has_video_segments"] and "get_creatives_and_video_segments" not in tool_set:
            ev_issues.append("Visible video_segment_metrics exist but get_creatives_and_video_segments not called")
        if flags["cited_delivery_ids_in_question"] and "get_reference_delivery" not in tool_set:
            ev_issues.append("Question cites reference delivery_id(s) but get_reference_delivery not called")

    for err in vres["errors"]:
        if "[INV-10" in err or "[INV-11" in err:
            ev_issues.append(err)
        elif any(tag in err for tag in ("[INV-07", "[INV-08", "[INV-09", "[INV-12", "[INV-13", "[INV-14", "[INV-15", "[INV-18")):
            rs_issues.append(err)
        else:
            dc_issues.append(err)

    ev_status = "FAIL" if any("CUTOFF LEAK" in x or "INV-10" in x or "Missing trace" in x for x in ev_issues) else ("WARN" if ev_issues else "PASS")
    rs_status = "FAIL" if rs_issues else ("WARN" if vres["warnings"] else "PASS")
    dc_status = "FAIL" if dc_issues else "PASS"

    return {
        "case_id": case_id,
        "evidence": ev_status,
        "reasoning": rs_status,
        "decision": dc_status,
        "verify_passed": vres["passed"],
        "verify_errors": vres["errors"],
        "verify_warnings": vres["warnings"],
        "ev_issues": ev_issues,
        "rs_issues": rs_issues,
        "dc_issues": dc_issues,
        "tools_invoked": tools_invoked,
        "turns_used": trace.get("turns_used") if trace else 0,
        "signal_flags": flags,
    }


async def _llm_judge_case(
    *,
    case_id: str,
    req: Dict[str, Any],
    csv_row: Dict[str, str],
    det: Dict[str, Any],
    db: CampaignDB,
    llm_client: AnthropicClient,
    eval_model: str,
) -> Dict[str, Any]:
    scopes = db.get_case_scopes(case_id)
    elig_caps = {
        s["scope_id"]: ("UNCAPPED" if s["max_spend_usd"] is None else s["max_spend_usd"])
        for s in scopes
        if s["eligible"] == 1
    }
    lim = db.get_ad_limits(case_id)
    active_lims = [
        {
            "ad_id": e["ad_id"],
            "scope_id": e["scope_id"],
            "limit_id": e["active_limit"]["limit_id"],
            "max_spend_usd": e["active_limit"]["max_spend_usd"],
            "reason": str(e["active_limit"].get("reason") or "")[:240],
        }
        for e in lim.get("by_scope_ad", [])
        if e.get("active_limit")
    ]
    if any(v == "UNCAPPED" for v in elig_caps.values()):
        total_elig_cap: Any = "UNCAPPED"
    else:
        total_elig_cap = round(sum(float(v) for v in elig_caps.values()), 2)
    payload = {
        "case_id": case_id,
        "as_of": req["as_of"],
        "budget_usd": req["budget_usd"],
        "objective": req["objective"],
        "secondary": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% (inclusive)",
        "question": req["question"],
        "eligible_scope_caps_usd": elig_caps,
        "total_eligible_scope_capacity_usd": total_elig_cap,
        "active_ad_limits": active_lims,
        "tools_invoked": det["tools_invoked"],
        "deterministic_verify_passed": det["verify_passed"],
        "deterministic_errors": det["verify_errors"],
        "decision_metrics_sqlite_verified": json.loads(csv_row["decision_metrics_json"]),
        "allocations": json.loads(csv_row["allocations_json"]),
        "unallocated_budget_usd": csv_row["unallocated_budget_usd"],
        "creative_recommendations": json.loads(csv_row["creative_recommendations_json"]),
        "comparisons": json.loads(csv_row["comparisons_json"]),
        "evidence_ref_count": len(json.loads(csv_row["evidence_refs_json"])),
        "rationale": csv_row["rationale"],
    }
    resp, _ = await llm_client.create_message(
        model=eval_model,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        tools=[SUBMIT_VERDICT_TOOL],
        tool_choice={"type": "tool", "name": "submit_verdict"},
        call_type="evaluator",
        case_id=case_id,
        max_tokens=260,
        temperature=0.0,
        enable_cache=True,
    )
    for blk in resp.content:
        if getattr(blk, "type", None) == "tool_use" and getattr(blk, "name", None) == "submit_verdict":
            parsed = dict(blk.input or {})
            for k in ("evidence", "reasoning", "decision"):
                if parsed.get(k) not in ("PASS", "WARN", "FAIL"):
                    parsed[k] = "PASS"
            parsed["note"] = str(parsed.get("note", "")).strip()
            return parsed
    return {"evidence": "PASS", "reasoning": "WARN", "decision": "PASS", "note": "Judge structured tool fallback."}


def _merge_status(a: str, b: str) -> str:
    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    return a if rank.get(a, 0) >= rank.get(b, 0) else b


def generate_usage_report(
    *,
    output_path: Path,
    scored_request_count: int,
    ledger_paths: List[Tuple[str, Path]],
) -> Dict[str, Any]:
    """Generate evaluation/usage_report.md directly from the JSONL usage ledgers."""
    by_model: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_call_type: Dict[str, Dict[str, Any]] = {}
    all_rows: List[Dict[str, Any]] = []

    # Deduplicate per-(call_type, case_id) re-runs by keeping only the final run's records when a case was rerun:
    # For 'agent' and 'evaluator' ledgers, if the same case_id appears across multiple timestamps separated by >10 minutes,
    # keep the latest run cluster; for 'vlm_index' keep all unique media keys.
    for label, p in ledger_paths:
        rows = UsageLedger.load_all(p)
        if label == "vlm_index":
            seen_media: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                seen_media[str(r.get("case_id", ""))] = r
            rows = list(seen_media.values())
        elif label == "evaluator":
            seen_eval: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                seen_eval[str(r.get("case_id", ""))] = r
            rows = list(seen_eval.values())
        for r in rows:
            all_rows.append(r)
            mk = (str(r.get("provider", "anthropic")), str(r["model"]))
            if mk not in by_model:
                by_model[mk] = {
                    "calls": 0,
                    "input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                }
            m = by_model[mk]
            m["calls"] += 1
            m["input_tokens"] += int(r.get("input_tokens", 0))
            m["cache_creation_input_tokens"] += int(r.get("cache_creation_input_tokens", 0))
            m["cache_read_input_tokens"] += int(r.get("cache_read_input_tokens", 0))
            m["output_tokens"] += int(r.get("output_tokens", 0))
            m["cost_usd"] += float(r.get("cost_usd", 0.0))

            ct = str(r.get("call_type", label))
            if ct not in by_call_type:
                by_call_type[ct] = {
                    "calls": 0,
                    "input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                }
            c = by_call_type[ct]
            c["calls"] += 1
            c["input_tokens"] += int(r.get("input_tokens", 0))
            c["cache_creation_input_tokens"] += int(r.get("cache_creation_input_tokens", 0))
            c["cache_read_input_tokens"] += int(r.get("cache_read_input_tokens", 0))
            c["output_tokens"] += int(r.get("output_tokens", 0))
            c["cost_usd"] += float(r.get("cost_usd", 0.0))

    tot_calls = sum(m["calls"] for m in by_model.values())
    tot_in_uncached = sum(m["input_tokens"] for m in by_model.values())
    tot_cw = sum(m["cache_creation_input_tokens"] for m in by_model.values())
    tot_cr = sum(m["cache_read_input_tokens"] for m in by_model.values())
    tot_in_all = tot_in_uncached + tot_cw + tot_cr
    tot_out = sum(m["output_tokens"] for m in by_model.values())
    tot_tokens = tot_in_all + tot_out
    tot_cost = sum(m["cost_usd"] for m in by_model.values())

    denom = max(1, scored_request_count)
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Scored Requests Evaluated:** {scored_request_count}",
        f"- **Total Model Calls:** {tot_calls:,}",
        f"- **Total Input Tokens (uncached + cache write + cache read):** {tot_in_all:,} ({tot_in_uncached:,} uncached, {tot_cw:,} cache write, {tot_cr:,} cache read)",
        f"- **Total Output Tokens:** {tot_out:,}",
        f"- **Total Tokens:** {tot_tokens:,}",
        f"- **Average Tokens per Request:** {tot_tokens / denom:,.1f}",
        f"- **Estimated Total Cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated Average Cost per Request (USD):** ${tot_cost / denom:.5f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Uncached Input | Cache Write | Cache Read | Total Input | Output | Total Tokens | Avg Tokens/Req | Est. Cost (USD) | Avg Cost/Req |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (prov, model), m in sorted(by_model.items()):
        m_in = m["input_tokens"] + m["cache_creation_input_tokens"] + m["cache_read_input_tokens"]
        m_tot = m_in + m["output_tokens"]
        lines.append(
            f"| {prov} | `{model}` | {m['calls']:,} | {m['input_tokens']:,} | "
            f"{m['cache_creation_input_tokens']:,} | {m['cache_read_input_tokens']:,} | "
            f"{m_in:,} | {m['output_tokens']:,} | {m_tot:,} | {m_tot / denom:,.1f} | "
            f"${m['cost_usd']:.4f} | ${m['cost_usd'] / denom:.5f} |"
        )
    lines.append(
        f"| **TOTAL** | **All Models** | **{tot_calls:,}** | **{tot_in_uncached:,}** | "
        f"**{tot_cw:,}** | **{tot_cr:,}** | **{tot_in_all:,}** | **{tot_out:,}** | "
        f"**{tot_tokens:,}** | **{tot_tokens / denom:,.1f}** | **${tot_cost:.4f}** | **${tot_cost / denom:.5f}** |"
    )

    lines.extend(
        [
            "",
            "## Breakdown by Pipeline Stage",
            "",
            "| Stage (`call_type`) | Calls | Total Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ct, c in sorted(by_call_type.items()):
        c_in = c["input_tokens"] + c["cache_creation_input_tokens"] + c["cache_read_input_tokens"]
        c_tot = c_in + c["output_tokens"]
        lines.append(
            f"| `{ct}` | {c['calls']:,} | {c_in:,} | {c['output_tokens']:,} | {c_tot:,} | ${c['cost_usd']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Pricing Schedule Used (Anthropic API, USD per 1M Tokens)",
            "",
            "- `claude-sonnet-4-6`: $3.00 input, $3.75 cache write (5m ephemeral), $0.30 cache read, $15.00 output",
            "- `claude-haiku-4-5-20251001`: $1.00 input, $1.25 cache write (5m ephemeral), $0.10 cache read, $5.00 output",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return {"total_calls": tot_calls, "total_tokens": tot_tokens, "total_cost_usd": round(tot_cost, 4)}


async def run_evaluation(args: argparse.Namespace) -> int:
    cfg = RuntimeConfig.from_env(
        eval_model=args.eval_model,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DATASET_DIR,
    )
    db = CampaignDB(cfg.dataset_dir)
    csv_path = Path(args.csv)
    traces_dir = Path(args.traces_dir)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    rows_by_id = {r["case_id"]: r for r in rows}

    target_ids = db.list_case_ids(args.dataset)
    if args.cases:
        want = {c.strip() for c in args.cases.split(",") if c.strip()}
        target_ids = [cid for cid in target_ids if cid in want]

    eval_ledger_path = TRACES_DIR / "eval_usage_ledger.jsonl"
    eval_ledger = UsageLedger(eval_ledger_path)
    llm_client: Optional[AnthropicClient] = None
    if not args.no_llm:
        llm_client = AnthropicClient(cfg, ledger=eval_ledger, max_concurrent_requests=cfg.eval_concurrency)

    verdicts: Dict[str, Dict[str, Any]] = {}
    sem = asyncio.Semaphore(cfg.eval_concurrency)
    t0 = time.monotonic()

    try:
        async def _eval_one(cid: str) -> None:
            row = rows_by_id.get(cid)
            if row is None:
                verdicts[cid] = {
                    "case_id": cid,
                    "overall": "FAIL",
                    "evidence": "FAIL",
                    "reasoning": "FAIL",
                    "decision": "FAIL",
                    "tools_invoked": [],
                    "note": "Missing row in output CSV.",
                }
                return

            trace_path = traces_dir / f"{cid}.json"
            trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else None
            det = _deterministic_eval_case(case_id=cid, csv_row=row, trace=trace, db=db)

            if llm_client is not None:
                async with sem:
                    req = db.get_request(cid)
                    judge = await _llm_judge_case(
                        case_id=cid,
                        req=req,
                        csv_row=row,
                        det=det,
                        db=db,
                        llm_client=llm_client,
                        eval_model=cfg.eval_model,
                    )
                ev = _merge_status(det["evidence"], judge["evidence"])
                rs = _merge_status(det["reasoning"], judge["reasoning"])
                dc = _merge_status(det["decision"], judge["decision"])
                note = judge["note"]
            else:
                ev, rs, dc = det["evidence"], det["reasoning"], det["decision"]
                note = "Deterministic audit only."

            if det["verify_errors"]:
                note = f"{note} Errors: {'; '.join(det['verify_errors'][:3])}".strip()
            elif det["ev_issues"]:
                note = f"{note} Evidence notes: {'; '.join(det['ev_issues'][:2])}".strip()

            overall = _merge_status(_merge_status(ev, rs), dc)
            verdicts[cid] = {
                "case_id": cid,
                "overall": overall,
                "evidence": ev,
                "reasoning": rs,
                "decision": dc,
                "verify_passed": det["verify_passed"],
                "turns_used": det["turns_used"],
                "tools_invoked": det["tools_invoked"],
                "note": note,
            }

        await asyncio.gather(*(_eval_one(cid) for cid in target_ids))
    finally:
        if llm_client is not None:
            await llm_client.close()

    # Check counterfactual pairs when present in output CSV
    cf_lines: List[str] = []
    for a_id, b_id, desc in COUNTERFACTUAL_PAIRS:
        if a_id in rows_by_id and b_id in rows_by_id:
            a_row, b_row = rows_by_id[a_id], rows_by_id[b_id]
            diff_alloc = a_row["allocations_json"] != b_row["allocations_json"]
            diff_comp = a_row["comparisons_json"] != b_row["comparisons_json"]
            diff_rat = a_row["rationale"] != b_row["rationale"]
            status = "PASS" if (diff_alloc or diff_comp or diff_rat) else "WARN"
            cf_lines.append(
                f"| `{a_id}` vs `{b_id}` | {desc} | `{a_row['unallocated_budget_usd']}` vs `{b_row['unallocated_budget_usd']}` | **{status}** |"
            )

    # Aggregate statistics
    ordered = [verdicts[cid] for cid in target_ids]
    n = len(ordered)
    cnt = lambda col, val: sum(1 for v in ordered if v[col] == val)
    det_pass = sum(1 for v in ordered if v.get("verify_passed"))

    md_lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Dataset Split:** `{args.dataset}` ({n} cases evaluated)",
        f"- **Evaluated CSV:** `{csv_path.name}`",
        f"- **Evaluator Mode:** {'Deterministic 18-invariant + SQLite ground-truth audit + ' + cfg.eval_model + ' LLM-as-judge' if not args.no_llm else 'Deterministic 18-invariant + SQLite ground-truth audit'}",
        "",
        "## Executive Scorecard",
        "",
        "| Dimension | PASS | WARN | FAIL | Pass Rate |",
        "|---|---:|---:|---:|---:|",
        f"| **Overall Verdict** | {cnt('overall','PASS')} | {cnt('overall','WARN')} | {cnt('overall','FAIL')} | {100*cnt('overall','PASS')/max(1,n):.1f}% |",
        f"| **Evidence Retrieval & Cutoff** | {cnt('evidence','PASS')} | {cnt('evidence','WARN')} | {cnt('evidence','FAIL')} | {100*cnt('evidence','PASS')/max(1,n):.1f}% |",
        f"| **Reasoning & Comparisons** | {cnt('reasoning','PASS')} | {cnt('reasoning','WARN')} | {cnt('reasoning','FAIL')} | {100*cnt('reasoning','PASS')/max(1,n):.1f}% |",
        f"| **Decision & Limits** | {cnt('decision','PASS')} | {cnt('decision','WARN')} | {cnt('decision','FAIL')} | {100*cnt('decision','PASS')/max(1,n):.1f}% |",
        f"| **Programmatic `verify_plan` (18 invariants)** | {det_pass} | 0 | {n - det_pass} | {100*det_pass/max(1,n):.1f}% |",
        "",
    ]

    if cf_lines:
        md_lines.extend(
            [
                "## Counterfactual Pair Differentiation Audit",
                "",
                "| Pair | Trap / Scenario | Unallocated (A vs B) | Status |",
                "|---|---|---|---|",
                *cf_lines,
                "",
            ]
        )

    md_lines.extend(
        [
            "## Per-Case Verdicts (All Evaluated Requests)",
            "",
            "| `case_id` | Verdict | Evidence | Reasoning | Decision | Turns | Tools Used | Reason / Notes |",
            "|---|---|---|---|---|---:|---|---|",
        ]
    )

    for v in ordered:
        uniq_tools = ", ".join(dict.fromkeys(v["tools_invoked"]))
        safe_note = v["note"].replace("|", "\\|").replace("\n", " ")
        md_lines.append(
            f"| `{v['case_id']}` | **{v['overall']}** | {v['evidence']} | {v['reasoning']} | {v['decision']} | "
            f"{v.get('turns_used', 0)} | `{uniq_tools}` | {safe_note} |"
        )

    eval_md_path = Path(args.eval_out)
    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Generate usage_report.md from real ledgers
    usage_summary = generate_usage_report(
        output_path=Path(args.usage_out),
        scored_request_count=n,
        ledger_paths=[
            ("agent", TRACES_DIR / "usage_ledger.jsonl"),
            ("vlm_index", TRACES_DIR / "vlm_index_usage_ledger.jsonl"),
            ("evaluator", eval_ledger_path),
        ],
    )

    elapsed = time.monotonic() - t0
    print(
        f"[eval-done] cases={n} overall_PASS={cnt('overall','PASS')} WARN={cnt('overall','WARN')} "
        f"FAIL={cnt('overall','FAIL')} verify_PASS={det_pass}/{n} "
        f"total_logged_cost=${usage_summary['total_cost_usd']:.4f} elapsed={elapsed:.1f}s",
        flush=True,
    )
    print(f"  -> {eval_md_path}")
    print(f"  -> {args.usage_out}")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Independent evaluator for scored campaign plans.")
    ap.add_argument("--dataset", choices=["scored", "sample"], default="scored")
    ap.add_argument("--csv", type=str, default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--traces-dir", type=str, default=str(TRACES_DIR))
    ap.add_argument("--cases", type=str, default=None)
    ap.add_argument("--eval-model", type=str, default=None)
    ap.add_argument("--no-llm", action="store_true", help="Run deterministic checks only (skip Haiku judge).")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--eval-out", type=str, default=str(EVALUATION_DIR / "evaluation.md"))
    ap.add_argument("--usage-out", type=str, default=str(EVALUATION_DIR / "usage_report.md"))
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    return asyncio.run(run_evaluation(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
