"""CLI entry point for the Marketing Campaign Decision Agent.

Usage (from repository root):
    python3 code/main.py                        # Run all 500 scored requests -> output.csv
    python3 code/main.py --index-media          # Pre-index all media assets into code/cache/media_index.json
    python3 code/main.py --dataset sample       # Run all 37 sample requests -> code/checkpoints/sample_output_pred.csv
    python3 code/main.py --cases case_01,case_02 --dataset sample
    python3 code/main.py --resume --concurrency 6
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, normalize_plan_for_csv
from config import (
    CHECKPOINTS_DIR,
    DATASET_DIR,
    MEDIA_INDEX_PATH,
    REPO_ROOT,
    TRACES_DIR,
    RuntimeConfig,
)
from db import CampaignDB
from llm_client import AnthropicClient, UsageLedger
from media_tools import index_all_media, load_media_index
from verifier import verify_plan

CSV_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_output_csv(output_path: Path, rows: List[Dict[str, str]]) -> None:
    """Write output CSV in UTF-8 with LF line endings and exact column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in CSV_HEADER})
    tmp.replace(output_path)


def _load_valid_checkpoint(ckpt_path: Path, case_id: str, db: CampaignDB) -> Optional[Dict[str, Any]]:
    if not ckpt_path.is_file():
        return None
    try:
        data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        plan = data.get("final_plan")
        if not isinstance(plan, dict):
            return None
        vres = verify_plan(case_id, plan, db)
        if vres["passed"]:
            return data
    except Exception:
        return None
    return None


async def run_async(args: argparse.Namespace) -> int:
    cfg = RuntimeConfig.from_env(
        agent_model=args.model,
        vlm_model=args.vlm_model,
        eval_model=args.eval_model,
        concurrency=args.concurrency,
        dataset_dir=Path(args.dataset_dir) if args.dataset_dir else DATASET_DIR,
    )
    db = CampaignDB(cfg.dataset_dir)

    if args.dataset == "sample":
        traces_dir = TRACES_DIR / "sample"
        ckpt_dir = CHECKPOINTS_DIR / "sample"
        ledger_path = traces_dir / "usage_ledger.jsonl"
        default_out = CHECKPOINTS_DIR / "sample_output_pred.csv"
    else:
        traces_dir = TRACES_DIR
        ckpt_dir = CHECKPOINTS_DIR / "scored"
        ledger_path = TRACES_DIR / "usage_ledger.jsonl"
        default_out = REPO_ROOT / "output.csv"

    output_path = Path(args.output) if args.output else default_out
    traces_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ledger = UsageLedger(ledger_path)
    llm_client = AnthropicClient(cfg, ledger=ledger, max_concurrent_requests=cfg.agent_concurrency)

    try:
        # Step 1: Optional media pre-indexing
        if args.index_media or args.index_media_only:
            vlm_ledger = UsageLedger(TRACES_DIR / "vlm_index_usage_ledger.jsonl")
            vlm_client = AnthropicClient(cfg, ledger=vlm_ledger, max_concurrent_requests=min(4, cfg.agent_concurrency))
            try:
                t0 = time.monotonic()
                media_index = await index_all_media(
                    db,
                    vlm_client,
                    index_path=MEDIA_INDEX_PATH,
                    concurrency=min(4, cfg.agent_concurrency),
                    force=args.force_reindex,
                )
                elapsed = time.monotonic() - t0
                vlm_cost = sum(r.cost_usd for r in vlm_ledger.records)
                print(
                    f"[media-index] {len(media_index)} assets indexed in {MEDIA_INDEX_PATH} "
                    f"(this run: {len(vlm_ledger.records)} VLM calls, ${vlm_cost:.4f}, {elapsed:.1f}s)",
                    flush=True,
                )
            finally:
                await vlm_client.close()
            if args.index_media_only:
                return 0
        else:
            media_index = load_media_index(MEDIA_INDEX_PATH)

        # Step 2: Determine target case IDs (preserving exact CSV order)
        all_ids = db.list_case_ids(args.dataset)
        if args.cases:
            wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
            wanted_set = set(wanted)
            target_ids = [cid for cid in all_ids if cid in wanted_set]
            # Preserve requested order if any custom ids are outside default dataset list
            for cid in wanted:
                if cid not in target_ids:
                    target_ids.append(cid)
        else:
            target_ids = all_ids

        agent = CampaignAgent(db=db, llm_client=llm_client, config=cfg, media_index=media_index)
        sem = asyncio.Semaphore(cfg.agent_concurrency)

        results_by_id: Dict[str, Dict[str, Any]] = {}
        failures: List[str] = []
        completed_count = 0
        skipped_count = 0
        t_run = time.monotonic()

        async def _solve_one(cid: str) -> None:
            nonlocal completed_count, skipped_count
            ckpt_path = ckpt_dir / f"{cid}.json"
            if args.resume:
                cached = _load_valid_checkpoint(ckpt_path, cid, db)
                if cached is not None:
                    results_by_id[cid] = cached
                    skipped_count += 1
                    completed_count += 1
                    return

            async with sem:
                try:
                    trace = await agent.solve_case(cid, traces_dir=traces_dir, routing=args.routing)
                    ckpt_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
                    results_by_id[cid] = trace
                    completed_count += 1
                    vpass = trace["verification"]["passed"]
                    cost = trace["usage_summary"]["cost_usd"]
                    turns = trace["turns_used"]
                    status_tag = "PASS" if vpass else f"FAIL({len(trace['verification']['errors'])})"
                    print(
                        f"[{completed_count:3d}/{len(target_ids)}] {cid:8s} | {status_tag:10s} | turns={turns} | ${cost:.4f}",
                        flush=True,
                    )
                    if not vpass:
                        failures.append(cid)
                except Exception as exc:
                    completed_count += 1
                    failures.append(cid)
                    print(f"[{completed_count:3d}/{len(target_ids)}] {cid:8s} | ERROR: {exc}", flush=True)

        # Warm the Anthropic prompt cache with the first uncached case so concurrent workers read from cache
        if target_ids:
            await _solve_one(target_ids[0])
        if len(target_ids) > 1:
            await asyncio.gather(*(_solve_one(cid) for cid in target_ids[1:]))

        # Write output CSV in exact input row order
        ordered_rows: List[Dict[str, str]] = []
        for cid in target_ids:
            if cid in results_by_id:
                tr = results_by_id[cid]
                row = tr.get("csv_row") or normalize_plan_for_csv(cid, tr["final_plan"])
                ordered_rows.append(row)

        if ordered_rows:
            write_output_csv(output_path, ordered_rows)

        total_elapsed = time.monotonic() - t_run
        run_cost = sum(r.cost_usd for r in ledger.records)
        passed_cnt = sum(1 for r in results_by_id.values() if r["verification"]["passed"])
        print(
            f"\n[done] dataset={args.dataset} cases={len(ordered_rows)}/{len(target_ids)} "
            f"passed_verify={passed_cnt} resumed={skipped_count} failed={len(failures)} "
            f"this_run_cost=${run_cost:.4f} elapsed={total_elapsed:.1f}s -> {output_path}",
            flush=True,
        )
        return 0 if not failures else 1
    finally:
        await llm_client.close()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the HackerRank Orchestrate Dec-26 Campaign Agent.")
    p.add_argument("--dataset", choices=["sample", "scored"], default="scored", help="Dataset split to solve.")
    p.add_argument("--cases", type=str, default=None, help="Comma-separated subset of case_ids.")
    p.add_argument("--index-media", action="store_true", help="Pre-index all media assets before solving cases.")
    p.add_argument("--index-media-only", action="store_true", help="Pre-index media assets and exit.")
    p.add_argument("--force-reindex", action="store_true", help="Re-index media even if already cached.")
    p.add_argument("--concurrency", type=int, default=None, help="Max concurrent cases / API calls.")
    p.add_argument("--resume", action="store_true", help="Skip cases with a passing checkpoint.")
    p.add_argument("--model", type=str, default=None, help="Override AGENT_MODEL (default claude-sonnet-4-6).")
    p.add_argument("--routing", choices=["auto", "sonnet", "haiku"], default="auto", help="Model routing strategy (auto = Sonnet on complex/VLM/A/B + Haiku on standard CPO with auto-escalation).")
    p.add_argument("--vlm-model", type=str, default=None, help="Override VLM_MODEL (default claude-sonnet-4-6).")
    p.add_argument("--eval-model", type=str, default=None, help="Override EVAL_MODEL.")
    p.add_argument("--dataset-dir", type=str, default=None, help="Override dataset directory path.")
    p.add_argument("--output", type=str, default=None, help="Override output CSV path.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    return asyncio.run(run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
