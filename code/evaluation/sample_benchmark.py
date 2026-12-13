"""Multi-dimensional benchmark scorer comparing predicted sample CSV against dataset/sample_output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import CHECKPOINTS_DIR, DATASET_DIR
from db import CampaignDB
from verifier import verify_plan


def _norm_allocs(allocs: List[Dict[str, Any]]) -> List[Tuple[str, str, float]]:
    items = [
        (str(a["ad_variant_id"]), str(a["scope"]["scope_id"]), round(float(a["allocation_usd"]), 2))
        for a in allocs
    ]
    return sorted(items)


def _norm_dm_map(dms: List[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for dm in dms:
        key = (str(dm["ad_variant_id"]), str(dm["scope"]["scope_id"]))
        out[key] = dm
    return out


def _close_opt(a: Any, b: Any, tol: float = 0.03) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return a == b


def score_sample_predictions(
    pred_csv: Path,
    gold_csv: Path = DATASET_DIR / "sample_output.csv",
    dataset_dir: Path = DATASET_DIR,
) -> Dict[str, Any]:
    db = CampaignDB(dataset_dir)
    with gold_csv.open("r", encoding="utf-8", newline="") as f:
        gold_rows = {r["case_id"]: r for r in csv.DictReader(f)}
    with pred_csv.open("r", encoding="utf-8", newline="") as f:
        pred_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    case_ids = [cid for cid in gold_rows if cid in pred_rows]
    totals = {
        "evaluated": len(case_ids),
        "gold_total": len(gold_rows),
        "verify_passed": 0,
        "exact_alloc_match": 0,
        "exact_unalloc_match": 0,
        "dm_exact_match": 0,
        "comp_match": 0,
        "creative_rec_match": 0,
        "zero_cutoff_leaks": 0,
    }
    diffs: List[Dict[str, Any]] = []

    for cid in case_ids:
        g = gold_rows[cid]
        p = pred_rows[cid]

        vres = verify_plan(cid, p, db)
        if vres["passed"]:
            totals["verify_passed"] += 1
        if not any("CUTOFF LEAK" in e for e in vres["errors"]):
            totals["zero_cutoff_leaks"] += 1

        g_allocs = _norm_allocs(json.loads(g["allocations_json"]))
        p_allocs = _norm_allocs(json.loads(p["allocations_json"]))
        alloc_ok = g_allocs == p_allocs
        if alloc_ok:
            totals["exact_alloc_match"] += 1

        g_unalloc = round(float(g["unallocated_budget_usd"]), 2)
        p_unalloc = round(float(p["unallocated_budget_usd"]), 2)
        unalloc_ok = abs(g_unalloc - p_unalloc) <= 0.01
        if unalloc_ok:
            totals["exact_unalloc_match"] += 1

        g_dm = _norm_dm_map(json.loads(g["decision_metrics_json"]))
        p_dm = _norm_dm_map(json.loads(p["decision_metrics_json"]))
        dm_issues: List[str] = []
        if set(g_dm.keys()) != set(p_dm.keys()):
            dm_issues.append(f"pairs diff: missing={sorted(set(g_dm)-set(p_dm))} extra={sorted(set(p_dm)-set(g_dm))}")
        for k in sorted(set(g_dm) & set(p_dm)):
            gd, pd = g_dm[k], p_dm[k]
            if not _close_opt(gd["primary"].get("value"), pd["primary"].get("value")):
                dm_issues.append(f"{k} primary.value pred={pd['primary'].get('value')} gold={gd['primary'].get('value')}")
            if gd["primary"].get("status") != pd["primary"].get("status"):
                dm_issues.append(f"{k} primary.status pred={pd['primary'].get('status')} gold={gd['primary'].get('status')}")
            if not _close_opt(gd["secondary"].get("value"), pd["secondary"].get("value")):
                dm_issues.append(f"{k} sec.value pred={pd['secondary'].get('value')} gold={gd['secondary'].get('value')}")
            if gd["secondary"].get("status") != pd["secondary"].get("status"):
                dm_issues.append(f"{k} sec.status pred={pd['secondary'].get('status')} gold={gd['secondary'].get('status')}")
            if gd["secondary"].get("meets_limit") != pd["secondary"].get("meets_limit"):
                dm_issues.append(f"{k} meets_limit pred={pd['secondary'].get('meets_limit')} gold={gd['secondary'].get('meets_limit')}")
        dm_ok = len(dm_issues) == 0
        if dm_ok:
            totals["dm_exact_match"] += 1

        g_comps = json.loads(g["comparisons_json"])
        p_comps = json.loads(p["comparisons_json"])
        g_comp_sig = sorted((c.get("status"), c.get("comparison_id"), c.get("fits_budget")) for c in g_comps)
        p_comp_sig = sorted((c.get("status"), c.get("comparison_id"), c.get("fits_budget")) for c in p_comps)
        comp_ok = g_comp_sig == p_comp_sig
        if comp_ok:
            totals["comp_match"] += 1

        g_crs = json.loads(g["creative_recommendations_json"])
        p_crs = json.loads(p["creative_recommendations_json"])
        cr_ok = (len(g_crs) == 0 and len(p_crs) == 0) or (
            len(g_crs) > 0
            and len(p_crs) > 0
            and {c.get("ad_variant_id") for c in g_crs} == {c.get("ad_variant_id") for c in p_crs}
        )
        if cr_ok:
            totals["creative_rec_match"] += 1

        if not (alloc_ok and unalloc_ok and dm_ok and comp_ok and cr_ok and vres["passed"]):
            diffs.append(
                {
                    "case_id": cid,
                    "alloc_ok": alloc_ok,
                    "gold_allocs": g_allocs,
                    "pred_allocs": p_allocs,
                    "unalloc_ok": unalloc_ok,
                    "gold_unalloc": g_unalloc,
                    "pred_unalloc": p_unalloc,
                    "dm_ok": dm_ok,
                    "dm_issues": dm_issues,
                    "comp_ok": comp_ok,
                    "gold_comp_sig": g_comp_sig,
                    "pred_comp_sig": p_comp_sig,
                    "cr_ok": cr_ok,
                    "gold_cr_count": len(g_crs),
                    "pred_cr_count": len(p_crs),
                    "verify_errors": vres["errors"],
                }
            )

    return {"totals": totals, "diffs": diffs}


def main() -> int:
    ap = argparse.ArgumentParser(description="Score predicted sample output CSV against dataset/sample_output.csv.")
    ap.add_argument(
        "--pred",
        type=Path,
        default=CHECKPOINTS_DIR / "sample_output_pred.csv",
        help="Path to predicted sample output CSV.",
    )
    ap.add_argument(
        "--gold",
        type=Path,
        default=DATASET_DIR / "sample_output.csv",
        help="Path to gold sample_output.csv.",
    )
    args = ap.parse_args()

    res = score_sample_predictions(args.pred, args.gold)
    t = res["totals"]
    n = max(1, t["evaluated"])
    print("=" * 72)
    print(f"SAMPLE BENCHMARK SUMMARY ({t['evaluated']}/{t['gold_total']} cases)")
    print("=" * 72)
    print(f"  verify_plan PASS        : {t['verify_passed']:2d}/{n} ({100*t['verify_passed']/n:.1f}%)")
    print(f"  Zero as_of cutoff leaks : {t['zero_cutoff_leaks']:2d}/{n} ({100*t['zero_cutoff_leaks']/n:.1f}%)")
    print(f"  Exact allocations match : {t['exact_alloc_match']:2d}/{n} ({100*t['exact_alloc_match']/n:.1f}%)")
    print(f"  Exact unallocated match : {t['exact_unalloc_match']:2d}/{n} ({100*t['exact_unalloc_match']/n:.1f}%)")
    print(f"  Decision metrics match  : {t['dm_exact_match']:2d}/{n} ({100*t['dm_exact_match']/n:.1f}%)")
    print(f"  Comparisons sig match   : {t['comp_match']:2d}/{n} ({100*t['comp_match']/n:.1f}%)")
    print(f"  Creative rec match      : {t['creative_rec_match']:2d}/{n} ({100*t['creative_rec_match']/n:.1f}%)")

    if res["diffs"]:
        print("\nPER-CASE DIFFS:")
        for d in res["diffs"]:
            print(f"\n--- {d['case_id']} ---")
            if not d["alloc_ok"]:
                print(f"  ALLOC  gold={d['gold_allocs']} | pred={d['pred_allocs']}")
            if not d["unalloc_ok"]:
                print(f"  UNALLC gold={d['gold_unalloc']} | pred={d['pred_unalloc']}")
            if not d["dm_ok"]:
                print(f"  DM     {d['dm_issues'][:5]}")
            if not d["comp_ok"]:
                print(f"  COMP   gold={d['gold_comp_sig']} | pred={d['pred_comp_sig']}")
            if not d["cr_ok"]:
                print(f"  CREC   gold_cnt={d['gold_cr_count']} | pred_cnt={d['pred_cr_count']}")
            if d["verify_errors"]:
                print(f"  VERIFY {d['verify_errors']}")
    else:
        print("\nALL EVALUATED CASES MATCHED PERFECTLY!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
