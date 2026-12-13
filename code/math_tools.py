"""Deterministic financial, optimization, cohort-bound, and test-calendar calculators."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple


def _clean_num(val: float) -> int | float:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-9:
        return int(round(r))
    return r


def _check_op(exact_pct: float, operator: str, limit_pct: float) -> bool:
    op = operator.strip()
    if op == "<=":
        return exact_pct <= limit_pct + 1e-12
    if op == ">=":
        return exact_pct >= limit_pct - 1e-12
    if op == "<":
        return exact_pct < limit_pct - 1e-12
    if op == ">":
        return exact_pct > limit_pct + 1e-12
    if op == "==":
        return abs(exact_pct - limit_pct) <= 1e-9
    raise ValueError(f"Unsupported operator: {operator}")


def greedy_allocate(params: Dict[str, Any]) -> Dict[str, Any]:
    """Global greedy budget allocation respecting scope caps, active ad caps, and shared cross-ad caps."""
    budget = float(params["budget_usd"])
    objective = str(params["objective"])
    candidates = list(params.get("candidates", []))
    scope_caps: Dict[str, float] = {k: float(v) for k, v in (params.get("scope_caps") or {}).items()}
    shared_caps: Dict[str, float] = {k: float(v) for k, v in (params.get("shared_caps") or {}).items()}

    scored: List[Tuple[float, float, Dict[str, Any]]] = []
    skipped: List[Dict[str, Any]] = []

    for c in candidates:
        aid = c.get("ad_variant_id") or c.get("ad_id")
        sid = c.get("scope_id") or (c.get("scope", {}).get("scope_id") if isinstance(c.get("scope"), dict) else None)
        c = {**c, "ad_variant_id": aid, "scope_id": sid}
        sc_cap = c.get("scope_cap_usd")
        if sc_cap is None:
            sc_cap = c.get("scope_cap", c.get("scope_max_spend_usd"))
        if sid not in scope_caps and sc_cap is not None:
            scope_caps[sid] = float(sc_cap)
        ad_cap = c.get("ad_cap_usd")
        if ad_cap is None:
            ad_cap = c.get("ad_cap", c.get("ad_limit_usd", c.get("ad_limit_max_spend_usd")))
        if ad_cap is not None:
            c["ad_cap_usd"] = float(ad_cap)
        grp = c.get("shared_cap_group")
        if grp and grp not in shared_caps and c.get("shared_cap_usd") is not None:
            shared_caps[grp] = float(c["shared_cap_usd"])

        spend = float(c.get("spend_usd", c.get("hist_spend_usd", 0.0)))
        outcomes = c.get("qualifying_outcomes", c.get("outcomes"))
        prim = c.get("primary_value", c.get("net_value", c.get("cpo", c.get("value"))))

        if c.get("eligible", True) is False or c.get("meets_secondary", True) is False:
            skipped.append({"ad_variant_id": aid, "scope_id": sid, "reason": "ineligible_or_failed_secondary"})
            continue

        if objective == "cost_per_outcome":
            if outcomes is not None and outcomes > 0 and spend > 0:
                rate = spend / float(outcomes)
            elif prim is not None and float(prim) > 0:
                rate = float(prim)
            else:
                skipped.append({"ad_variant_id": aid, "scope_id": sid, "reason": "no_confirmed_cpo"})
                continue
            # Ascending CPO (lower is better), tie-break by higher outcomes
            scored.append((rate, -(float(outcomes or 0)), c))

        elif objective == "net_value":
            if prim is None:
                skipped.append({"ad_variant_id": aid, "scope_id": sid, "reason": "no_confirmed_net_value"})
                continue
            nv = float(prim)
            if nv <= 0:
                skipped.append({"ad_variant_id": aid, "scope_id": sid, "reason": "non_positive_net_value"})
                continue
            nv_per_dollar = float(c["net_value_per_dollar"]) if c.get("net_value_per_dollar") is not None else (nv / spend if spend > 0 else nv)
            # Descending net_value per dollar of ad spend (verified on case_12!), tie-break by raw net_value
            scored.append((-nv_per_dollar, -nv, c))

        elif objective == "max_confirmed_outcomes":
            if outcomes is None or float(outcomes) <= 0:
                skipped.append({"ad_variant_id": aid, "scope_id": sid, "reason": "zero_or_missing_outcomes"})
                continue
            opd = float(c["outcomes_per_dollar"]) if c.get("outcomes_per_dollar") is not None else (float(outcomes) / spend if spend > 0 else float(outcomes))
            # Descending outcomes per dollar, tie-break by descending raw outcomes
            scored.append((-opd, -float(outcomes), c))
        else:
            raise ValueError(f"Unsupported objective: {objective}")

    scored.sort(key=lambda t: (t[0], t[1], t[2]["scope_id"], t[2]["ad_variant_id"]))

    rem_budget = budget
    rem_scope = dict(scope_caps)
    rem_shared = dict(shared_caps)
    allocations: List[Dict[str, Any]] = []
    ranked_summary: List[Dict[str, Any]] = []

    for rank_idx, (sort_key, _, c) in enumerate(scored, start=1):
        aid = c["ad_variant_id"]
        sid = c["scope_id"]
        cap_candidates = [rem_budget]
        if sid in rem_scope:
            cap_candidates.append(rem_scope[sid])
        if c.get("ad_cap_usd") is not None:
            cap_candidates.append(float(c["ad_cap_usd"]))
        grp = c.get("shared_cap_group")
        if grp and grp in rem_shared:
            cap_candidates.append(rem_shared[grp])

        alloc = max(0.0, min(cap_candidates))
        alloc = round(alloc, 2)
        ranked_summary.append(
            {
                "rank": rank_idx,
                "ad_variant_id": aid,
                "scope_id": sid,
                "sort_score": round(sort_key, 6),
                "allocated_usd": _clean_num(alloc),
            }
        )
        if alloc > 0:
            allocations.append(
                {
                    "ad_variant_id": aid,
                    "scope": {"scope_id": sid},
                    "allocation_usd": _clean_num(alloc),
                }
            )
            rem_budget = round(rem_budget - alloc, 2)
            if sid in rem_scope:
                rem_scope[sid] = round(rem_scope[sid] - alloc, 2)
            if grp and grp in rem_shared:
                rem_shared[grp] = round(rem_shared[grp] - alloc, 2)

    total_alloc = round(sum(float(a["allocation_usd"]) for a in allocations), 2)
    unallocated = round(budget - total_alloc, 2)

    return {
        "operation": "greedy_allocate",
        "budget_usd": _clean_num(budget),
        "allocations_json": allocations,
        "total_allocated_usd": _clean_num(total_alloc),
        "unallocated_budget_usd": _clean_num(unallocated),
        "ranked_candidates": ranked_summary,
        "skipped_candidates": skipped,
    }


def indivisible_block_forecast(params: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate indivisible full-block quotes using floor(quote_usd * hist_outcomes / hist_spend)."""
    budget = float(params["budget_usd"])
    blocks = list(params.get("blocks", []))

    evaluated: List[Dict[str, Any]] = []
    passing: List[Dict[str, Any]] = []

    for b in blocks:
        quote = float(b["quote_usd"])
        h_spend = float(b["hist_spend_usd"])
        h_out = float(b["hist_outcomes"])
        exact_proj = (quote * h_out / h_spend) if h_spend > 0 else 0.0
        proj_out = math.floor(exact_proj + 1e-12)
        proj_cpo = round(quote / proj_out, 2) if proj_out > 0 else None
        meets_sec = bool(b.get("meets_secondary", True))
        active_elig = bool(b.get("active_eligible", True))
        affordable = quote <= budget + 1e-9
        qualifies = meets_sec and active_elig and affordable and proj_out > 0

        entry = {
            "ad_variant_id": b["ad_variant_id"],
            "scope_id": b["scope_id"],
            "quote_usd": _clean_num(quote),
            "exact_projected_outcomes": round(exact_proj, 4),
            "projected_outcomes": int(proj_out),
            "projected_cpo": proj_cpo,
            "meets_secondary": meets_sec,
            "active_eligible": active_elig,
            "affordable": affordable,
            "qualifies": qualifies,
        }
        evaluated.append(entry)
        if qualifies:
            passing.append(entry)

    passing.sort(key=lambda e: (-e["projected_outcomes"], float(e["quote_usd"]), e["ad_variant_id"]))

    if passing:
        best = passing[0]
        allocs = [
            {
                "ad_variant_id": best["ad_variant_id"],
                "scope": {"scope_id": best["scope_id"]},
                "allocation_usd": best["quote_usd"],
            }
        ]
        unalloc = round(budget - float(best["quote_usd"]), 2)
    else:
        allocs = []
        unalloc = round(budget, 2)

    return {
        "operation": "indivisible_block_forecast",
        "budget_usd": _clean_num(budget),
        "evaluated_blocks": evaluated,
        "recommended_allocations_json": allocs,
        "unallocated_budget_usd": _clean_num(unalloc),
    }


def net_value_reservation(params: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate full-budget net_value alternatives with signed contribution, incentive cost, and >0 gate."""
    budget = float(params["budget_usd"])
    options = list(params.get("options", []))

    evaluated: List[Dict[str, Any]] = []
    passing: List[Dict[str, Any]] = []

    for o in options:
        price = float(o["price_usd"])
        h_spend = float(o["hist_spend_usd"])
        h_out = float(o["hist_outcomes"])
        contrib = float(o["signed_contribution_usd"])
        incentive = float(o.get("incentive_cost_usd") or 0.0)
        unit_net = round(contrib - incentive, 4)

        exact_proj = (price * h_out / h_spend) if h_spend > 0 else 0.0
        proj_out = math.floor(exact_proj + 1e-12)
        proj_nv = round(proj_out * unit_net - price, 2)

        meets_sec = bool(o.get("meets_secondary", True))
        active_elig = bool(o.get("active_eligible", True))
        affordable = price <= budget + 1e-9
        positive_nv = proj_nv > 0.0
        qualifies = meets_sec and active_elig and affordable and positive_nv

        entry = {
            "ad_variant_id": o["ad_variant_id"],
            "scope_id": o["scope_id"],
            "price_usd": _clean_num(price),
            "signed_contribution_usd": _clean_num(contrib),
            "incentive_cost_usd": _clean_num(incentive),
            "net_unit_contribution_usd": _clean_num(unit_net),
            "exact_projected_outcomes": round(exact_proj, 4),
            "projected_outcomes": int(proj_out),
            "projected_net_value_usd": _clean_num(proj_nv),
            "positive_net_value": positive_nv,
            "meets_secondary": meets_sec,
            "active_eligible": active_elig,
            "affordable": affordable,
            "qualifies": qualifies,
        }
        evaluated.append(entry)
        if qualifies:
            passing.append(entry)

    passing.sort(key=lambda e: (-float(e["projected_net_value_usd"]), float(e["price_usd"]), e["ad_variant_id"]))

    if passing:
        best = passing[0]
        allocs = [
            {
                "ad_variant_id": best["ad_variant_id"],
                "scope": {"scope_id": best["scope_id"]},
                "allocation_usd": best["price_usd"],
            }
        ]
        unalloc = round(budget - float(best["price_usd"]), 2)
    else:
        allocs = []
        unalloc = round(budget, 2)

    return {
        "operation": "net_value_reservation",
        "budget_usd": _clean_num(budget),
        "evaluated_options": evaluated,
        "recommended_allocations_json": allocs,
        "unallocated_budget_usd": _clean_num(unalloc),
    }


def cohort_bounds(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact best-case and worst-case secondary rates when unresolved records remain."""
    adj_fail = int(params["adjudicated_failures"])
    adj_total = int(params["adjudicated_total"])
    unresolved = int(params["unresolved_count"])
    limit_pct = float(params["limit_pct"])
    operator = str(params.get("operator", "<="))

    total_den = int(params.get("total_denominator") or (adj_total + unresolved))
    if total_den <= 0:
        raise ValueError("total_denominator must be > 0")

    # For <= (failure/misroute rate): best = 0 unresolved fail, worst = all unresolved fail
    # For >= (pass/audit rate): best = all unresolved pass, worst = 0 unresolved pass
    if operator.strip() in ("<=", "<"):
        best_num = adj_fail
        worst_num = adj_fail + unresolved
    else:
        best_num = adj_fail + unresolved
        worst_num = adj_fail

    best_exact = 100.0 * best_num / total_den
    worst_exact = 100.0 * worst_num / total_den
    meets_best = _check_op(best_exact, operator, limit_pct)
    meets_worst = _check_op(worst_exact, operator, limit_pct)

    max_total_allowed = math.floor(limit_pct * total_den / 100.0 + 1e-12) if operator.strip() == "<=" else None
    max_additional_tolerated = (
        max(0, max_total_allowed - adj_fail) if max_total_allowed is not None else None
    )

    return {
        "operation": "cohort_bounds",
        "adjudicated_count": adj_fail,
        "adjudicated_total": adj_total,
        "unresolved_count": unresolved,
        "total_denominator": total_den,
        "operator": operator,
        "limit_pct": _clean_num(limit_pct),
        "best_case_numerator": best_num,
        "best_case_rate_pct": round(best_exact, 2),
        "meets_limit_best_case": meets_best,
        "worst_case_numerator": worst_num,
        "worst_case_rate_pct": round(worst_exact, 2),
        "meets_limit_worst_case": meets_worst,
        "max_total_failures_allowed": max_total_allowed,
        "max_additional_failures_tolerated": max_additional_tolerated,
    }


def bundle_optimizer(params: Dict[str, Any]) -> Dict[str, Any]:
    """Exact subset optimizer for multi-market packages under budget, caps, and account/per-market limits."""
    budget = float(params["budget_usd"])
    options = list(params.get("options", []))
    account_limit_pct = float(params["account_limit_pct"])
    account_op = str(params.get("account_operator", "<="))
    per_market_limit_pct = params.get("per_market_limit_pct")
    per_market_op = str(params.get("per_market_operator", "<="))
    scope_caps: Dict[str, float] = {k: float(v) for k, v in (params.get("scope_caps") or {}).items()}
    ad_caps: Dict[str, float] = {k: float(v) for k, v in (params.get("ad_caps") or {}).items()}  # key "scope_id:ad_id"

    n = len(options)
    if n > 16:
        raise ValueError("bundle_optimizer supports at most 16 options")

    feasible_subsets: List[Dict[str, Any]] = []
    rejected_subsets: List[Dict[str, Any]] = []

    for mask in range(1, 1 << n):
        chosen = [options[i] for i in range(n) if (mask & (1 << i))]
        ids = [str(o.get("id", f"opt_{i}")) for i, o in enumerate(chosen)]

        # Check mutual exclusion / conflict_group / overlapping markets
        conflict = False
        used_groups = set()
        used_markets = set()
        chosen_id_set = set(ids)
        for o in chosen:
            grp = o.get("conflict_group")
            if grp:
                if grp in used_groups:
                    conflict = True
                    break
                used_groups.add(grp)
            for excl in o.get("mutually_exclusive_with") or []:
                if excl in chosen_id_set:
                    conflict = True
                    break
            for mkt in o.get("markets") or []:
                if mkt in used_markets:
                    conflict = True
                    break
                used_markets.add(mkt)
            if conflict:
                break
        if conflict:
            continue

        total_cost = round(sum(float(o["total_cost_usd"]) for o in chosen), 2)
        if total_cost > budget + 1e-9:
            rejected_subsets.append({"option_ids": ids, "reason": f"cost {total_cost} > budget {budget}"})
            continue

        # Aggregate allocations and check scope / ad caps
        allocs_by_pair: Dict[Tuple[str, str], float] = {}
        allocs_by_scope: Dict[str, float] = {}
        for o in chosen:
            for a in o.get("allocations", []):
                aid = a["ad_variant_id"]
                sid = a["scope_id"]
                amt = float(a["allocation_usd"])
                allocs_by_pair[(sid, aid)] = round(allocs_by_pair.get((sid, aid), 0.0) + amt, 2)
                allocs_by_scope[sid] = round(allocs_by_scope.get(sid, 0.0) + amt, 2)

        cap_violation = None
        for sid, amt in allocs_by_scope.items():
            if sid in scope_caps and amt > scope_caps[sid] + 1e-9:
                cap_violation = f"scope {sid} spend {amt} > cap {scope_caps[sid]}"
                break
        if not cap_violation:
            for (sid, aid), amt in allocs_by_pair.items():
                key = f"{sid}:{aid}"
                if key in ad_caps and amt > ad_caps[key] + 1e-9:
                    cap_violation = f"ad {aid} in {sid} spend {amt} > ad_cap {ad_caps[key]}"
                    break
        if cap_violation:
            rejected_subsets.append({"option_ids": ids, "reason": cap_violation})
            continue

        # Check per-market secondary limit if specified
        pm_fail = None
        if per_market_limit_pct is not None:
            pm_limit = float(per_market_limit_pct)
            for o in chosen:
                checks = o.get("per_market_checks") or [
                    {
                        "market": o.get("id", "option"),
                        "numerator": o["secondary_numerator"],
                        "denominator": o["secondary_denominator"],
                    }
                ]
                for ch in checks:
                    num, den = int(ch["numerator"]), int(ch["denominator"])
                    if den <= 0:
                        pm_fail = f"zero denominator for {ch['market']}"
                        break
                    rate = 100.0 * num / den
                    if not _check_op(rate, per_market_op, pm_limit):
                        pm_fail = f"{ch['market']} rate {rate:.2f}% fails {per_market_op} {pm_limit}%"
                        break
                if pm_fail:
                    break
        if pm_fail:
            rejected_subsets.append({"option_ids": ids, "reason": pm_fail})
            continue

        # Check combined account-wide secondary limit
        tot_num = sum(int(o["secondary_numerator"]) for o in chosen)
        tot_den = sum(int(o["secondary_denominator"]) for o in chosen)
        if tot_den <= 0:
            rejected_subsets.append({"option_ids": ids, "reason": "zero combined denominator"})
            continue
        comb_exact = 100.0 * tot_num / tot_den
        if not _check_op(comb_exact, account_op, account_limit_pct):
            rejected_subsets.append(
                {
                    "option_ids": ids,
                    "reason": f"combined rate {comb_exact:.2f}% ({tot_num}/{tot_den}) fails {account_op} {account_limit_pct}%",
                }
            )
            continue

        tot_outcomes = sum(int(o["projected_outcomes"]) for o in chosen)
        allocs_json = [
            {"ad_variant_id": aid, "scope": {"scope_id": sid}, "allocation_usd": _clean_num(amt)}
            for (sid, aid), amt in sorted(allocs_by_pair.items())
            if amt > 0
        ]
        feasible_subsets.append(
            {
                "option_ids": ids,
                "total_cost_usd": _clean_num(total_cost),
                "unallocated_budget_usd": _clean_num(round(budget - total_cost, 2)),
                "total_projected_outcomes": tot_outcomes,
                "combined_secondary_numerator": tot_num,
                "combined_secondary_denominator": tot_den,
                "combined_secondary_rate_pct": round(comb_exact, 2),
                "allocations_json": allocs_json,
            }
        )

    feasible_subsets.sort(
        key=lambda s: (
            -s["total_projected_outcomes"],
            float(s["total_cost_usd"]),
            s["combined_secondary_rate_pct"],
        )
    )

    best = feasible_subsets[0] if feasible_subsets else None
    return {
        "operation": "bundle_optimizer",
        "budget_usd": _clean_num(budget),
        "best_subset": best,
        "recommended_allocations_json": best["allocations_json"] if best else [],
        "unallocated_budget_usd": best["unallocated_budget_usd"] if best else _clean_num(budget),
        "all_feasible_subsets": feasible_subsets,
        "rejected_subsets": rejected_subsets,
    }


def test_feasibility(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact proposed A/B test cost, budget fit, roster fit, delivery/review calendar, and deadline fit."""
    available_usd = float(params["available_for_test_usd"])
    setup_fee = float(params.get("setup_fee_usd") or 0.0)
    if params.get("total_slot_cost_usd") is not None:
        estimated_cost = round(float(params["total_slot_cost_usd"]) + setup_fee, 2)
    else:
        num_arms = int(params.get("num_arms") or 2)
        media_per_arm = float(params.get("media_per_arm_usd") or 0.0)
        estimated_cost = round(num_arms * media_per_arm + setup_fee, 2)

    fits_budget = estimated_cost <= available_usd + 1e-9
    budget_diff = round(available_usd - estimated_cost, 2)

    out: Dict[str, Any] = {
        "operation": "test_feasibility",
        "estimated_cost_usd": _clean_num(estimated_cost),
        "available_for_test_usd": _clean_num(available_usd),
        "fits_budget": fits_budget,
        "budget_surplus_or_shortfall_usd": _clean_num(budget_diff),
    }

    req_arm = params.get("required_per_arm")
    avail_arm = params.get("available_per_arm")
    if req_arm is not None and avail_arm is not None:
        req_arm_i = int(req_arm)
        avail_arm_i = int(avail_arm)
        out["required_per_arm"] = req_arm_i
        out["available_per_arm"] = avail_arm_i
        out["fits_roster"] = avail_arm_i >= req_arm_i
        out["roster_margin_per_arm"] = avail_arm_i - req_arm_i

    start_date_s = params.get("start_date")
    daily_arm = params.get("daily_per_arm")
    review_days = int(params.get("review_days") or 0)
    target_deadline_s = params.get("target_deadline")

    delivery_days: Optional[int] = None
    if params.get("delivery_days") is not None:
        delivery_days = int(params["delivery_days"])
    elif req_arm is not None and daily_arm is not None and float(daily_arm) > 0:
        delivery_days = math.ceil(float(req_arm) / float(daily_arm))

    if delivery_days is not None:
        out["delivery_days"] = delivery_days
        out["review_days"] = review_days
        out["total_elapsed_days"] = delivery_days + review_days

    if start_date_s and delivery_days is not None:
        start_d = date.fromisoformat(str(start_date_s))
        delivery_end_d = start_d + timedelta(days=delivery_days)
        result_d = start_d + timedelta(days=delivery_days + review_days)
        out["start_date"] = start_d.isoformat()
        out["delivery_complete_date"] = delivery_end_d.isoformat()
        out["result_date"] = result_d.isoformat()
        if target_deadline_s:
            target_d = date.fromisoformat(str(target_deadline_s))
            out["target_deadline"] = target_d.isoformat()
            out["fits_deadline"] = result_d <= target_d
            out["days_before_deadline"] = (target_d - result_d).days

    return out


def sensitivity_metrics(params: Dict[str, Any]) -> Dict[str, Any]:
    """Compute common rationale sub-question metrics: gap from limit, max failures, outcomes/$100, 1-order reversal."""
    out: Dict[str, Any] = {"operation": "sensitivity_metrics"}
    num = params.get("secondary_numerator")
    den = params.get("secondary_denominator")
    limit_pct = params.get("secondary_limit_pct")
    if num is not None and den is not None and int(den) > 0:
        num_i, den_i = int(num), int(den)
        rate = 100.0 * num_i / den_i
        out["secondary_rate_pct"] = round(rate, 2)
        if limit_pct is not None:
            lim = float(limit_pct)
            out["percentage_point_gap_from_limit"] = round(rate - lim, 2)
            max_allowed = math.floor(lim * den_i / 100.0 + 1e-12)
            out["max_failures_allowed_for_le_limit"] = max_allowed
            out["additional_failures_tolerated"] = max(0, max_allowed - num_i)

    spend = params.get("spend_usd")
    outcomes = params.get("qualifying_outcomes")
    if spend is not None and outcomes is not None and float(spend) > 0:
        sp = float(spend)
        oc = int(outcomes)
        out["outcomes_per_100_usd"] = round(100.0 * oc / sp, 2)
        if oc > 0:
            cpo = sp / oc
            out["cpo_usd"] = round(cpo, 2)
            if oc > 1:
                cpo_minus_1 = sp / (oc - 1)
                out["cpo_if_one_outcome_reversed_usd"] = round(cpo_minus_1, 2)
                out["cpo_increase_from_one_reversal_usd"] = round(cpo_minus_1 - cpo, 2)
    return out


OPERATIONS = {
    "greedy_allocate": greedy_allocate,
    "indivisible_block_forecast": indivisible_block_forecast,
    "net_value_reservation": net_value_reservation,
    "cohort_bounds": cohort_bounds,
    "bundle_optimizer": bundle_optimizer,
    "test_feasibility": test_feasibility,
    "sensitivity_metrics": sensitivity_metrics,
}


def compute_plan_math(operation: str, params: Dict[str, Any]) -> Dict[str, Any]:
    if operation not in OPERATIONS:
        return {"error": f"Unknown operation {operation!r}. Valid operations: {sorted(OPERATIONS)}"}
    try:
        return OPERATIONS[operation](params)
    except Exception as exc:
        return {"error": f"Math calculation failed for {operation}: {exc}"}
