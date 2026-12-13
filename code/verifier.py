"""Deterministic 18-invariant programmatic verifier for campaign plans."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from config import DATASET_DIR
from db import CampaignDB, evaluate_secondary_limit

REQUIRED_PLAN_KEYS = (
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

VALID_METRIC_STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def _parse_json_field(val: Any, field_name: str, errors: List[str]) -> Optional[List[Dict[str, Any]]]:
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
        except json.JSONDecodeError as exc:
            errors.append(f"[INV-01] {field_name} is not valid JSON: {exc}")
            return None
    else:
        parsed = val
    if not isinstance(parsed, list):
        errors.append(f"[INV-01] {field_name} must be a JSON array, got {type(parsed).__name__}")
        return None
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            errors.append(f"[INV-01] {field_name}[{idx}] must be an object, got {type(item).__name__}")
            return None
    return parsed


def _contains_invalid_number(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isnan(obj) or math.isinf(obj)
    if isinstance(obj, dict):
        return any(_contains_invalid_number(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_invalid_number(v) for v in obj)
    return False


def _extract_min_confirmed_outcomes_gate(question: str) -> Optional[int]:
    m = re.search(
        r"(?:at least|minimum(?:\s+of)?)\s+(\d+)\s+confirmed\s+(?:qualifying\s+)?(?:outcomes|orders|bookings|downloads|installs|requests|completions|reviews|drives|publications)",
        question,
        flags=re.IGNORECASE,
    )
    if m:
        return int(m.group(1))
    return None


def _requires_zero_live_misroutes(question: str) -> bool:
    q = question.lower()
    return ("live-mode misrout" in q or "live_mode_misrouting" in q) and (
        "zero" in q or "0%" in q or "no live-mode" in q
    )


def _question_mentions_deadline(question: str, active_limit_reasons: List[str]) -> bool:
    blob = (question + " " + " ".join(active_limit_reasons)).lower()
    patterns = (
        r"\bby\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b",
        r"\bdeadline\b",
        r"\btarget\s+date\b",
        r"\bin\s+time\s+for\b",
        r"\bbefore\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b",
        r"\bresult\s+by\b",
        r"\bsettle\s+by\b",
    )
    return any(re.search(p, blob) for p in patterns)


def verify_plan(
    case_id: str,
    plan: Dict[str, Any],
    db_or_dataset_dir: Union[CampaignDB, Path, str] = DATASET_DIR,
) -> Dict[str, Any]:
    """Run all 18 deterministic invariants on a draft or final campaign plan."""
    db = db_or_dataset_dir if isinstance(db_or_dataset_dir, CampaignDB) else CampaignDB(Path(db_or_dataset_dir))
    errors: List[str] = []
    warnings: List[str] = []

    req = db.get_request(case_id)
    as_of = req["as_of"]
    budget_usd = float(req["budget_usd"])
    question = req["question"]

    # INV-01: Required keys & valid JSON arrays of objects + no NaN/Inf
    for k in REQUIRED_PLAN_KEYS:
        if k not in plan:
            errors.append(f"[INV-01] Missing required field: {k}")
    if _contains_invalid_number(plan):
        errors.append("[INV-01] Plan contains NaN or Infinity numeric value.")

    allocs = _parse_json_field(plan.get("allocations_json"), "allocations_json", errors)
    dms = _parse_json_field(plan.get("decision_metrics_json"), "decision_metrics_json", errors)
    crs = _parse_json_field(plan.get("creative_recommendations_json"), "creative_recommendations_json", errors)
    comps = _parse_json_field(plan.get("comparisons_json"), "comparisons_json", errors)
    evs = _parse_json_field(plan.get("evidence_refs_json"), "evidence_refs_json", errors)

    try:
        unallocated = float(plan.get("unallocated_budget_usd"))
    except (TypeError, ValueError):
        errors.append(f"[INV-01] unallocated_budget_usd is not numeric: {plan.get('unallocated_budget_usd')!r}")
        unallocated = 0.0

    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("[INV-18] rationale must be a non-empty string.")

    if allocs is None or dms is None or crs is None or comps is None or evs is None:
        return {"passed": False, "errors": errors, "warnings": warnings}

    # Fetch authoritative SQLite state strictly at as_of
    scopes = db.get_case_scopes(case_id)
    scope_map = {s["scope_id"]: s for s in scopes}
    perf_bundle = db.get_deliveries_and_performance(case_id)
    limits_bundle = db.get_ad_limits(case_id)

    active_limits: Dict[Tuple[str, str], Dict[str, Any]] = {}
    active_limit_reasons: List[str] = []
    for entry in limits_bundle["by_scope_ad"]:
        if entry["active_limit"] is not None:
            active_limits[(entry["scope_id"], entry["ad_id"])] = entry["active_limit"]
            active_limit_reasons.append(str(entry["active_limit"].get("reason", "")))

    # Build lookup of SQLite performance per (ad_id, scope_id) — individual deliveries AND pooled summaries
    delivs_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for d in perf_bundle["deliveries"]:
        pair = (d["delivery"]["ad_id"], d["delivery"]["scope_id"])
        delivs_by_pair.setdefault(pair, []).append(d)

    pooled_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {
        (p["ad_id"], p["scope_id"]): p for p in perf_bundle["multi_delivery_pooled_summaries"]
    }

    eligible_delivered_pairs: Set[Tuple[str, str]] = {
        (p["ad_variant_id"], p["scope_id"]) for p in perf_bundle["eligible_delivered_ad_scope_pairs"]
    }

    # INV-02: Exact budget reconciliation & positive allocations
    alloc_sum = 0.0
    spend_by_scope: Dict[str, float] = {}
    spend_by_pair: Dict[Tuple[str, str], float] = {}

    if unallocated < -1e-6:
        errors.append(f"[INV-02] unallocated_budget_usd is negative: {unallocated}")

    for idx, a in enumerate(allocs):
        aid = a.get("ad_variant_id")
        sc_obj = a.get("scope")
        sid = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        amt_raw = a.get("allocation_usd")
        if not isinstance(aid, str) or not aid:
            errors.append(f"[INV-02] allocations_json[{idx}] missing valid ad_variant_id")
            continue
        if not isinstance(sid, str) or not sid:
            errors.append(f"[INV-02] allocations_json[{idx}] missing valid scope.scope_id")
            continue
        try:
            amt = float(amt_raw)
        except (TypeError, ValueError):
            errors.append(f"[INV-02] allocations_json[{idx}] non-numeric allocation_usd: {amt_raw!r}")
            continue
        if amt <= 0:
            errors.append(f"[INV-02] allocations_json[{idx}] must have allocation_usd > 0 (got {amt})")
            continue
        alloc_sum += amt
        spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt
        spend_by_pair[(aid, sid)] = spend_by_pair.get((aid, sid), 0.0) + amt

        # INV-03: Scope eligibility & campaign ad catalog check
        sc = scope_map.get(sid)
        if sc is None:
            errors.append(f"[INV-03] Funded scope {sid} does not belong to {case_id}")
        elif sc["eligible"] != 1:
            errors.append(f"[INV-03] Funded scope {sid} is INELIGIBLE (eligible=0)")

        ad_row = db.get_ad_by_id(aid)
        if ad_row is None:
            errors.append(f"[INV-03] Funded ad {aid} does not exist in ads.sqlite")
        else:
            if ad_row["ad_source"] != "campaign":
                errors.append(f"[INV-03] Funded ad {aid} has ad_source={ad_row['ad_source']!r} (cannot fund peer ad)")
            if ad_row["campaign_id"] != req["campaign_id"]:
                errors.append(f"[INV-03] Funded ad {aid} belongs to {ad_row['campaign_id']}, not {req['campaign_id']}")

    if abs((alloc_sum + unallocated) - budget_usd) > 0.01:
        errors.append(
            f"[INV-02] Budget reconciliation failed: sum(allocations)={alloc_sum:.2f} + unallocated={unallocated:.2f} != budget_usd={budget_usd:.2f}"
        )

    # INV-04: Scope cap compliance
    for sid, sp in spend_by_scope.items():
        sc = scope_map.get(sid)
        if sc is not None and sc["max_spend_usd"] is not None:
            if sp > float(sc["max_spend_usd"]) + 0.01:
                errors.append(
                    f"[INV-04] Scope {sid} allocated ${sp:.2f} exceeds max_spend_usd ${float(sc['max_spend_usd']):.2f}"
                )

    # INV-05: Active ad_limits compliance (strictly reported_on <= as_of AND effective_on <= as_of)
    for (aid, sid), sp in spend_by_pair.items():
        lim = active_limits.get((sid, aid))
        if lim is not None:
            if lim["remaining_capacity"] is not None and int(lim["remaining_capacity"]) == 0:
                errors.append(
                    f"[INV-05] Funded ({aid}, {sid}) violates active {lim['limit_id']} with remaining_capacity=0"
                )
            if lim["max_spend_usd"] is not None and sp > float(lim["max_spend_usd"]) + 0.01:
                errors.append(
                    f"[INV-05] Funded ({aid}, {sid}) allocated ${sp:.2f} exceeds active {lim['limit_id']} max_spend_usd=${float(lim['max_spend_usd']):.2f}"
                )

    # Index decision_metrics_json entries by (ad_id, scope_id)
    dm_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for idx, dm in enumerate(dms):
        aid = dm.get("ad_variant_id")
        sc_obj = dm.get("scope")
        sid = sc_obj.get("scope_id") if isinstance(sc_obj, dict) else None
        if not isinstance(aid, str) or not isinstance(sid, str):
            errors.append(f"[INV-07] decision_metrics_json[{idx}] missing ad_variant_id or scope.scope_id")
            continue
        dm_by_pair.setdefault((aid, sid), []).append(dm)

        # INV-07b: No ineligible scopes in decision_metrics_json
        sc = scope_map.get(sid)
        if sc is not None and sc["eligible"] == 0:
            errors.append(f"[INV-07] decision_metrics_json includes ineligible scope {sid} ({aid}); only eligible scopes belong here.")

        # Validate primary & secondary objects
        prim = dm.get("primary")
        sec = dm.get("secondary")
        if not isinstance(prim, dict) or not isinstance(sec, dict):
            errors.append(f"[INV-08] decision_metrics_json[{idx}] missing primary or secondary object")
            continue

        p_status = prim.get("status")
        s_status = sec.get("status")
        if p_status not in VALID_METRIC_STATUSES:
            errors.append(f"[INV-08] decision_metrics_json[{idx}] invalid primary.status={p_status!r}")
        if s_status not in VALID_METRIC_STATUSES:
            errors.append(f"[INV-08] decision_metrics_json[{idx}] invalid secondary.status={s_status!r}")

        # INV-09: meets_limit consistency
        s_val = sec.get("value")
        s_meets = sec.get("meets_limit")
        s_op = sec.get("operator")
        s_lim = sec.get("limit")
        if s_status in ("pending", "unavailable"):
            if s_val is not None:
                errors.append(f"[INV-09] ({aid}, {sid}) secondary status={s_status} must have value=null, got {s_val!r}")
            if s_meets is not None and not ("worst_case_rate" in dm or "worst_case_rate_pct" in dm):
                errors.append(f"[INV-09] ({aid}, {sid}) secondary status={s_status} must have meets_limit=null, got {s_meets!r}")
        elif s_status == "confirmed" and s_val is not None and s_op and s_lim is not None:
            num = sec.get("numerator")
            den = sec.get("denominator")
            if num is not None and den is not None and int(den) > 0:
                _, exp_meets = evaluate_secondary_limit(int(num), int(den), str(s_op), float(s_lim))
            else:
                # Check SQLite exact fraction if available to avoid rounding-boundary false positives
                exp_meets = None
                if (aid, sid) in delivs_by_pair:
                    cands = delivs_by_pair[(aid, sid)]
                    if len(cands) == 1 and cands[0]["secondary_computed"]["meets_limit"] is not None:
                        exp_meets = cands[0]["secondary_computed"]["meets_limit"]
                if exp_meets is None:
                    v = float(s_val)
                    l = float(s_lim)
                    if s_op == "<=":
                        exp_meets = v <= l + 1e-9
                    elif s_op == ">=":
                        exp_meets = v >= l - 1e-9
                    elif s_op == "<":
                        exp_meets = v < l - 1e-9
                    elif s_op == ">":
                        exp_meets = v > l + 1e-9
            if exp_meets is not None and s_meets is not exp_meets:
                errors.append(
                    f"[INV-09] ({aid}, {sid}) secondary meets_limit={s_meets!r} contradicts value={s_val} {s_op} {s_lim}"
                )

        # INV-08: Ground-truth reconciliation against SQLite for confirmed metrics
        if (aid, sid) in delivs_by_pair and p_status == "confirmed" and prim.get("value") is not None:
            gt_p_vals: List[float] = []
            for d in delivs_by_pair[(aid, sid)]:
                pv = d["primary_computed"]["value"]
                if pv is not None:
                    gt_p_vals.append(float(pv))
            if (aid, sid) in pooled_by_pair:
                ppv = pooled_by_pair[(aid, sid)]["pooled_primary"]["value"]
                if ppv is not None:
                    gt_p_vals.append(float(ppv))
            # When CSV outcome_value_usd is NULL for net_value, also verify prompt-supplied per-ad signed contribution arithmetic
            if not gt_p_vals and req["objective"] == "net_value":
                inc = float(req["incentive_cost_usd"] or 0.0)
                contrib_matches = re.findall(
                    r"\$(\d+(?:\.\d+)?)\s+(?:per\s+qualifying\s+unit\s+)?for\s+(ad_\d+)",
                    question,
                )
                contrib_map = {m_ad: float(m_val) for m_val, m_ad in contrib_matches}
                if aid in contrib_map:
                    for d in delivs_by_pair[(aid, sid)]:
                        qo = d.get("qualifying_outcomes")
                        sp = d["delivery"].get("spend_usd")
                        if qo is not None and sp is not None:
                            gt_p_vals.append(round(int(qo) * (contrib_map[aid] - inc) - float(sp), 2))
            if gt_p_vals:
                claimed_p = float(prim["value"])
                if not any(abs(claimed_p - gv) <= 0.05 for gv in gt_p_vals):
                    errors.append(
                        f"[INV-08] ({aid}, {sid}) primary.value={claimed_p} does not match SQLite at {as_of} (expected one of {gt_p_vals})"
                    )

        if (aid, sid) in delivs_by_pair and s_status == "confirmed":
            gt_s_vals: List[float] = []
            gt_s_statuses: Set[str] = set()
            for d in delivs_by_pair[(aid, sid)]:
                gt_s_statuses.add(str(d["secondary_computed"]["status"]))
                sv = d["secondary_computed"]["value"]
                if sv is not None:
                    gt_s_vals.append(float(sv))
            if (aid, sid) in pooled_by_pair:
                gt_s_statuses.add(str(pooled_by_pair[(aid, sid)]["pooled_secondary"]["status"]))
                psv = pooled_by_pair[(aid, sid)]["pooled_secondary"]["value"]
                if psv is not None:
                    gt_s_vals.append(float(psv))
            if not gt_s_vals and "pending" in gt_s_statuses:
                errors.append(
                    f"[INV-08] ({aid}, {sid}) secondary.status='confirmed' contradicts SQLite at {as_of} where secondary is PENDING (value must be null, status='pending', meets_limit=null)"
                )
            elif gt_s_vals and s_val is not None:
                claimed_s = float(s_val)
                if not any(abs(claimed_s - gv) <= 0.05 for gv in gt_s_vals):
                    errors.append(
                        f"[INV-08] ({aid}, {sid}) secondary.value={claimed_s} does not match SQLite at {as_of} (expected one of {gt_s_vals})"
                    )

    # INV-07a: 100% coverage of delivered (ad_id, scope_id) pairs in eligible scopes
    covered_pairs = set(dm_by_pair.keys())
    missing_eligible = sorted(eligible_delivered_pairs - covered_pairs)
    if missing_eligible:
        errors.append(
            f"[INV-07] decision_metrics_json is missing delivered eligible-scope pairs: {missing_eligible}"
        )

    # INV-06: Secondary limit compliance on every funded (ad_id, scope_id)
    is_unresolved_bounds_case = "unresolved" in question.lower() and (
        "worst-case" in question.lower() or "worst case" in question.lower()
    )
    is_bundle_case = "bundle" in question.lower() and "account-wide" in question.lower()

    for (aid, sid) in spend_by_pair:
        dm_list = dm_by_pair.get((aid, sid), [])
        if dm_list:
            for dm in dm_list:
                sec = dm.get("secondary", {})
                if sec.get("status") == "projected" or is_bundle_case:
                    continue
                if is_unresolved_bounds_case:
                    if sec.get("meets_limit") is False:
                        errors.append(f"[INV-06] Funded ({aid}, {sid}) has secondary.meets_limit=false")
                    continue
                if sec.get("meets_limit") is not True:
                    errors.append(
                        f"[INV-06] Funded ({aid}, {sid}) does not have confirmed secondary.meets_limit=true (got status={sec.get('status')!r}, meets_limit={sec.get('meets_limit')!r})"
                    )
        # Cross-check SQLite directly so agent can't forge meets_limit=true on a failing/pending delivery
        if (aid, sid) in delivs_by_pair and not is_bundle_case and not is_unresolved_bounds_case:
            sql_passes = any(d["secondary_computed"]["meets_limit"] is True for d in delivs_by_pair[(aid, sid)])
            if (aid, sid) in pooled_by_pair and pooled_by_pair[(aid, sid)]["pooled_secondary"]["meets_limit"] is True:
                sql_passes = True
            if not sql_passes:
                errors.append(
                    f"[INV-06] Funded ({aid}, {sid}) fails or lacks settled passing secondary metric in SQLite as of {as_of}"
                )

    # INV-10 & INV-11: Evidence refs provenance + ZERO as_of cutoff leaks
    if len(evs) == 0:
        errors.append("[INV-11] evidence_refs_json must not be empty.")
    cited_ids: Set[str] = set()
    for idx, ev in enumerate(evs):
        src = ev.get("source_id")
        det = ev.get("detail")
        if not isinstance(src, str) or not src.strip():
            errors.append(f"[INV-10] evidence_refs_json[{idx}] missing source_id")
            continue
        if not isinstance(det, str) or not det.strip():
            errors.append(f"[INV-10] evidence_refs_json[{idx}] missing detail for {src}")
        cited_ids.add(src.strip())
        audit = db.audit_source_id(src.strip(), as_of, case_id)
        if not audit["valid"]:
            tag = "[INV-10 CUTOFF LEAK]" if audit.get("cutoff_leak") else "[INV-10]"
            errors.append(f"{tag} evidence_refs_json[{idx}] invalid source_id {src!r}: {audit['reason']}")

    grounded_scopes: Set[str] = set(cited_ids)
    for (_aid, sid), dlist in delivs_by_pair.items():
        for d in dlist:
            rec_ids = [d["delivery"]["delivery_id"]]
            if d.get("controlling_outcome_report"):
                rec_ids.append(d["controlling_outcome_report"]["report_id"])
            if d.get("controlling_secondary_report"):
                rec_ids.append(d["controlling_secondary_report"]["report_id"])
            if any(rid in cited_ids for rid in rec_ids):
                grounded_scopes.add(sid)
    for (sid, _aid), lim in active_limits.items():
        if lim and lim.get("limit_id") in cited_ids:
            grounded_scopes.add(sid)
    for sid in spend_by_scope:
        if sid not in grounded_scopes:
            warnings.append(f"[INV-11] Funded scope {sid} has no direct or delivery/report/limit citation in evidence_refs_json")

    # INV-12, INV-13, INV-14: comparisons_json schema, test-budget consistency, deadline flag
    has_deadline_in_prompt = _question_mentions_deadline(question, active_limit_reasons)
    for idx, c in enumerate(comps):
        st = c.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"[INV-12] comparisons_json[{idx}] invalid status={st!r} (expected 'analyzed' or 'proposed')")
        for list_key in ("arms", "varied", "held_fixed"):
            lv = c.get(list_key)
            if not isinstance(lv, list) or len(lv) == 0 or not all(isinstance(x, str) and x.strip() for x in lv):
                errors.append(f"[INV-12] comparisons_json[{idx}].{list_key} must be a non-empty list of strings")

        cid_val = c.get("comparison_id")
        if st == "analyzed":
            if not isinstance(cid_val, str) or not cid_val.startswith("ab-test_"):
                errors.append(f"[INV-12] comparisons_json[{idx}] analyzed comparison must have valid comparison_id, got {cid_val!r}")
            else:
                ab_audit = db.audit_source_id(cid_val, as_of, case_id)
                if not ab_audit["valid"]:
                    errors.append(f"[INV-12] comparisons_json[{idx}] invalid comparison_id {cid_val!r}: {ab_audit['reason']}")
            if not isinstance(c.get("finding"), str) or not c["finding"].strip():
                errors.append(f"[INV-12] comparisons_json[{idx}] analyzed comparison missing non-empty finding")
        elif st == "proposed":
            if cid_val is not None:
                errors.append(f"[INV-12] comparisons_json[{idx}] proposed comparison must have comparison_id=null, got {cid_val!r}")
            if not isinstance(c.get("decision_rule"), str) or not c["decision_rule"].strip():
                errors.append(f"[INV-12] comparisons_json[{idx}] proposed comparison missing non-empty decision_rule")

            # INV-13: Test budget math consistency
            est = c.get("estimated_cost_usd")
            avail = c.get("available_for_test_usd")
            fits_b = c.get("fits_budget")
            if est is not None and avail is not None:
                try:
                    est_f, avail_f = float(est), float(avail)
                    if abs(avail_f - unallocated) > 0.01:
                        errors.append(
                            f"[INV-13] comparisons_json[{idx}] available_for_test_usd={avail_f} must equal unallocated_budget_usd={unallocated}"
                        )
                    exp_fits = est_f <= avail_f + 1e-9
                    if fits_b is not exp_fits:
                        errors.append(
                            f"[INV-13] comparisons_json[{idx}] fits_budget={fits_b!r} contradicts estimated_cost_usd={est_f} vs available_for_test_usd={avail_f}"
                        )
                except (TypeError, ValueError):
                    errors.append(f"[INV-13] comparisons_json[{idx}] non-numeric test budget fields")

            # INV-14: fits_deadline boolean check
            if "fits_deadline" in c:
                if not isinstance(c["fits_deadline"], bool):
                    errors.append(f"[INV-14] comparisons_json[{idx}].fits_deadline must be boolean")
                elif not has_deadline_in_prompt:
                    warnings.append(
                        f"[INV-14] comparisons_json[{idx}] includes fits_deadline but request/limits do not appear to specify a test deadline"
                    )

    # INV-15: creative_recommendations_json schema & source_id check
    for idx, cr in enumerate(crs):
        ad_id = cr.get("ad_variant_id")
        if ad_id is not None:
            if not isinstance(ad_id, str) or db.get_ad_by_id(ad_id) is None:
                errors.append(f"[INV-15] creative_recommendations_json[{idx}] invalid ad_variant_id={ad_id!r}")
        if not isinstance(cr.get("element"), str) or not cr["element"].strip():
            errors.append(f"[INV-15] creative_recommendations_json[{idx}] missing non-empty element")
        if not isinstance(cr.get("proposed_change"), str) or not cr["proposed_change"].strip():
            errors.append(f"[INV-15] creative_recommendations_json[{idx}] missing non-empty proposed_change")
        cr_src = cr.get("source_id")
        if cr_src is not None:
            src_audit = db.audit_source_id(str(cr_src), as_of, case_id)
            if not src_audit["valid"]:
                errors.append(f"[INV-15] creative_recommendations_json[{idx}] invalid source_id {cr_src!r}: {src_audit['reason']}")
            elif str(cr_src) not in cited_ids:
                warnings.append(f"[INV-15] creative_recommendations_json[{idx}].source_id {cr_src!r} is not also cited in evidence_refs_json")

    # INV-16: Minimum confirmed outcomes gate
    min_k = _extract_min_confirmed_outcomes_gate(question)
    if min_k is not None:
        for (aid, sid) in spend_by_pair:
            if (aid, sid) in delivs_by_pair:
                max_confirmed = max(
                    (int(d["qualifying_outcomes"]) for d in delivs_by_pair[(aid, sid)] if d["qualifying_outcomes"] is not None),
                    default=0,
                )
                if (aid, sid) in pooled_by_pair and pooled_by_pair[(aid, sid)]["pooled_qualifying_outcomes"] is not None:
                    max_confirmed = max(max_confirmed, int(pooled_by_pair[(aid, sid)]["pooled_qualifying_outcomes"]))
                if max_confirmed < min_k:
                    errors.append(
                        f"[INV-16] Funded ({aid}, {sid}) has only {max_confirmed} confirmed outcomes, violating prompt minimum of {min_k}"
                    )

    # INV-17: Dual secondary zero live-mode misrouting gate
    if _requires_zero_live_misroutes(question):
        for (aid, sid) in spend_by_pair:
            for d in delivs_by_pair.get((aid, sid), []):
                for osec in d.get("other_secondary_reports", []):
                    if "live_mode_misrouting" in osec["metric"]:
                        if osec["status"] != "confirmed" or (osec["numerator"] is not None and int(osec["numerator"]) > 0):
                            errors.append(
                                f"[INV-17] Funded ({aid}, {sid}) violates zero live-mode misrouting requirement ({osec['metric']}={osec['numerator']}/{osec['denominator']}, status={osec['status']})"
                            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
