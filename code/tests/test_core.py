"""Comprehensive offline test suite for SQLite cutoff traps, math engine, media pipeline, and 37/37 gold verify_plan checks."""

from __future__ import annotations

import base64
import copy
import csv
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import DATASET_DIR, compute_cost_usd
from db import CampaignDB, evaluate_secondary_limit, format_ms_range, format_ms_timestamp
from math_tools import compute_plan_math
from media_tools import extract_video_frames, prepare_image_crops, resolve_media_path
from package_submission import scrub_secrets
from verifier import verify_plan

DB = CampaignDB(DATASET_DIR)


def _load_sample_gold_rows():
    with (DATASET_DIR / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


GOLD_ROWS = _load_sample_gold_rows()


# ---------------------------------------------------------------------------
# 1. All 37 gold plans in dataset/sample_output.csv must pass verify_plan
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("row", GOLD_ROWS, ids=[r["case_id"] for r in GOLD_ROWS])
def test_gold_sample_plan_passes_verify_plan(row):
    res = verify_plan(row["case_id"], row, DB)
    assert res["passed"], f"Gold plan {row['case_id']} failed verify_plan: {res['errors']}"


# ---------------------------------------------------------------------------
# 2. SQLite cutoff & trap resolution tests (db.py)
# ---------------------------------------------------------------------------
def test_brief_mapping_all_30_campaigns():
    assert len(DB.briefs_by_campaign_id) == 30
    ctx = DB.get_case_context("case_01")
    assert ctx["brief_file"] == "starbucks.md"
    assert ctx["request"]["campaign_id"] in ctx["campaign_brief"]
    assert ctx["available_signal_flags"]["has_ab_tests"] is True
    assert ctx["available_signal_flags"]["has_video_segments"] is True


@pytest.mark.parametrize("case_id", ["case_164", "case_323"])
def test_dashboard_export_excluded_from_controlling_outcome(case_id):
    perf = DB.get_deliveries_and_performance(case_id)
    found_dashboard = False
    for d in perf["deliveries"]:
        if d["non_qualifying_dashboard_reports"]:
            found_dashboard = True
            ctrl = d["controlling_outcome_report"]
            assert ctrl is not None
            assert not (ctrl.get("measurement_definition") or "").lower().startswith("operational dashboard export")
            assert ctrl["count"] != 27  # Dashboard export has inflated rolling 14-day count 27
    assert found_dashboard, f"Expected Operational dashboard export trap in {case_id}"


@pytest.mark.parametrize("case_id", ["case_382", "case_429"])
def test_dual_secondary_metrics_surfaced(case_id):
    perf = DB.get_deliveries_and_performance(case_id)
    other_metrics = {
        o["metric"]
        for d in perf["deliveries"]
        for o in d["other_secondary_reports"]
    }
    assert any("live_mode_misrouting" in m for m in other_metrics), (
        f"Expected live_mode_misrouting_rate in other_secondary_reports for {case_id}, got {other_metrics}"
    )


def test_ad_limits_temporal_sandwich_and_cutoff():
    # case_62 has a full 3-row temporal sandwich: superseded provisional + signed active + future-effective
    lim = DB.get_ad_limits("case_62")
    req = DB.get_request("case_62")
    as_of = req["as_of"]
    assert lim["visible_count"] >= 3
    saw_active = any(e["active_limit"] is not None for e in lim["by_scope_ad"])
    saw_superseded = any(len(e["superseded_provisional_limits"]) > 0 for e in lim["by_scope_ad"])
    saw_future = False
    for entry in lim["by_scope_ad"]:
        if entry["active_limit"] is not None:
            assert entry["active_limit"]["reported_on"] <= as_of
            assert entry["active_limit"]["effective_on"] <= as_of
        for fr in entry["future_effective_limits"]:
            saw_future = True
            assert fr["reported_on"] <= as_of
            assert fr["effective_on"] > as_of
            assert fr["status"] == "NOT_YET_EFFECTIVE_DO_NOT_APPLY_TODAY"
    assert saw_active and saw_superseded and saw_future

    # case_293 has a future-reported ($57) row with reported_on > as_of that must remain completely hidden
    lim293 = DB.get_ad_limits("case_293")
    req293 = DB.get_request("case_293")
    for entry in lim293["by_scope_ad"]:
        for row in [entry["active_limit"], *entry["superseded_provisional_limits"], *entry["future_effective_limits"]]:
            if row is not None:
                assert row["reported_on"] <= req293["as_of"]


def test_ab_test_arm_diff_diagnostics_and_multi_delivery_pooling():
    # case_107 has multi-delivery arm
    ab107 = DB.get_ab_tests("case_107")
    assert len(ab107["comparisons"]) >= 1
    assert ab107["comparisons"][0]["arm_diff_diagnostics"]["multi_delivery_arm_present"] is True

    # case_641 has confounded CTA change
    ab641 = DB.get_ab_tests("case_641")
    assert len(ab641["comparisons"]) >= 1
    diff_dims = ab641["comparisons"][0]["arm_diff_diagnostics"]["differing_observed_dimensions"]
    assert "cta" in diff_dims


def test_video_segment_served_playback_window():
    cr = DB.get_creatives_and_video_segments("case_249")
    assert len(cr["video_segments_by_delivery"]) >= 1
    for entry in cr["video_segments_by_delivery"]:
        win = entry["served_playback_window"]
        assert win["end_ms"] > win["start_ms"]
        assert "–" in win["range_str"]


def test_timestamp_formatting():
    assert format_ms_timestamp(0) == "00:00"
    assert format_ms_timestamp(3000) == "00:03"
    assert format_ms_timestamp(7800) == "00:07.8"
    assert format_ms_range(4000, 7800) == "00:04–00:07.8"


def test_inclusive_secondary_boundary():
    pct, meets = evaluate_secondary_limit(47, 50, ">=", 94.0)
    assert pct == 94.0
    assert meets is True
    pct2, meets2 = evaluate_secondary_limit(2, 100, "<=", 2.0)
    assert pct2 == 2.0
    assert meets2 is True


def test_reference_delivery_peer_scope_lookup():
    # Find any scored case citing a delivery_<N> in its question
    found = False
    for cid in DB.scored_case_ids:
        ctx = DB.get_case_context(cid)
        cited = ctx["available_signal_flags"]["cited_delivery_ids_in_question"]
        if cited:
            ref = DB.get_reference_delivery(cited[0], cid)
            assert ref["found"] is True
            assert ref["delivery"]["delivery_date"] <= ctx["request"]["as_of"]
            found = True
            break
    assert found


# ---------------------------------------------------------------------------
# 3. Deterministic math engine tests (math_tools.py)
# ---------------------------------------------------------------------------
def test_math_greedy_allocate_net_value_per_dollar_ranking():
    # Mirrors case_12: Midwest ($5.39/$) must rank ahead of Northeast ($4.70/$) despite raw net_value
    res = compute_plan_math(
        "greedy_allocate",
        {
            "budget_usd": 125,
            "objective": "net_value",
            "candidates": [
                {
                    "ad_variant_id": "ad_53",
                    "scope_id": "scope_46",
                    "spend_usd": 73,
                    "qualifying_outcomes": 16,
                    "primary_value": 343.0,  # 4.70/$
                    "scope_cap_usd": 89,
                },
                {
                    "ad_variant_id": "ad_53",
                    "scope_id": "scope_101",
                    "spend_usd": 65,
                    "qualifying_outcomes": 16,
                    "primary_value": 351.0,  # 5.40/$
                    "scope_cap_usd": 75,
                },
            ],
        },
    )
    assert res["unallocated_budget_usd"] == 0
    assert res["allocations_json"][0]["scope"]["scope_id"] == "scope_101"
    assert res["allocations_json"][0]["allocation_usd"] == 75
    assert res["allocations_json"][1]["scope"]["scope_id"] == "scope_46"
    assert res["allocations_json"][1]["allocation_usd"] == 50


def test_math_greedy_allocate_ad_limit_spillover_and_shared_cap():
    res = compute_plan_math(
        "greedy_allocate",
        {
            "budget_usd": 100,
            "objective": "cost_per_outcome",
            "scope_caps": {"scope_a": 80},
            "shared_caps": {"grp_1": 60},
            "candidates": [
                {
                    "ad_variant_id": "ad_1",
                    "scope_id": "scope_a",
                    "spend_usd": 40,
                    "qualifying_outcomes": 20,  # $2 CPO
                    "ad_cap_usd": 25,
                    "shared_cap_group": "grp_1",
                },
                {
                    "ad_variant_id": "ad_2",
                    "scope_id": "scope_a",
                    "spend_usd": 60,
                    "qualifying_outcomes": 20,  # $3 CPO
                    "shared_cap_group": "grp_1",
                },
            ],
        },
    )
    # ad_1 takes $25 (ad_cap), ad_2 takes $35 (remaining of shared_cap $60), total $60, unalloc $40
    assert res["allocations_json"] == [
        {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_a"}, "allocation_usd": 25},
        {"ad_variant_id": "ad_2", "scope": {"scope_id": "scope_a"}, "allocation_usd": 35},
    ]
    assert res["unallocated_budget_usd"] == 40


def test_math_indivisible_block_forecast_floor():
    res = compute_plan_math(
        "indivisible_block_forecast",
        {
            "budget_usd": 150,
            "blocks": [
                {
                    "ad_variant_id": "ad_1",
                    "scope_id": "scope_1",
                    "quote_usd": 120,
                    "hist_spend_usd": 70,
                    "hist_outcomes": 10,  # 120*10/70 = 17.14 -> floor 17
                    "meets_secondary": True,
                },
                {
                    "ad_variant_id": "ad_2",
                    "scope_id": "scope_1",
                    "quote_usd": 140,
                    "hist_spend_usd": 70,
                    "hist_outcomes": 9,  # 18
                    "meets_secondary": False,
                },
            ],
        },
    )
    assert res["evaluated_blocks"][0]["projected_outcomes"] == 17
    assert res["recommended_allocations_json"] == [
        {"ad_variant_id": "ad_1", "scope": {"scope_id": "scope_1"}, "allocation_usd": 120}
    ]
    assert res["unallocated_budget_usd"] == 30


def test_math_net_value_reservation_positive_gate():
    res = compute_plan_math(
        "net_value_reservation",
        {
            "budget_usd": 120,
            "options": [
                {
                    "ad_variant_id": "ad_1",
                    "scope_id": "scope_1",
                    "price_usd": 120,
                    "hist_spend_usd": 60,
                    "hist_outcomes": 5,  # proj 10
                    "signed_contribution_usd": 15,
                    "incentive_cost_usd": 4,  # unit net 11 -> 10*11 - 120 = -10 <= 0!
                    "meets_secondary": True,
                }
            ],
        },
    )
    assert res["evaluated_options"][0]["projected_net_value_usd"] == -10
    assert res["recommended_allocations_json"] == []
    assert res["unallocated_budget_usd"] == 120


def test_math_cohort_bounds_counterfactual_pair():
    # case_642: 0/98 + 2 unresolved -> worst 2/100 = 2.0% <= 2% PASS
    r642 = compute_plan_math(
        "cohort_bounds",
        {"adjudicated_failures": 0, "adjudicated_total": 98, "unresolved_count": 2, "limit_pct": 2.0, "operator": "<="},
    )
    assert r642["best_case_rate_pct"] == 0.0
    assert r642["worst_case_rate_pct"] == 2.0
    assert r642["meets_limit_worst_case"] is True
    assert r642["max_additional_failures_tolerated"] == 2

    # case_643: 1/98 + 2 unresolved -> worst 3/100 = 3.0% > 2% FAIL
    r643 = compute_plan_math(
        "cohort_bounds",
        {"adjudicated_failures": 1, "adjudicated_total": 98, "unresolved_count": 2, "limit_pct": 2.0, "operator": "<="},
    )
    assert r643["best_case_rate_pct"] == 1.0
    assert r643["worst_case_rate_pct"] == 3.0
    assert r643["meets_limit_worst_case"] is False
    assert r643["max_additional_failures_tolerated"] == 1


def test_math_bundle_optimizer_counterfactual_pair():
    options = [
        {
            "id": "seattle_standalone",
            "markets": ["seattle"],
            "allocations": [{"ad_variant_id": "ad_13", "scope_id": "scope_sea", "allocation_usd": 60}],
            "total_cost_usd": 60,
            "projected_outcomes": 10,
            "secondary_numerator": 3,
            "secondary_denominator": 20,  # 15%
        },
        {
            "id": "boston_standalone",
            "markets": ["boston"],
            "allocations": [{"ad_variant_id": "ad_12", "scope_id": "scope_bos", "allocation_usd": 60}],
            "total_cost_usd": 60,
            "projected_outcomes": 10,
            "secondary_numerator": 1,
            "secondary_denominator": 20,  # 5%
        },
        {
            "id": "two_market_bundle",
            "markets": ["seattle", "boston"],
            "allocations": [
                {"ad_variant_id": "ad_13", "scope_id": "scope_sea", "allocation_usd": 42},
                {"ad_variant_id": "ad_12", "scope_id": "scope_bos", "allocation_usd": 58},
            ],
            "total_cost_usd": 100,
            "projected_outcomes": 17,
            "secondary_numerator": 2,
            "secondary_denominator": 30,  # 6.67%
            "per_market_checks": [
                {"market": "seattle", "numerator": 1, "denominator": 15},
                {"market": "boston", "numerator": 1, "denominator": 15},
            ],
        },
    ]
    # Account-wide 10% cap only -> Seattle + Boston = 20 orders, 4/40 = 10% PASS, $0 unalloc
    r293 = compute_plan_math(
        "bundle_optimizer",
        {"budget_usd": 120, "options": options, "account_limit_pct": 10.0},
    )
    assert r293["best_subset"]["total_projected_outcomes"] == 20
    assert r293["unallocated_budget_usd"] == 0

    # Add per-market 12% cap -> Seattle standalone 15% FAILS -> Two-Market Bundle = 17 orders, $20 unalloc
    r442 = compute_plan_math(
        "bundle_optimizer",
        {"budget_usd": 120, "options": options, "account_limit_pct": 10.0, "per_market_limit_pct": 12.0},
    )
    assert r442["best_subset"]["option_ids"] == ["two_market_bundle"]
    assert r442["best_subset"]["total_projected_outcomes"] == 17
    assert r442["unallocated_budget_usd"] == 20


def test_math_test_feasibility_calendar_and_roster():
    # start_date Dec 10 + ceil(30/10)=3 delivery + 7 review = Dec 20 <= Dec 20 PASS
    r_pass = compute_plan_math(
        "test_feasibility",
        {
            "available_for_test_usd": 60,
            "media_per_arm_usd": 25,
            "setup_fee_usd": 10,
            "start_date": "2026-12-10",
            "required_per_arm": 30,
            "available_per_arm": 35,
            "daily_per_arm": 10,
            "review_days": 7,
            "target_deadline": "2026-12-20",
        },
    )
    assert r_pass["estimated_cost_usd"] == 60
    assert r_pass["fits_budget"] is True
    assert r_pass["fits_roster"] is True
    assert r_pass["result_date"] == "2026-12-20"
    assert r_pass["fits_deadline"] is True

    # start_date Dec 11 -> Dec 21 > Dec 20 FAIL
    r_fail = compute_plan_math(
        "test_feasibility",
        {
            "available_for_test_usd": 60,
            "media_per_arm_usd": 25,
            "setup_fee_usd": 10,
            "start_date": "2026-12-11",
            "required_per_arm": 30,
            "available_per_arm": 25,
            "daily_per_arm": 10,
            "review_days": 7,
            "target_deadline": "2026-12-20",
        },
    )
    assert r_fail["fits_roster"] is False
    assert r_fail["result_date"] == "2026-12-21"
    assert r_fail["fits_deadline"] is False


# ---------------------------------------------------------------------------
# 4. Negative verifier tests (verifier.py catches every hard violation)
# ---------------------------------------------------------------------------
def test_verifier_catches_budget_mismatch_and_cutoff_leak():
    gold = copy.deepcopy(GOLD_ROWS[0])  # case_01
    bad = dict(gold)
    bad["unallocated_budget_usd"] = "999"
    res = verify_plan("case_01", bad, DB)
    assert not res["passed"]
    assert any("[INV-02]" in e for e in res["errors"])

    # Inject a future outcome report (reported_on > as_of) into evidence_refs_json
    con = DB._conn("outcome_reports")
    req = DB.get_request("case_01")
    fut = con.execute("SELECT report_id FROM outcome_reports WHERE reported_on > ? LIMIT 1", (req["as_of"],)).fetchone()
    if fut is not None:
        bad2 = dict(gold)
        evs = json.loads(bad2["evidence_refs_json"])
        evs.append({"source_id": fut["report_id"], "detail": "Future leak"})
        bad2["evidence_refs_json"] = json.dumps(evs)
        res2 = verify_plan("case_01", bad2, DB)
        assert not res2["passed"]
        assert any("CUTOFF LEAK" in e for e in res2["errors"])


def test_verifier_catches_missing_eligible_dm_and_ineligible_funding():
    # case_02 has an ineligible scope
    gold = next(r for r in GOLD_ROWS if r["case_id"] == "case_02")
    bad = dict(gold)
    dms = json.loads(bad["decision_metrics_json"])
    bad["decision_metrics_json"] = json.dumps(dms[:-1])  # drop one eligible pair
    res = verify_plan("case_02", bad, DB)
    assert not res["passed"]
    assert any("[INV-07]" in e for e in res["errors"])

    # Fund an ineligible scope
    inelig_scope = next(s["scope_id"] for s in DB.get_case_scopes("case_02") if s["eligible"] == 0)
    bad2 = dict(gold)
    allocs = json.loads(bad2["allocations_json"])
    allocs[0]["scope"]["scope_id"] = inelig_scope
    bad2["allocations_json"] = json.dumps(allocs)
    res2 = verify_plan("case_02", bad2, DB)
    assert not res2["passed"]
    assert any("[INV-03]" in e for e in res2["errors"])


def test_verifier_catches_failing_secondary_funded():
    gold = copy.deepcopy(GOLD_ROWS[0])  # case_01: ad_13 in scope_110 fails 12% > 10%
    bad = dict(gold)
    bad["allocations_json"] = json.dumps(
        [{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]
    )
    bad["unallocated_budget_usd"] = "125"
    res = verify_plan("case_01", bad, DB)
    assert not res["passed"]
    assert any("[INV-06]" in e for e in res["errors"])


def test_verifier_catches_test_budget_mismatch():
    gold = next(r for r in GOLD_ROWS if r["case_id"] == "case_636")
    bad = dict(gold)
    comps = json.loads(bad["comparisons_json"])
    comps[0]["fits_budget"] = False  # 50 <= 60 should be True!
    bad["comparisons_json"] = json.dumps(comps)
    res = verify_plan("case_636", bad, DB)
    assert not res["passed"]
    assert any("[INV-13]" in e for e in res["errors"])


# ---------------------------------------------------------------------------
# 5. Media crop, ffmpeg video window extraction, pricing, and secret scrubbing
# ---------------------------------------------------------------------------
def test_media_image_crop_top_76_pct():
    # Find an actual .jpg asset from ads.sqlite
    items = DB.list_referenced_media_paths()
    jpg_item = next(it for it in items if it["media_path"].lower().endswith(".jpg"))
    abs_p = resolve_media_path(jpg_item["media_path"], DATASET_DIR)
    crops = prepare_image_crops(abs_p, crop_top_pct=76)
    assert len(crops) == 2
    assert "TOP 76.0% CROP" in crops[0][0]
    assert "REMOVED BOTTOM 24.0% STRIP" in crops[1][0]
    # Both decode as valid JPEG images
    for _, b64 in crops:
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert im.width > 0 and im.height > 0


def test_media_video_window_extraction():
    items = DB.list_referenced_media_paths()
    mp4_item = next(it for it in items if it["media_path"].lower().endswith(".mp4"))
    abs_p = resolve_media_path(mp4_item["media_path"], DATASET_DIR)
    frames = extract_video_frames(abs_p, start_ms=1000, end_ms=4000, max_frames=3, max_dim=512)
    assert len(frames) >= 2
    for label, b64 in frames:
        assert "FRAME @" in label
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert max(im.width, im.height) <= 512


def test_verifier_catches_pending_marked_as_confirmed():
    gold = next(r for r in GOLD_ROWS if r["case_id"] == "case_02")
    bad = dict(gold)
    dms = json.loads(bad["decision_metrics_json"])
    for dm in dms:
        if dm["ad_variant_id"] == "ad_04" and dm["scope"]["scope_id"] == "scope_54":
            dm["secondary"]["status"] = "confirmed"
            dm["secondary"]["value"] = 0.0
            dm["secondary"]["meets_limit"] = True
    bad["decision_metrics_json"] = json.dumps(dms)
    res = verify_plan("case_02", bad, DB)
    assert not res["passed"]
    assert any("PENDING" in e for e in res["errors"])

def test_pricing_and_secret_scrubbing():
    c = compute_cost_usd("claude-sonnet-4-6", 1000, 2000, 10000, 500)
    assert c > 0
    synthetic_key = "sk-" + "ant-api03-TEST0000000000000000"
    raw = f"key={synthetic_key} and other text"
    scrubbed = scrub_secrets(raw)
    assert "sk-" + "ant-" not in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed


def test_strip_tool_xml_artifacts():
    from agent import normalize_plan_for_csv, strip_tool_xml_artifacts

    dirty = {
        "allocations_json": [],
        "unallocated_budget_usd": 100.0,
        "decision_metrics_json": [],
        "creative_recommendations_json": [{"reason": "Keep crop</anionale></invoke>"}],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "case_01", "detail": "Verified</parameter>"}],
        "rationale": "Allocate $0 until settled.</anionale>\n</invoke>",
    }
    cleaned = strip_tool_xml_artifacts(dirty)
    assert cleaned["rationale"] == "Allocate $0 until settled."
    assert cleaned["creative_recommendations_json"][0]["reason"] == "Keep crop"
    assert cleaned["evidence_refs_json"][0]["detail"] == "Verified"
    row = normalize_plan_for_csv("case_01", dirty)
    assert "</" not in row["rationale"]
    assert "</" not in row["creative_recommendations_json"]
