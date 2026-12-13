"""Read-only SQLite data layer with airtight as_of cutoff enforcement and trap resolution."""

from __future__ import annotations

import csv
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from config import DATASET_DIR


def format_ms_timestamp(ms: int) -> str:
    """Format milliseconds from start of video as MM:SS or MM:SS.s."""
    total_tenths = round(ms / 100.0)
    minutes, rem_tenths = divmod(total_tenths, 600)
    seconds, tenths = divmod(rem_tenths, 10)
    if tenths == 0:
        return f"{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}.{tenths}"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format a millisecond segment using en-dash matching dataset/output_json.md."""
    return f"{format_ms_timestamp(start_ms)}–{format_ms_timestamp(end_ms)}"


def is_non_qualifying_dashboard_export(measurement_definition: Optional[str]) -> bool:
    """Return True if an outcome report is a non-qualifying dashboard export or placeholder."""
    if not measurement_definition:
        return False
    low = measurement_definition.strip().lower()
    return low.startswith("operational dashboard export") or low.startswith("dashboard placeholder")


def _parse_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def evaluate_secondary_limit(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: float,
) -> Tuple[Optional[float], Optional[bool]]:
    """Evaluate exact unrounded percentage against operator and limit, returning (rounded_pct, meets_limit)."""
    if numerator is None or denominator is None or denominator == 0:
        return None, None
    exact_pct = 100.0 * numerator / denominator
    rounded_pct = round(exact_pct, 2)
    op = operator.strip()
    if op == "<=":
        meets = exact_pct <= limit_pct + 1e-12
    elif op == ">=":
        meets = exact_pct >= limit_pct - 1e-12
    elif op == "<":
        meets = exact_pct < limit_pct - 1e-12
    elif op == ">":
        meets = exact_pct > limit_pct + 1e-12
    elif op == "==":
        meets = abs(exact_pct - limit_pct) <= 1e-9
    else:
        meets = None
    return rounded_pct, meets


def compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    qualifying_outcomes: Optional[int],
    outcome_status: str,
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float],
) -> Dict[str, Any]:
    """Compute primary metric dict {name, value, unit, status} following the exact dataset contract."""
    if objective == "cost_per_outcome":
        unit = "USD"
        if outcome_status == "pending":
            return {"name": objective, "value": None, "unit": unit, "status": "pending"}
        if qualifying_outcomes is None or qualifying_outcomes == 0:
            return {"name": objective, "value": None, "unit": unit, "status": "unavailable"}
        return {
            "name": objective,
            "value": round(spend_usd / qualifying_outcomes, 2),
            "unit": unit,
            "status": "confirmed",
        }

    if objective == "max_confirmed_outcomes":
        unit = "count"
        if outcome_status == "pending":
            return {"name": objective, "value": None, "unit": unit, "status": "pending"}
        if qualifying_outcomes is None:
            return {"name": objective, "value": None, "unit": unit, "status": "unavailable"}
        return {
            "name": objective,
            "value": int(qualifying_outcomes),
            "unit": unit,
            "status": "confirmed",
        }

    if objective == "net_value":
        unit = "USD"
        if outcome_status == "pending":
            return {"name": objective, "value": None, "unit": unit, "status": "pending"}
        if qualifying_outcomes is None:
            return {"name": objective, "value": None, "unit": unit, "status": "unavailable"}
        if outcome_value_usd is None:
            return {"name": objective, "value": None, "unit": unit, "status": "unavailable"}
        net_unit = outcome_value_usd - (incentive_cost_usd or 0.0)
        return {
            "name": objective,
            "value": round(qualifying_outcomes * net_unit - spend_usd, 2),
            "unit": unit,
            "status": "confirmed",
        }

    return {"name": objective, "value": None, "unit": "unknown", "status": "unavailable"}


def _numeric_id_suffix(id_str: str) -> int:
    m = re.search(r"(\d+)$", id_str or "")
    return int(m.group(1)) if m else 0


class CampaignDB:
    """Thread-safe read-only accessor for all 8 SQLite databases, CSVs, and campaign briefs."""

    DB_NAMES = (
        "ads",
        "case_scopes",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ad_limits",
        "ab_tests",
        "video_segment_metrics",
    )

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._local = threading.local()
        self.requests_by_id: Dict[str, Dict[str, Any]] = {}
        self.sample_case_ids: List[str] = []
        self.scored_case_ids: List[str] = []
        self.briefs_by_campaign_id: Dict[str, Tuple[str, str]] = {}
        self._load_requests()
        self._load_briefs()

    def _load_requests(self) -> None:
        for fname, kind, id_list in (
            ("sample_marketing_requests.csv", "sample", self.sample_case_ids),
            ("marketing_requests.csv", "scored", self.scored_case_ids),
        ):
            path = self.dataset_dir / fname
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    cid = row["case_id"]
                    id_list.append(cid)
                    parsed = dict(row)
                    parsed["dataset_kind"] = kind
                    parsed["budget_usd"] = float(row["budget_usd"])
                    parsed["outcome_value_usd"] = _parse_float(row.get("outcome_value_usd"))
                    parsed["incentive_cost_usd"] = _parse_float(row.get("incentive_cost_usd"))
                    parsed["secondary_limit_pct"] = float(row["secondary_limit_pct"])
                    self.requests_by_id[cid] = parsed

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.is_dir():
            return
        all_campaign_ids = {r["campaign_id"] for r in self.requests_by_id.values()}
        for md_path in sorted(briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            for camp_id in all_campaign_ids:
                if re.search(rf"\b{re.escape(camp_id)}\b", text):
                    self.briefs_by_campaign_id[camp_id] = (md_path.name, text)

    def _conn(self, db_name: str) -> sqlite3.Connection:
        conns = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        if db_name not in conns:
            db_path = self.dataset_dir / f"{db_name}.sqlite"
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            conns[db_name] = conn
        return conns[db_name]

    def _fetchall(self, db_name: str, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        cur = self._conn(db_name).execute(sql, params)
        return [dict(r) for r in cur.fetchall()]

    def _fetchone(self, db_name: str, sql: str, params: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
        cur = self._conn(db_name).execute(sql, params)
        row = cur.fetchone()
        return dict(row) if row is not None else None

    def get_request(self, case_id: str) -> Dict[str, Any]:
        if case_id not in self.requests_by_id:
            raise KeyError(f"Unknown case_id: {case_id}")
        return dict(self.requests_by_id[case_id])

    def list_case_ids(self, dataset: str = "scored") -> List[str]:
        if dataset == "sample":
            return list(self.sample_case_ids)
        if dataset == "scored":
            return list(self.scored_case_ids)
        raise ValueError(f"Unknown dataset kind: {dataset}")

    def get_case_scopes(self, case_id: str) -> List[Dict[str, Any]]:
        return self._fetchall(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_case_context(self, case_id: str) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]

        brief_name, brief_text = self.briefs_by_campaign_id.get(req["campaign_id"], ("", ""))

        # Compute signal flags strictly at as_of so the agent knows which tools to invoke in Turn 2
        deliveries = self._get_deliveries_for_scopes(scope_ids, as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]
        ad_ids = sorted({d["ad_id"] for d in deliveries})

        has_ad_limits = False
        if scope_ids:
            ph = ",".join("?" for _ in scope_ids)
            row = self._fetchone(
                "ad_limits",
                f"SELECT 1 AS x FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? LIMIT 1",
                (*scope_ids, as_of),
            )
            has_ad_limits = row is not None

        has_ab_tests = False
        has_video_segments = False
        if delivery_ids:
            ph = ",".join("?" for _ in delivery_ids)
            has_ab_tests = (
                self._fetchone(
                    "ab_tests",
                    f"SELECT 1 AS x FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ? LIMIT 1",
                    (*delivery_ids, as_of),
                )
                is not None
            )
            has_video_segments = (
                self._fetchone(
                    "video_segment_metrics",
                    f"SELECT 1 AS x FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ? LIMIT 1",
                    (*delivery_ids, as_of),
                )
                is not None
            )

        peer_ads = self._fetchall(
            "ads",
            "SELECT ad_id, brand, media_path FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
            (req["campaign_id"],),
        )
        campaign_media = []
        if ad_ids:
            ph = ",".join("?" for _ in ad_ids)
            campaign_media = self._fetchall(
                "ads",
                f"SELECT ad_id, media_path FROM ads WHERE ad_id IN ({ph}) AND media_path != '' ORDER BY ad_id",
                ad_ids,
            )

        cited_deliveries = sorted(set(re.findall(r"\bdelivery_\d+\b", req["question"])))

        # Check multi-delivery (ad_id, scope_id) pairs
        pair_counts: Dict[Tuple[str, str], int] = {}
        for d in deliveries:
            k = (d["ad_id"], d["scope_id"])
            pair_counts[k] = pair_counts.get(k, 0) + 1
        multi_pairs = [
            {"ad_id": k[0], "scope_id": k[1], "delivery_count": cnt}
            for k, cnt in sorted(pair_counts.items())
            if cnt > 1
        ]

        return {
            "request": req,
            "brief_file": brief_name,
            "campaign_brief": brief_text,
            "scopes": scopes,
            "available_signal_flags": {
                "has_ad_limits": has_ad_limits,
                "has_ab_tests": has_ab_tests,
                "has_video_segments": has_video_segments,
                "has_peer_ads": len(peer_ads) > 0,
                "peer_ad_ids": [p["ad_id"] for p in peer_ads],
                "has_media_assets": len(campaign_media) > 0,
                "media_ad_ids": [m["ad_id"] for m in campaign_media],
                "cited_delivery_ids_in_question": cited_deliveries,
                "multi_delivery_ad_scope_pairs": multi_pairs,
            },
        }

    def _get_deliveries_for_scopes(self, scope_ids: Sequence[str], as_of: str) -> List[Dict[str, Any]]:
        if not scope_ids:
            return []
        ph = ",".join("?" for _ in scope_ids)
        return self._fetchall(
            "delivery_report",
            f"""
            SELECT * FROM delivery_report
            WHERE scope_id IN ({ph}) AND delivery_date <= ?
            ORDER BY scope_id, ad_id, delivery_date, delivery_id
            """,
            (*scope_ids, as_of),
        )

    def _resolve_delivery_performance(
        self,
        delivery: Dict[str, Any],
        *,
        as_of: str,
        objective: str,
        success_event: str,
        outcome_value_usd: Optional[float],
        incentive_cost_usd: Optional[float],
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
    ) -> Dict[str, Any]:
        did = delivery["delivery_id"]
        spend = float(delivery["spend_usd"])

        # 1. Outcome & funnel reports strictly <= as_of
        raw_outcomes = self._fetchall(
            "outcome_reports",
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (did, as_of),
        )
        funnel_reports = [r for r in raw_outcomes if r["stage"] == "funnel"]
        outcome_stage_rows = [r for r in raw_outcomes if r["stage"] == "outcome"]

        non_qualifying_dashboard_reports = [
            r for r in outcome_stage_rows if is_non_qualifying_dashboard_export(r.get("measurement_definition"))
        ]
        qualifying_outcome_rows = [
            r for r in outcome_stage_rows if not is_non_qualifying_dashboard_export(r.get("measurement_definition"))
        ]

        matching_event_rows = [r for r in qualifying_outcome_rows if r["event"] == success_event]
        other_outcome_rows = [r for r in qualifying_outcome_rows if r["event"] != success_event]

        controlling_outcome = matching_event_rows[0] if matching_event_rows else None
        superseded_outcome_rows = matching_event_rows[1:] if len(matching_event_rows) > 1 else []

        if controlling_outcome is None:
            outcome_status = "unavailable"
            qualifying_count: Optional[int] = None
        elif controlling_outcome["count"] is None:
            settles_on = controlling_outcome.get("settles_on")
            outcome_status = "pending" if (settles_on and settles_on > as_of) else "unavailable"
            qualifying_count = None
        else:
            outcome_status = "confirmed"
            qualifying_count = int(controlling_outcome["count"])

        primary_computed = compute_primary_metric(
            objective=objective,
            spend_usd=spend,
            qualifying_outcomes=qualifying_count,
            outcome_status=outcome_status,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )

        # 2. Secondary reports strictly <= as_of (supporting multiple distinct metrics per delivery!)
        raw_sec = self._fetchall(
            "secondary_reports",
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (did, as_of),
        )
        latest_sec_by_metric: Dict[str, Dict[str, Any]] = {}
        sec_history_by_metric: Dict[str, List[Dict[str, Any]]] = {}
        for r in raw_sec:
            m = r["metric"]
            sec_history_by_metric.setdefault(m, []).append(r)
            if m not in latest_sec_by_metric:
                latest_sec_by_metric[m] = r

        controlling_sec_row = latest_sec_by_metric.get(secondary_metric)
        if controlling_sec_row is None:
            secondary_computed: Dict[str, Any] = {
                "name": secondary_metric,
                "value": None,
                "unit": "percent",
                "status": "unavailable",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": None,
                "denominator": None,
            }
        elif controlling_sec_row["numerator"] is None:
            settles_on = controlling_sec_row.get("settles_on")
            sec_status = "pending" if (settles_on and settles_on > as_of) else "unavailable"
            secondary_computed = {
                "name": secondary_metric,
                "value": None,
                "unit": "percent",
                "status": sec_status,
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": None,
                "numerator": None,
                "denominator": controlling_sec_row["denominator"],
                "settles_on": settles_on,
                "report_id": controlling_sec_row["report_id"],
            }
        else:
            num = int(controlling_sec_row["numerator"])
            den = int(controlling_sec_row["denominator"])
            pct, meets = evaluate_secondary_limit(num, den, secondary_operator, secondary_limit_pct)
            secondary_computed = {
                "name": secondary_metric,
                "value": pct,
                "unit": "percent",
                "status": "confirmed" if pct is not None else "unavailable",
                "operator": secondary_operator,
                "limit": secondary_limit_pct,
                "meets_limit": meets,
                "numerator": num,
                "denominator": den,
                "report_id": controlling_sec_row["report_id"],
            }

        # Other secondary metrics (e.g., live_mode_misrouting_rate alongside first_attempt_assigned_test_link_share)
        other_secondary_reports: List[Dict[str, Any]] = []
        for m, row in sorted(latest_sec_by_metric.items()):
            if m == secondary_metric:
                continue
            num = row["numerator"]
            den = row["denominator"]
            if num is None:
                st = "pending" if (row.get("settles_on") and row["settles_on"] > as_of) else "unavailable"
                val = None
            elif den and den > 0:
                st = "confirmed"
                val = round(100.0 * num / den, 2)
            else:
                st = "unavailable"
                val = None
            other_secondary_reports.append(
                {
                    "report_id": row["report_id"],
                    "metric": m,
                    "value_pct": val,
                    "numerator": num,
                    "denominator": den,
                    "status": st,
                    "reported_on": row["reported_on"],
                    "settles_on": row["settles_on"],
                    "window_days": row["window_days"],
                }
            )

        historical_rates: Dict[str, Optional[float]] = {
            "outcomes_per_dollar": (
                round(qualifying_count / spend, 6) if (qualifying_count is not None and spend > 0) else None
            ),
            "outcomes_per_100_usd": (
                round(100.0 * qualifying_count / spend, 2) if (qualifying_count is not None and spend > 0) else None
            ),
            "net_value_per_dollar": (
                round(primary_computed["value"] / spend, 4)
                if (objective == "net_value" and primary_computed["value"] is not None and spend > 0)
                else None
            ),
        }

        return {
            "delivery": delivery,
            "controlling_outcome_report": controlling_outcome,
            "superseded_outcome_reports": superseded_outcome_rows,
            "non_qualifying_dashboard_reports": non_qualifying_dashboard_reports,
            "other_outcome_event_reports": other_outcome_rows,
            "funnel_reports": funnel_reports,
            "qualifying_outcomes": qualifying_count,
            "primary_computed": primary_computed,
            "controlling_secondary_report": controlling_sec_row,
            "superseded_secondary_reports": sec_history_by_metric.get(secondary_metric, [])[1:],
            "secondary_computed": secondary_computed,
            "other_secondary_reports": other_secondary_reports,
            "historical_rates": historical_rates,
        }

    def get_deliveries_and_performance(self, case_id: str) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        scopes = self.get_case_scopes(case_id)
        scope_map = {s["scope_id"]: s for s in scopes}
        deliveries = self._get_deliveries_for_scopes(list(scope_map.keys()), as_of)

        enriched: List[Dict[str, Any]] = []
        eligible_pairs_set: Set[Tuple[str, str]] = set()
        by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        for d in deliveries:
            sc = scope_map[d["scope_id"]]
            perf = self._resolve_delivery_performance(
                d,
                as_of=as_of,
                objective=req["objective"],
                success_event=req["success_event"],
                outcome_value_usd=req["outcome_value_usd"],
                incentive_cost_usd=req["incentive_cost_usd"],
                secondary_metric=req["secondary_metric"],
                secondary_operator=req["secondary_operator"],
                secondary_limit_pct=req["secondary_limit_pct"],
            )
            perf["scope_eligible"] = bool(sc["eligible"])
            perf["scope_max_spend_usd"] = sc["max_spend_usd"]
            enriched.append(perf)
            pair = (d["ad_id"], d["scope_id"])
            by_pair.setdefault(pair, []).append(perf)
            if sc["eligible"] == 1:
                eligible_pairs_set.add(pair)

        # Pooled view for any multi-delivery (ad_id, scope_id) pair (note: check ab_tests assignment_method before pooling!)
        pooled_multi: List[Dict[str, Any]] = []
        for (aid, sid), items in sorted(by_pair.items()):
            if len(items) <= 1:
                continue
            tot_spend = round(sum(float(x["delivery"]["spend_usd"]) for x in items), 2)
            out_statuses = [x["primary_computed"]["status"] for x in items]
            if all(x["qualifying_outcomes"] is not None for x in items):
                tot_out: Optional[int] = sum(int(x["qualifying_outcomes"]) for x in items)
                out_st = "confirmed"
            elif any(st == "pending" for st in out_statuses):
                tot_out = None
                out_st = "pending"
            else:
                tot_out = None
                out_st = "unavailable"
            pooled_primary = compute_primary_metric(
                objective=req["objective"],
                spend_usd=tot_spend,
                qualifying_outcomes=tot_out,
                outcome_status=out_st,
                outcome_value_usd=req["outcome_value_usd"],
                incentive_cost_usd=req["incentive_cost_usd"],
            )
            if all(
                x["secondary_computed"]["numerator"] is not None and x["secondary_computed"]["denominator"] is not None
                for x in items
            ):
                tot_num = sum(int(x["secondary_computed"]["numerator"]) for x in items)
                tot_den = sum(int(x["secondary_computed"]["denominator"]) for x in items)
                pct, meets = evaluate_secondary_limit(
                    tot_num, tot_den, req["secondary_operator"], req["secondary_limit_pct"]
                )
                pooled_sec = {
                    "name": req["secondary_metric"],
                    "value": pct,
                    "unit": "percent",
                    "status": "confirmed" if pct is not None else "unavailable",
                    "operator": req["secondary_operator"],
                    "limit": req["secondary_limit_pct"],
                    "meets_limit": meets,
                    "numerator": tot_num,
                    "denominator": tot_den,
                }
            else:
                sec_st = (
                    "pending"
                    if any(x["secondary_computed"]["status"] == "pending" for x in items)
                    else "unavailable"
                )
                pooled_sec = {
                    "name": req["secondary_metric"],
                    "value": None,
                    "unit": "percent",
                    "status": sec_st,
                    "operator": req["secondary_operator"],
                    "limit": req["secondary_limit_pct"],
                    "meets_limit": None,
                    "numerator": None,
                    "denominator": None,
                }
            pooled_multi.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "scope_eligible": bool(scope_map[sid]["eligible"]),
                    "delivery_ids": [x["delivery"]["delivery_id"] for x in items],
                    "pooled_spend_usd": tot_spend,
                    "pooled_qualifying_outcomes": tot_out,
                    "pooled_primary": pooled_primary,
                    "pooled_secondary": pooled_sec,
                    "note": "Check ab_tests.assignment_method before pooling multi-delivery arms.",
                }
            )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "deliveries": enriched,
            "eligible_delivered_ad_scope_pairs": [
                {"ad_variant_id": aid, "scope_id": sid} for aid, sid in sorted(eligible_pairs_set)
            ],
            "multi_delivery_pooled_summaries": pooled_multi,
        }

    def get_ad_limits(self, case_id: str) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        if not scope_ids:
            return {"case_id": case_id, "as_of": as_of, "by_scope_ad": [], "visible_count": 0}

        ph = ",".join("?" for _ in scope_ids)
        rows = self._fetchall(
            "ad_limits",
            f"""
            SELECT * FROM ad_limits
            WHERE scope_id IN ({ph}) AND reported_on <= ?
            ORDER BY scope_id, ad_id, effective_on DESC, reported_on DESC
            """,
            (*scope_ids, as_of),
        )

        grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in rows:
            grouped.setdefault((r["scope_id"], r["ad_id"]), []).append(r)

        by_scope_ad: List[Dict[str, Any]] = []
        for (sid, aid), grp in sorted(grouped.items()):
            active_candidates = [r for r in grp if r["effective_on"] <= as_of]
            active_candidates.sort(
                key=lambda r: (r["effective_on"], r["reported_on"], _numeric_id_suffix(r["limit_id"])),
                reverse=True,
            )
            future_rows = [r for r in grp if r["effective_on"] > as_of]
            future_rows.sort(key=lambda r: (r["effective_on"], r["reported_on"]))

            active_lim = active_candidates[0] if active_candidates else None
            entry: Dict[str, Any] = {
                "scope_id": sid,
                "ad_id": aid,
                "active_limit": active_lim,
                "superseded_provisional_limits": active_candidates[1:] if len(active_candidates) > 1 else [],
                "future_effective_limits": [
                    {**fr, "status": "NOT_YET_EFFECTIVE_DO_NOT_APPLY_TODAY"} for fr in future_rows
                ],
            }
            if active_lim and active_lim.get("reason"):
                rl = str(active_lim["reason"]).lower()
                if any(
                    k in rl
                    for k in (
                        "signed trafficking handoff",
                        "same placement sign-off",
                        "approved package uses the delivered ad",
                        "apply the limit to the footage that actually played",
                    )
                ):
                    entry["placement_clearance_warning"] = (
                        "HARD GATE: Verify this ad's actual delivered asset, playback window, copy, and CTA "
                        "against active_limit.reason BEFORE allocating. Exclude non-compliant ads even if their CPO is lower."
                    )
            by_scope_ad.append(entry)

        return {
            "case_id": case_id,
            "as_of": as_of,
            "visible_count": len(rows),
            "by_scope_ad": by_scope_ad,
        }

    def _get_video_windows_by_delivery(self, delivery_ids: Sequence[str], as_of: str) -> Dict[str, Dict[str, Any]]:
        if not delivery_ids:
            return {}
        ph = ",".join("?" for _ in delivery_ids)
        rows = self._fetchall(
            "video_segment_metrics",
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms, segment_end_ms
            """,
            (*delivery_ids, as_of),
        )
        by_did: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            by_did.setdefault(r["delivery_id"], []).append(r)

        windows: Dict[str, Dict[str, Any]] = {}
        for did, segs in by_did.items():
            min_s = min(int(s["segment_start_ms"]) for s in segs)
            max_e = max(int(s["segment_end_ms"]) for s in segs)
            windows[did] = {
                "start_ms": min_s,
                "end_ms": max_e,
                "range_str": format_ms_range(min_s, max_e),
                "duration_s": round((max_e - min_s) / 1000.0, 2),
                "segment_count": len(segs),
            }
        return windows

    def get_ab_tests(self, case_id: str) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        deliveries = self._get_deliveries_for_scopes(scope_ids, as_of)
        deliv_map = {d["delivery_id"]: d for d in deliveries}
        if not deliv_map:
            return {"case_id": case_id, "as_of": as_of, "comparisons": []}

        ph = ",".join("?" for _ in deliv_map)
        ab_rows = self._fetchall(
            "ab_tests",
            f"""
            SELECT * FROM ab_tests
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*deliv_map.keys(), as_of),
        )
        if not ab_rows:
            return {"case_id": case_id, "as_of": as_of, "comparisons": []}

        # Pull full comparison rows (in case an arm links another delivery in the same comparison)
        comp_ids = sorted({r["comparison_id"] for r in ab_rows})
        ph_c = ",".join("?" for _ in comp_ids)
        all_comp_rows = self._fetchall(
            "ab_tests",
            f"""
            SELECT * FROM ab_tests
            WHERE comparison_id IN ({ph_c}) AND reported_on <= ?
            ORDER BY comparison_id, arm_id, delivery_id
            """,
            (*comp_ids, as_of),
        )

        all_dids = sorted({r["delivery_id"] for r in all_comp_rows})
        ph_d = ",".join("?" for _ in all_dids)
        for d in self._fetchall(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph_d}) AND delivery_date <= ?",
            (*all_dids, as_of),
        ):
            deliv_map[d["delivery_id"]] = d

        ad_ids = sorted({deliv_map[did]["ad_id"] for did in all_dids if did in deliv_map})
        ad_map: Dict[str, Dict[str, Any]] = {}
        if ad_ids:
            ph_a = ",".join("?" for _ in ad_ids)
            for a in self._fetchall("ads", f"SELECT * FROM ads WHERE ad_id IN ({ph_a})", ad_ids):
                ad_map[a["ad_id"]] = a

        video_windows = self._get_video_windows_by_delivery(all_dids, as_of)

        by_comp: Dict[str, List[Dict[str, Any]]] = {}
        for r in all_comp_rows:
            by_comp.setdefault(r["comparison_id"], []).append(r)

        comparisons_out: List[Dict[str, Any]] = []
        for comp_id, rows in sorted(by_comp.items()):
            meta = rows[0]
            arms_grouped: Dict[str, List[Dict[str, Any]]] = {}
            for r in rows:
                arms_grouped.setdefault(r["arm_id"], []).append(r)

            arms_out: List[Dict[str, Any]] = []
            for arm_id, arm_rows in sorted(arms_grouped.items()):
                arm_deliveries = []
                for ar in arm_rows:
                    did = ar["delivery_id"]
                    d = deliv_map.get(did)
                    if not d:
                        continue
                    perf = self._resolve_delivery_performance(
                        d,
                        as_of=as_of,
                        objective=req["objective"],
                        success_event=req["success_event"],
                        outcome_value_usd=req["outcome_value_usd"],
                        incentive_cost_usd=req["incentive_cost_usd"],
                        secondary_metric=req["secondary_metric"],
                        secondary_operator=req["secondary_operator"],
                        secondary_limit_pct=req["secondary_limit_pct"],
                    )
                    ad_row = ad_map.get(d["ad_id"], {})
                    arm_deliveries.append(
                        {
                            "delivery_id": did,
                            "scope_id": d["scope_id"],
                            "delivery_date": d["delivery_date"],
                            "spend_usd": float(d["spend_usd"]),
                            "ad_id": d["ad_id"],
                            "ad_copy": ad_row.get("ad_copy"),
                            "cta": ad_row.get("cta"),
                            "media_path": ad_row.get("media_path"),
                            "video_window": video_windows.get(did),
                            "qualifying_outcomes": perf["qualifying_outcomes"],
                            "outcome_report_id": (
                                perf["controlling_outcome_report"]["report_id"]
                                if perf["controlling_outcome_report"]
                                else None
                            ),
                            "primary_computed": perf["primary_computed"],
                            "secondary_computed": perf["secondary_computed"],
                            "other_secondary_reports": perf["other_secondary_reports"],
                        }
                    )

                # Compute pooled totals across the arm's deliveries
                tot_spend = round(sum(x["spend_usd"] for x in arm_deliveries), 2)
                if arm_deliveries and all(x["qualifying_outcomes"] is not None for x in arm_deliveries):
                    tot_out: Optional[int] = sum(int(x["qualifying_outcomes"]) for x in arm_deliveries)
                    out_st = "confirmed"
                elif any(x["primary_computed"]["status"] == "pending" for x in arm_deliveries):
                    tot_out = None
                    out_st = "pending"
                else:
                    tot_out = None
                    out_st = "unavailable"
                pooled_primary = compute_primary_metric(
                    objective=req["objective"],
                    spend_usd=tot_spend,
                    qualifying_outcomes=tot_out,
                    outcome_status=out_st,
                    outcome_value_usd=req["outcome_value_usd"],
                    incentive_cost_usd=req["incentive_cost_usd"],
                )
                if arm_deliveries and all(
                    x["secondary_computed"]["numerator"] is not None
                    and x["secondary_computed"]["denominator"] is not None
                    for x in arm_deliveries
                ):
                    tot_num = sum(int(x["secondary_computed"]["numerator"]) for x in arm_deliveries)
                    tot_den = sum(int(x["secondary_computed"]["denominator"]) for x in arm_deliveries)
                    pct, meets = evaluate_secondary_limit(
                        tot_num, tot_den, req["secondary_operator"], req["secondary_limit_pct"]
                    )
                    pooled_secondary = {
                        "name": req["secondary_metric"],
                        "value": pct,
                        "unit": "percent",
                        "status": "confirmed" if pct is not None else "unavailable",
                        "operator": req["secondary_operator"],
                        "limit": req["secondary_limit_pct"],
                        "meets_limit": meets,
                        "numerator": tot_num,
                        "denominator": tot_den,
                    }
                else:
                    sec_st = (
                        "pending"
                        if any(x["secondary_computed"]["status"] == "pending" for x in arm_deliveries)
                        else "unavailable"
                    )
                    pooled_secondary = {
                        "name": req["secondary_metric"],
                        "value": None,
                        "unit": "percent",
                        "status": sec_st,
                        "operator": req["secondary_operator"],
                        "limit": req["secondary_limit_pct"],
                        "meets_limit": None,
                        "numerator": None,
                        "denominator": None,
                    }

                arms_out.append(
                    {
                        "arm_id": arm_id,
                        "delivery_count": len(arm_deliveries),
                        "delivery_ids": [x["delivery_id"] for x in arm_deliveries],
                        "deliveries": arm_deliveries,
                        "pooled_spend_usd": tot_spend,
                        "pooled_qualifying_outcomes": tot_out,
                        "pooled_primary": pooled_primary,
                        "pooled_secondary": pooled_secondary,
                    }
                )

            # Programmatic arm-diff diagnostic to surface confounders (CTA, copy, media, scope, date, spend, video window)
            diff_diag: Dict[str, Any] = {}
            if len(arms_out) >= 2:
                def _arm_vals(arm: Dict[str, Any], key: str) -> List[Any]:
                    vals = []
                    for d in arm["deliveries"]:
                        v = d.get(key)
                        if v not in vals:
                            vals.append(v)
                    return vals

                fields = ("ad_id", "ad_copy", "cta", "media_path", "scope_id", "delivery_date", "video_window")
                differing = []
                identical = []
                for fld in fields:
                    per_arm = [_arm_vals(a, fld) for a in arms_out]
                    if any(x != per_arm[0] for x in per_arm[1:]):
                        differing.append(fld)
                    else:
                        identical.append(fld)
                spend_vals = [a["pooled_spend_usd"] for a in arms_out]
                if any(abs(s - spend_vals[0]) > 1e-6 for s in spend_vals[1:]):
                    differing.append("pooled_spend_usd")
                else:
                    identical.append("pooled_spend_usd")
                diff_diag = {
                    "differing_observed_dimensions": differing,
                    "identical_observed_dimensions": identical,
                    "multi_delivery_arm_present": any(a["delivery_count"] > 1 for a in arms_out),
                }

            comparisons_out.append(
                {
                    "comparison_id": comp_id,
                    "reported_on": meta["reported_on"],
                    "assignment_method": meta["assignment_method"],
                    "changed_element": meta["changed_element"],
                    "held_fixed": meta["held_fixed"],
                    "arms": arms_out,
                    "arm_diff_diagnostics": diff_diag,
                }
            )

        return {"case_id": case_id, "as_of": as_of, "comparisons": comparisons_out}

    def get_creatives_and_video_segments(
        self,
        case_id: str,
        include_peers: bool = False,
        media_index: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        deliveries = self._get_deliveries_for_scopes(scope_ids, as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]
        delivered_ad_ids = {d["ad_id"] for d in deliveries}

        if delivered_ad_ids:
            ph_ad = ",".join("?" for _ in delivered_ad_ids)
            ads_rows = self._fetchall(
                "ads",
                f"SELECT * FROM ads WHERE ad_id IN ({ph_ad}) ORDER BY ad_id",
                sorted(delivered_ad_ids),
            )
        else:
            ads_rows = self._fetchall(
                "ads",
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                (req["campaign_id"],),
            )
        if include_peers:
            peer_rows = self._fetchall(
                "ads",
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
                (req["campaign_id"],),
            )
            ads_rows = ads_rows + peer_rows

        creatives_out: List[Dict[str, Any]] = []
        for a in ads_rows:
            item = dict(a)
            item["delivered_in_case"] = a["ad_id"] in delivered_ad_ids
            mp = a.get("media_path") or ""
            if media_index and mp in media_index:
                ms = media_index[mp]
                item["media_summary"] = {
                    k: ms.get(k)
                    for k in ("media_type", "summary", "visible_text_ocr", "edge_or_footer_details", "silent_legibility", "timeline_notes")
                    if ms.get(k)
                }
            creatives_out.append(item)

        segments_by_delivery: List[Dict[str, Any]] = []
        if delivery_ids:
            ph = ",".join("?" for _ in delivery_ids)
            seg_rows = self._fetchall(
                "video_segment_metrics",
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({ph}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms, segment_end_ms
                """,
                (*delivery_ids, as_of),
            )
            deliv_lookup = {d["delivery_id"]: d for d in deliveries}
            grouped: Dict[str, List[Dict[str, Any]]] = {}
            for r in seg_rows:
                grouped.setdefault(r["delivery_id"], []).append(r)
            for did, segs in sorted(grouped.items()):
                d = deliv_lookup[did]
                min_s = min(int(s["segment_start_ms"]) for s in segs)
                max_e = max(int(s["segment_end_ms"]) for s in segs)
                formatted_segs = []
                for s in segs:
                    ps = int(s["playbacks_at_start"])
                    pe = int(s["playbacks_at_end"])
                    cc = s["cta_clicks"]
                    formatted_segs.append(
                        {
                            "segment_report_id": s["segment_report_id"],
                            "segment_start_ms": int(s["segment_start_ms"]),
                            "segment_end_ms": int(s["segment_end_ms"]),
                            "timestamp_range": format_ms_range(int(s["segment_start_ms"]), int(s["segment_end_ms"])),
                            "playbacks_at_start": ps,
                            "playbacks_at_end": pe,
                            "retention_pct": round(100.0 * pe / ps, 2) if ps > 0 else None,
                            "cta_clicks": cc,
                            "cta_clicks_per_100_starts": (
                                round(100.0 * cc / ps, 2) if (cc is not None and ps > 0) else None
                            ),
                            "reported_on": s["reported_on"],
                        }
                    )
                segments_by_delivery.append(
                    {
                        "delivery_id": did,
                        "ad_id": d["ad_id"],
                        "scope_id": d["scope_id"],
                        "served_playback_window": {
                            "start_ms": min_s,
                            "end_ms": max_e,
                            "range_str": format_ms_range(min_s, max_e),
                            "duration_s": round((max_e - min_s) / 1000.0, 2),
                        },
                        "segments": formatted_segs,
                    }
                )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "creatives": creatives_out,
            "video_segments_by_delivery": segments_by_delivery,
        }

    def get_reference_delivery(
        self,
        delivery_id: str,
        case_id: str,
        media_index: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        req = self.get_request(case_id)
        as_of = req["as_of"]
        delivery = self._fetchone(
            "delivery_report",
            "SELECT * FROM delivery_report WHERE delivery_id = ? AND delivery_date <= ?",
            (delivery_id, as_of),
        )
        if delivery is None:
            return {
                "found": False,
                "delivery_id": delivery_id,
                "as_of": as_of,
                "reason": "Delivery not found or delivery_date > as_of.",
            }

        scope = self._fetchone("case_scopes", "SELECT * FROM case_scopes WHERE scope_id = ?", (delivery["scope_id"],))
        ad = self._fetchone("ads", "SELECT * FROM ads WHERE ad_id = ?", (delivery["ad_id"],))
        outcome_rows = self._fetchall(
            "outcome_reports",
            """
            SELECT * FROM outcome_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY stage DESC, reported_on DESC, report_id DESC
            """,
            (delivery_id, as_of),
        )
        sec_rows = self._fetchall(
            "secondary_reports",
            """
            SELECT * FROM secondary_reports
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY reported_on DESC, report_id DESC
            """,
            (delivery_id, as_of),
        )
        seg_rows = self._fetchall(
            "video_segment_metrics",
            """
            SELECT * FROM video_segment_metrics
            WHERE delivery_id = ? AND reported_on <= ?
            ORDER BY segment_start_ms, segment_end_ms
            """,
            (delivery_id, as_of),
        )

        # Compute convenience rates on the reference delivery's own outcome & secondary reports
        spend = float(delivery["spend_usd"])
        for r in outcome_rows:
            if r["count"] is not None and r["count"] > 0:
                r["computed_cost_per_event_usd"] = round(spend / r["count"], 2)
            else:
                r["computed_cost_per_event_usd"] = None
        for r in sec_rows:
            if r["numerator"] is not None and r["denominator"]:
                r["computed_rate_pct"] = round(100.0 * r["numerator"] / r["denominator"], 2)
            else:
                r["computed_rate_pct"] = None

        ad_out = dict(ad) if ad else None
        if ad_out and media_index and ad_out.get("media_path") in media_index:
            ad_out["media_summary"] = media_index[ad_out["media_path"]]

        return {
            "found": True,
            "case_id": case_id,
            "as_of": as_of,
            "delivery": delivery,
            "scope": scope,
            "ad": ad_out,
            "outcome_reports": outcome_rows,
            "secondary_reports": sec_rows,
            "video_segment_metrics": seg_rows,
        }

    def get_ad_by_id(self, ad_id: str) -> Optional[Dict[str, Any]]:
        return self._fetchone("ads", "SELECT * FROM ads WHERE ad_id = ?", (ad_id,))

    def list_referenced_media_paths(self, include_sample: bool = True) -> List[Dict[str, Any]]:
        """Return all unique non-empty media_paths referenced by campaign/peer ads with representative metadata."""
        rows = self._fetchall(
            "ads",
            "SELECT ad_id, campaign_id, brand, ad_source, media_path, ad_copy, cta FROM ads WHERE media_path != '' ORDER BY media_path, ad_id",
        )
        by_path: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            mp = r["media_path"]
            if mp not in by_path:
                by_path[mp] = {
                    "media_path": mp,
                    "brand": r["brand"],
                    "campaign_id": r["campaign_id"],
                    "ad_ids": [r["ad_id"]],
                    "ad_sources": [r["ad_source"]],
                }
            else:
                by_path[mp]["ad_ids"].append(r["ad_id"])
                if r["ad_source"] not in by_path[mp]["ad_sources"]:
                    by_path[mp]["ad_sources"].append(r["ad_source"])
        return list(by_path.values())

    def audit_source_id(self, source_id: str, as_of: str, case_id: str) -> Dict[str, Any]:
        """Verify that a cited source_id exists and satisfies reported_on/delivery_date <= as_of."""
        sid = (source_id or "").strip()
        if not sid:
            return {"valid": False, "reason": "Empty source_id"}

        if sid.startswith("case_"):
            exists = sid in self.requests_by_id
            return {"valid": exists, "reason": None if exists else f"Unknown case {sid}"}

        if sid.startswith("scope_"):
            row = self._fetchone("case_scopes", "SELECT scope_id FROM case_scopes WHERE scope_id = ?", (sid,))
            return {"valid": row is not None, "reason": None if row else f"Unknown scope {sid}"}

        if sid.startswith("ad_"):
            row = self._fetchone("ads", "SELECT ad_id FROM ads WHERE ad_id = ?", (sid,))
            return {"valid": row is not None, "reason": None if row else f"Unknown ad {sid}"}

        if sid.startswith("delivery_"):
            row = self._fetchone(
                "delivery_report", "SELECT delivery_id, delivery_date FROM delivery_report WHERE delivery_id = ?", (sid,)
            )
            if not row:
                return {"valid": False, "reason": f"Unknown delivery {sid}"}
            if row["delivery_date"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} delivery_date {row['delivery_date']} > as_of {as_of}"}
            return {"valid": True, "reason": None}

        if sid.startswith("outcome-report_"):
            row = self._fetchone(
                "outcome_reports", "SELECT report_id, reported_on FROM outcome_reports WHERE report_id = ?", (sid,)
            )
            if not row:
                return {"valid": False, "reason": f"Unknown outcome report {sid}"}
            if row["reported_on"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} reported_on {row['reported_on']} > as_of {as_of}"}
            return {"valid": True, "reason": None}

        if sid.startswith("secondary-report_"):
            row = self._fetchone(
                "secondary_reports", "SELECT report_id, reported_on FROM secondary_reports WHERE report_id = ?", (sid,)
            )
            if not row:
                return {"valid": False, "reason": f"Unknown secondary report {sid}"}
            if row["reported_on"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} reported_on {row['reported_on']} > as_of {as_of}"}
            return {"valid": True, "reason": None}

        if sid.startswith("ad-limit_"):
            row = self._fetchone(
                "ad_limits", "SELECT limit_id, reported_on, effective_on FROM ad_limits WHERE limit_id = ?", (sid,)
            )
            if not row:
                return {"valid": False, "reason": f"Unknown ad limit {sid}"}
            if row["reported_on"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} reported_on {row['reported_on']} > as_of {as_of}"}
            return {"valid": True, "effective_on": row["effective_on"], "reason": None}

        if sid.startswith("ab-test_"):
            row = self._fetchone(
                "ab_tests",
                "SELECT comparison_id, MIN(reported_on) AS reported_on FROM ab_tests WHERE comparison_id = ? GROUP BY comparison_id",
                (sid,),
            )
            if not row:
                return {"valid": False, "reason": f"Unknown ab-test {sid}"}
            if row["reported_on"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} reported_on {row['reported_on']} > as_of {as_of}"}
            return {"valid": True, "reason": None}

        if sid.startswith("video-segment_"):
            row = self._fetchone(
                "video_segment_metrics",
                "SELECT segment_report_id, reported_on FROM video_segment_metrics WHERE segment_report_id = ?",
                (sid,),
            )
            if not row:
                return {"valid": False, "reason": f"Unknown video segment {sid}"}
            if row["reported_on"] > as_of:
                return {"valid": False, "cutoff_leak": True, "reason": f"{sid} reported_on {row['reported_on']} > as_of {as_of}"}
            return {"valid": True, "reason": None}

        # Allow brief filenames like "starbucks.md" or "campaign_briefs/starbucks.md" if cited
        if sid.endswith(".md"):
            name = Path(sid).name
            exists = (self.dataset_dir / "campaign_briefs" / name).is_file()
            return {"valid": exists, "reason": None if exists else f"Unknown brief {sid}"}

        return {"valid": False, "reason": f"Unrecognized source_id format: {sid}"}
