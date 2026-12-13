# Campaign Allocation & Creative Decision Agent (Orchestrate Dec-26)

A genuine multi-turn Anthropic Claude (`claude-sonnet-4-6`) tool-calling agent with multimodal Vision inspection, airtight `as_of` SQLite cutoff enforcement, deterministic financial/optimization calculators, an 18-invariant programmatic self-correction verifier, and an independent hybrid (deterministic + `claude-haiku-4-5-20251001` LLM-as-judge) evaluator.

## Setup

1. Python 3.11+ and `ffmpeg`/`ffprobe` installed on `PATH`.
2. Install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r code/requirements.txt
   ```
3. Configure your Anthropic API key (never commit `.env`):
   ```bash
   cp code/.env.example .env
   # Set ANTHROPIC_API_KEY=... in .env (or export ANTHROPIC_API_KEY=...)
   ```

## Reproduce `output.csv` (Single Command)

From the repository root (with `dataset/` intact):

```bash
python3 code/main.py --index-media --resume --concurrency 6
```

This pre-indexes all referenced creative images and videos into `code/cache/media_index.json`, runs the multi-turn Campaign Agent across all 500 scored requests in `dataset/marketing_requests.csv`, writes `output.csv` at the repository root, saves full structured traces under `code/traces/`, and logs exact per-call token/cost telemetry to `code/traces/usage_ledger.jsonl`.

### Additional Useful Commands

```bash
# Run offline unit tests (SQLite cutoff traps, math calculators, media cropping/windows, 37/37 gold verify_plan checks)
pytest -v code/tests/test_core.py

# Run agent on all 37 worked sample cases and score against dataset/sample_output.csv
python3 code/main.py --dataset sample --resume --concurrency 6
python3 code/evaluation/sample_benchmark.py

# Run independent full-dataset evaluator -> code/evaluation/evaluation.md + code/evaluation/usage_report.md
python3 code/evaluation/main.py

# Package and verify code.zip / output.csv / chat_transcript.zip
python3 code/package_submission.py --all
```

## Architecture

- **`code/db.py` (Read-Only SQLite Layer):** Opens all 8 databases in read-only URI mode (`mode=ro`) and binds every query to the request's `as_of` cutoff inside SQL. Excludes non-qualifying `Operational dashboard export` / `Dashboard placeholder` outcome snapshots, surfaces dual secondary metrics, partitions `ad_limits` into active (`effective_on <= as_of`), superseded provisional, and future-effective (`effective_on > as_of`), computes multi-delivery A/B arm totals + confounder diagnostics, and extracts served video playback windows (`[min(segment_start_ms), max(segment_end_ms)]`).
- **`code/media_tools.py` (Multimodal VLM Pipeline):** Pre-indexes all referenced `.jpg`/`.mp4` assets via `ffmpeg` + Pillow + Claude Sonnet Vision (`code/cache/media_index.json`), and provides live `inspect_creative_media` for exact image crops (`crop_top_pct`, returning both kept and removed strips) and exact served video playback windows (`[start_ms, end_ms]` with burned-in `MM:SS` badges).
- **`code/math_tools.py` (Deterministic Calculators):** Callable via `compute_plan_math` for greedy allocation (including `net_value` return-per-dollar ranking and shared cross-ad caps), indivisible block floor projections, `net_value` full-budget reservations with positive-value gating, unresolved cohort worst/best-case bounds, combinatorial multi-market bundle optimization, and test cost/roster/calendar feasibility (`start_date` day 0 + `ceil(req/daily)` + `review_days`).
- **`code/verifier.py` (18-Invariant Verifier):** Programmatically checks budget reconciliation, scope eligibility, scope/active `ad_limits` caps, secondary limit compliance, 100% eligible-scope `decision_metrics_json` coverage, SQLite ground-truth metric matching, zero `as_of` cutoff leaks across every cited `source_id`, comparison/test-feasibility math, min-outcome gates, and dual secondary requirements. Automatically runs inside `submit_campaign_plan` so the agent self-corrects any violation before finalizing.
- **`code/evaluation/main.py` (Independent Evaluator):** Audits every scored `case_id` across **Evidence**, **Reasoning**, and **Decision** by combining trace tool-retrieval checks, independent SQLite re-verification, counterfactual pair checks, and a `claude-haiku-4-5-20251001` LLM-as-judge pass.

## Comparison Handling, Nondeterminism & Cost Control

- **Comparisons:** Completed `ab_tests` (`reported_on <= as_of`) are checked via programmatic arm-diff diagnostics so single-element credit is granted only when other elements (CTA, copy, media, audience, offer, spend, video window) stayed fixed. Multi-delivery arms are pooled only when `assignment_method` confirms clean deduplicated preassignment. Proposed follow-up tests isolate one variable, state a clear primary+secondary `decision_rule`, and compute `estimated_cost_usd`, `available_for_test_usd` (`== unallocated_budget_usd`), `fits_budget`, and (only when a deadline exists) `fits_deadline` without subtracting test cost from rollout budget.
- **Nondeterminism & Reproducibility:** All agent, VLM, and judge calls use `temperature=0.0`, deterministic SQL ordering, deterministic Python math, and deterministic 18-invariant verification. Minor wording variance in prose fields (`rationale`, `detail`, `finding`) is normal across LLM runs, while numeric allocations, metrics, and pass/fail checks remain tightly anchored by `compute_plan_math` and `verify_plan`.
- **Cost Efficiency:** Anthropic ephemeral prompt caching (`cache_control: {"type": "ephemeral"}`) is applied to the system prompt, tool catalog, and multi-turn tool outputs, and both the media pre-index and live crop/window VLM responses are cached on disk, keeping a full 500-case scored run + media index + evaluation comfortably within $15–$25.
