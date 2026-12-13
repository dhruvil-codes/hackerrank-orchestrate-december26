# Campaign Allocation and Creative Decision Agent (Orchestrate Dec-26)

A multi-turn Anthropic Claude tool-calling agent for marketing campaign allocation, creative audits, and experiment analysis. It pairs read-only SQLite tools that enforce `as_of` cutoffs in SQL with Claude Sonnet Vision media inspection, deterministic financial calculators, an 18-invariant self-correction verifier, and an independent hybrid evaluator.

## Setup

1. Ensure Python 3.11+ and `ffmpeg`/`ffprobe` are installed and on `PATH`.
2. If you unpacked `code.zip`, place its contents in `code/` beside the supplied `dataset/` directory so relative paths match the repository layout (or pass `--dataset-dir /path/to/dataset` to `main.py`).
3. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r code/requirements.txt
   ```
4. Configure your Anthropic API key (keep `.env` out of version control):
   ```bash
   cp code/.env.example .env
   # Set ANTHROPIC_API_KEY=... in .env (or export ANTHROPIC_API_KEY=...)
   ```

## Reproduce `output.csv` (Single Command)

From the repository root (with `dataset/` intact):

```bash
python3 code/main.py --index-media --resume --concurrency 6
```

This pre-indexes all referenced creative images and videos into `code/cache/media_index.json`, runs the multi-turn agent across all 500 scored requests in `dataset/marketing_requests.csv`, writes `output.csv` at the repository root, saves structured per-case traces under `code/traces/`, and appends per-call token and cost records to `code/traces/usage_ledger.jsonl`.

### Evaluation and Verification Commands

```bash
# Run offline unit tests (64 tests: SQLite cutoff rules, math tools, media crops/windows, 37/37 gold verify_plan checks)
pytest -q code/tests/test_core.py

# Run agent on the 37 worked sample cases and compare against dataset/sample_output.csv
python3 code/main.py --dataset sample --resume --concurrency 6
python3 code/evaluation/sample_benchmark.py

# Run the independent 500-case evaluator -> code/evaluation/evaluation.md + code/evaluation/usage_report.md
python3 code/evaluation/main.py

# Validate output.csv and build submission archives
python3 code/package_submission.py --all
```

## Architecture

- **`code/db.py` (Read-Only SQLite Layer):** Opens all 8 SQLite databases in read-only URI mode (`mode=ro`) and binds every query to the request's `as_of` cutoff inside SQL. It excludes non-qualifying `Operational dashboard export` and `Dashboard placeholder` outcome snapshots, surfaces all secondary metrics (including dual-metric `>=` gates), partitions `ad_limits` into active (`effective_on <= as_of`), superseded provisional, and future-effective (`effective_on > as_of`) rows, computes multi-delivery A/B arm totals with confounder diagnostics, and extracts served video playback windows (`[min(segment_start_ms), max(segment_end_ms)]`).
- **`code/media_tools.py` (Multimodal VLM Pipeline):** Pre-indexes all 80 unique referenced creative assets (`.jpg`, multi-card carousels, and `.mp4` keyframes) into `code/cache/media_index.json` using `ffmpeg`, Pillow, and `claude-sonnet-4-6` Vision. During case execution, `inspect_creative_media` performs live inspection on exact image crops (`crop_top_pct`, returning both kept and removed strips) and exact served video playback windows (`[start_ms, end_ms]` with burned-in `MM:SS` timestamp badges).
- **`code/math_tools.py` (Deterministic Calculators):** Exposed via `compute_plan_math` for greedy allocation (including `net_value` return-per-dollar ranking and shared cross-ad caps), indivisible signed block floor projections, `net_value` full-budget reservations with positive-value gating, unresolved cohort worst/best-case bounds, combinatorial multi-market bundle optimization, and test cost, roster, and calendar feasibility (`start_date` as day 0 + `ceil(required / daily)` + `review_days`).
- **`code/verifier.py` (18-Invariant Verifier):** Runs automatically inside `submit_campaign_plan` so the agent fixes any failed invariant before finalizing. Checks budget reconciliation, scope eligibility, scope and active `ad_limits` caps, secondary limit compliance, 100% eligible-scope `decision_metrics_json` coverage, SQLite ground-truth metric matching (including prompt-signed per-ad `net_value` arithmetic), zero `as_of` cutoff leaks across every cited `source_id`, comparison and test-feasibility math, minimum-outcome gates, and dual secondary constraints.
- **`code/agent.py` (Multi-Turn Agent and Routing):** Exposes 9 structured tools (`get_case_context`, `get_deliveries_and_performance`, `get_ad_limits`, `get_ab_tests`, `get_creatives_and_video_segments`, `get_reference_delivery`, `inspect_creative_media`, `compute_plan_math`, `submit_campaign_plan`). Routes complex multimodal, A/B, bundle, cohort-bound, finance, calendar, peer-target, and visual-handoff requests directly to `claude-sonnet-4-6`, and starts routine SQL allocation requests on `claude-haiku-4-5-20251001` with automatic escalation to `claude-sonnet-4-6` on any `verify_plan` failure or live `inspect_creative_media` call.

## How Comparison Results Are Used

- **Completed A/B Tests (`reported_on <= as_of`):** `get_ab_tests` joins each arm's deliveries to ads, outcomes, secondary metrics, and video segment windows and runs programmatic `arm_diff_diagnostics`. The agent credits a single creative edit only when other elements (CTA, copy, media asset, video playback window, audience, offer, spend) stayed fixed; when another element changed, it flags the test as confounded and refuses single-element credit.
- **Multi-Delivery Arms:** Multiple deliveries within an arm are pooled only when `assignment_method` confirms clean, deduplicated preassignment. Contaminated runs (such as legacy CRM household double-assignment) are left unpooled and trigger a clean rerun proposal.
- **Proposed Follow-Up Tests:** Follow-up comparisons isolate one variable, specify a primary and secondary `decision_rule`, and compute `estimated_cost_usd`, `available_for_test_usd` (equal to rollout `unallocated_budget_usd`), `fits_budget`, and `fits_deadline` (only when the request gives a test result deadline). Proposed test costs are never subtracted from rollout `unallocated_budget_usd`.

## How the Evaluator Reviews Decisions

`code/evaluation/main.py` audits all 500 scored requests in `output.csv` together with their recorded agent traces (`code/traces/case_*.json`) and writes `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Each case is reviewed across three dimensions (**Evidence**, **Reasoning**, **Decision**) using two layers:

1. **Deterministic Audit:** Re-runs all 18 `verify_plan` invariants against read-only SQLite ground truth, checks trace tool-retrieval coverage and zero `as_of` cutoff leaks, and checks 17 counterfactual request pairs (such as top-76% crop approved vs. locked full image, worst-case cohort bounds, per-market vs. account-wide caps, test start-date and roster shifts, clean pooling vs. CRM overlap, and visual/language trafficking handoffs).
2. **Structured LLM-as-Judge Review:** Calls `claude-haiku-4-5-20251001` via forced Anthropic structured tool-use (`submit_verdict`, 0/500 parse fallbacks) grounded with SQLite eligible scope caps, active `ad_limits`, controlling metrics, and the agent's trace summary.

On the submitted 500-case run, `verify_plan` passed **500/500 (100.0%)**, counterfactual pair checks passed **17/17 (100.0%)**, and the full hybrid evaluator recorded **422 PASS / 20 WARN / 58 FAIL (84.4% overall; Evidence 95.0%, Reasoning 86.6%, Decision 89.2%)**.

## Model Costs, Routing, and Nondeterminism

- **Exact Final Run Usage (`code/evaluation/usage_report.md`):**
  - **Total calls:** 2,549 across all stages (`agent`: 1,867, `evaluator`: 500, `vlm_tool`: 102, `vlm_index`: 80)
  - **Total tokens:** 19,462,605 (17,895,528 input: 4,140,379 uncached, 1,586,836 cache write, 12,168,313 cache read; 1,567,077 output; 38,925.2 avg tokens/request)
  - **Per-model split:** `claude-sonnet-4-6` ran 1,084 calls (9,499,190 tokens, $22.5446); `claude-haiku-4-5-20251001` ran 1,465 calls (9,963,415 tokens, $7.6613)
  - **Total estimated cost:** **$30.21** ($30.2059 exact), or **$0.0604 per request** ($0.06041 exact)
- **Caching and Cost Controls:** Anthropic ephemeral prompt caching (`cache_control: {"type": "ephemeral"}`) is applied to the system prompt, tool definitions, and first tool-result turn, yielding 12.17M cached input token reads. Both the 80-asset VLM pre-index (`$1.0223`) and live crop/window VLM inspections (`$1.1819`) are cached on disk under `code/cache/`.
- **Nondeterminism and Reproducibility:** `code/llm_client.py` inspects the installed `anthropic` SDK signature before sending optional parameters and omits `temperature` on Anthropic SDK 2.20 / Claude 4.6 where the parameter is not exposed. Because LLM decoding is not bitwise deterministic across API runs, minor wording differences in prose fields (`rationale`, `detail`, `finding`, `proposed_change`) are expected on re-runs. Numeric allocations, `unallocated_budget_usd`, SQLite-backed `decision_metrics_json`, cutoff safety, and constraint satisfaction remain tightly anchored by deterministic SQL ordering, `compute_plan_math`, the 18-invariant `verify_plan` gate, and the disk-cached VLM index.
