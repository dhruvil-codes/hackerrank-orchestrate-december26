# Token Usage and Cost Report

- **Generated (UTC):** 2026-12-13T10:07:21.836838+00:00
- **Scored Requests Evaluated:** 500
- **Total Model Calls:** 2,470
- **Total Input Tokens (uncached + cache write + cache read):** 16,600,769 (3,458,662 uncached, 1,517,058 cache write, 11,625,049 cache read)
- **Total Output Tokens:** 1,498,818
- **Total Tokens:** 18,099,587
- **Average Tokens per Request:** 36,199.2
- **Estimated Total Cost (USD):** $28.3703
- **Estimated Average Cost per Request (USD):** $0.05674

## Per-Model Breakdown

| Provider | Model | Calls | Uncached Input | Cache Write | Cache Read | Total Input | Output | Total Tokens | Avg Tokens/Req | Est. Cost (USD) | Avg Cost/Req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anthropic | `claude-haiku-4-5-20251001` | 1,444 | 1,616,730 | 811,890 | 5,990,526 | 8,419,146 | 720,312 | 9,139,458 | 18,278.9 | $6.8322 | $0.01366 |
| anthropic | `claude-sonnet-4-6` | 1,026 | 1,841,932 | 705,168 | 5,634,523 | 8,181,623 | 778,506 | 8,960,129 | 17,920.3 | $21.5381 | $0.04308 |
| **TOTAL** | **All Models** | **2,470** | **3,458,662** | **1,517,058** | **11,625,049** | **16,600,769** | **1,498,818** | **18,099,587** | **36,199.2** | **$28.3703** | **$0.05674** |

## Breakdown by Pipeline Stage

| Stage (`call_type`) | Calls | Total Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
|---|---:|---:|---:|---:|---:|
| `agent` | 1,788 | 15,543,004 | 1,355,665 | 16,898,669 | $25.1273 |
| `evaluator` | 500 | 825,361 | 42,689 | 868,050 | $1.0388 |
| `vlm_index` | 80 | 99,347 | 48,281 | 147,628 | $1.0223 |
| `vlm_tool` | 102 | 133,057 | 52,183 | 185,240 | $1.1819 |

## Pricing Schedule Used (Anthropic API, USD per 1M Tokens)

- `claude-sonnet-4-6`: $3.00 input, $3.75 cache write (5m ephemeral), $0.30 cache read, $15.00 output
- `claude-haiku-4-5-20251001`: $1.00 input, $1.25 cache write (5m ephemeral), $0.10 cache read, $5.00 output
