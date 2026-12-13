# Token Usage and Cost Report

- **Generated (UTC):** 2026-12-13T10:14:57.019820+00:00
- **Scored Requests Evaluated:** 500
- **Total Model Calls:** 2,479
- **Total Input Tokens (uncached + cache write + cache read):** 17,292,430 (4,080,178 uncached, 1,531,589 cache write, 11,680,663 cache read)
- **Total Output Tokens:** 1,520,503
- **Total Tokens:** 18,812,933
- **Average Tokens per Request:** 37,625.9
- **Estimated Total Cost (USD):** $29.1240
- **Estimated Average Cost per Request (USD):** $0.05825

## Per-Model Breakdown

| Provider | Model | Calls | Uncached Input | Cache Write | Cache Read | Total Input | Output | Total Tokens | Avg Tokens/Req | Est. Cost (USD) | Avg Cost/Req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anthropic | `claude-haiku-4-5-20251001` | 1,453 | 2,238,246 | 826,421 | 6,046,140 | 9,110,807 | 741,997 | 9,852,804 | 19,705.6 | $7.5859 | $0.01517 |
| anthropic | `claude-sonnet-4-6` | 1,026 | 1,841,932 | 705,168 | 5,634,523 | 8,181,623 | 778,506 | 8,960,129 | 17,920.3 | $21.5381 | $0.04308 |
| **TOTAL** | **All Models** | **2,479** | **4,080,178** | **1,531,589** | **11,680,663** | **17,292,430** | **1,520,503** | **18,812,933** | **37,625.9** | **$29.1240** | **$0.05825** |

## Breakdown by Pipeline Stage

| Stage (`call_type`) | Calls | Total Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
|---|---:|---:|---:|---:|---:|
| `agent` | 1,797 | 15,618,359 | 1,362,310 | 16,980,669 | $25.1895 |
| `evaluator` | 500 | 1,441,667 | 57,729 | 1,499,396 | $1.7303 |
| `vlm_index` | 80 | 99,347 | 48,281 | 147,628 | $1.0223 |
| `vlm_tool` | 102 | 133,057 | 52,183 | 185,240 | $1.1819 |

## Pricing Schedule Used (Anthropic API, USD per 1M Tokens)

- `claude-sonnet-4-6`: $3.00 input, $3.75 cache write (5m ephemeral), $0.30 cache read, $15.00 output
- `claude-haiku-4-5-20251001`: $1.00 input, $1.25 cache write (5m ephemeral), $0.10 cache read, $5.00 output
