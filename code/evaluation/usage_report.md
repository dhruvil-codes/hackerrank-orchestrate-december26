# Token Usage and Cost Report

- **Generated (UTC):** 2026-12-13T10:33:38.550596+00:00
- **Scored Requests Evaluated:** 500
- **Total Model Calls:** 2,549
- **Total Input Tokens (uncached + cache write + cache read):** 17,895,528 (4,140,379 uncached, 1,586,836 cache write, 12,168,313 cache read)
- **Total Output Tokens:** 1,567,077
- **Total Tokens:** 19,462,605
- **Average Tokens per Request:** 38,925.2
- **Estimated Total Cost (USD):** $30.2059
- **Estimated Average Cost per Request (USD):** $0.06041

## Per-Model Breakdown

| Provider | Model | Calls | Uncached Input | Cache Write | Cache Read | Total Input | Output | Total Tokens | Avg Tokens/Req | Est. Cost (USD) | Avg Cost/Req |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anthropic | `claude-haiku-4-5-20251001` | 1,465 | 2,248,543 | 842,073 | 6,123,234 | 9,213,850 | 749,565 | 9,963,415 | 19,926.8 | $7.6613 | $0.01532 |
| anthropic | `claude-sonnet-4-6` | 1,084 | 1,891,836 | 744,763 | 6,045,079 | 8,681,678 | 817,512 | 9,499,190 | 18,998.4 | $22.5446 | $0.04509 |
| **TOTAL** | **All Models** | **2,549** | **4,140,379** | **1,586,836** | **12,168,313** | **17,895,528** | **1,567,077** | **19,462,605** | **38,925.2** | **$30.2059** | **$0.06041** |

## Breakdown by Pipeline Stage

| Stage (`call_type`) | Calls | Total Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
|---|---:|---:|---:|---:|---:|
| `agent` | 1,867 | 16,219,679 | 1,408,880 | 17,628,559 | $26.2696 |
| `evaluator` | 500 | 1,443,445 | 57,733 | 1,501,178 | $1.7321 |
| `vlm_index` | 80 | 99,347 | 48,281 | 147,628 | $1.0223 |
| `vlm_tool` | 102 | 133,057 | 52,183 | 185,240 | $1.1819 |

## Pricing Schedule Used (Anthropic API, USD per 1M Tokens)

- `claude-sonnet-4-6`: $3.00 input, $3.75 cache write (5m ephemeral), $0.30 cache read, $15.00 output
- `claude-haiku-4-5-20251001`: $1.00 input, $1.25 cache write (5m ephemeral), $0.10 cache read, $5.00 output
