# Dual-Format SLM Benchmark Guide

The benchmark harness (`src/stillcent_sms/benchmark/`) evaluates local GGUF
small language models head-to-head on two grounding wire formats—**Format A
(Offsets)** vs. **Format B (Verbatim Text-Only + Deterministic Host Offset
Resolution)**—using a single model load, real `alert-analysis/3` advisory
evidence, and four core metric groups.

## 1. Format A vs. Format B

Both formats produce the exact same downstream host semantic contract
(`stillcent.alert-extractor/2`), validated via
`parse_and_normalize_extraction(..., strict_span_coordinates=True)`:

| Format | Prompt & GBNF Grammar | Model Output Evidence | Host Resolution |
|---|---|---|---|
| **Format A (`format_a_offsets`)** | `configs/sms_processing/prompts/sms-extractor.txt` + `grammars/sms-extractor.gbnf` | `{"start_scalar": 0, "end_scalar": 12, "text": "INR 1,250.00"}` | Evaluated under both `strict_span_coordinates=True` and `strict_span_coordinates=False` to measure exact character-offset error rate directly. |
| **Format B (`format_b_text_only`)** | `configs/sms_processing/prompts/sms-extractor-text-only.txt` + `grammars/sms-extractor-text-only.gbnf` | `"INR 1,250.00"` (verbatim substring only) | `resolve_text_only_extraction` deterministically resolves each substring to exact 0-based Unicode-scalar `(start_scalar, end_scalar, text)` via exact match, anchor-proximity disambiguation for repeated substrings, and whitespace/casefold fallback, then validates strictly. |

Comparing Format A and Format B on the same model and dataset quantifies
whether small models lose exact-match accuracy by miscounting Unicode-scalar
indices (`span_offset_error_rate`) and whether offloading offset indexing to
deterministic host code recovers accuracy and latency.

> **GBNF trailing-whitespace fix**: Both `configs/sms_processing/grammars/sms-extractor.gbnf`
> and `configs/sms_processing/grammars/sms-extractor-text-only.gbnf` terminate
> their `root` production immediately after the closing JSON object (`root ::= ws (none | abstain | posted)`
> with no trailing `ws`). This prevents constrained-decoded GGUF models from
> emitting trailing whitespace loops until `max_tokens` and ensures clean
> `finish_reason == "stop"` termination.

## 2. Four core metric groups

Every benchmark run computes and stores all 4 metric groups (`src/stillcent_sms/benchmark/metrics.py`):

1. **`decision`** — Classification & failure discipline:
   - `accuracy`, `macro_f1`, `posted_precision`, `posted_recall`, `posted_f1`
   - `hard_negative_fpr` (overall `none` false-positive rate and specifically on
     `macro_group == "hard_negative"` rows falsely predicted as `posted`)
   - `abstain_recall`, `prefilter_excluded_count`, `prefilter_false_exclusions`
   - `malformed_count`, `runtime_failure_count`, `confusion_matrix`,
     `reason_code_counts`
2. **`exact_match`** — Strict end-to-end transaction correctness:
   - `strict_end_to_end_exact_match` (all rows: decision + normalized
     amount/currency + direction + account + counterparty + valid grounded spans)
   - `strict_posted_exact_match` (gold `posted` rows)
   - `strict_coordinate_exact_match` vs. `resolved_span_exact_match` (isolating
     the exact offset-counting penalty under Format A)
3. **`per_field`** — Granular extraction & channel breakdown:
   - `amount_currency_accuracy`, `direction_accuracy`, `account_accuracy`
     (including exact `null` matching), `counterparty_accuracy` (including
     exact `null` matching)
   - `span_offset_error_rate`
   - `by_channel` breakdown (`sms`, `app_notification`, `email_notification`)
4. **`efficiency`** — On-device resource & speed proxies:
   - `gguf_size_mb`
   - `tokens_per_sec` (total completion tokens / total generation seconds across
     model-invoked rows)
   - `ms_per_alert_mean`, `ms_per_alert_p50`, `ms_per_alert_p95`,
     `ms_per_alert_max`

Note: Host desktop/WSL latency is a relative model-to-model proxy, not mobile
device latency.

## 3. Running benchmarks

All benchmark commands print aggregate-safe JSON only and keep private reports
under `PRIVATE_DATA/sms_processing/benchmarks/<run_id>/report.json` (zero raw
message text or raw model outputs in `report.json`).

### Benchmark against the labeled Dataset Studio `test` split

```bash
python scripts/run_sms_processing.py benchmark-run \
  --gguf MODELS/LFM2.5-1.2B-Instruct-Q4_K_M.gguf \
  --source studio-test \
  --format both \
  --model-name "LFM2.5-1.2B-Instruct-Q4_K_M"
```

When `--source studio-test` is used, the runner verifies
`verify_split_isolation(store)["ok"]` before evaluating so leaked splits fail
closed.

### Benchmark against `global-alerts-v1.json` or an external JSONL file

```bash
# Public synthetic multi-channel global-alerts-v1.json vector set
python scripts/run_sms_processing.py benchmark-run \
  --gguf MODELS/Qwen3.5-0.8B-Q4_K_M.gguf \
  --source global-alerts \
  --format both

# Custom JSONL dataset
python scripts/run_sms_processing.py benchmark-run \
  --gguf MODELS/gemma-4-E2B-it-Q4_K_M.gguf \
  --source jsonl \
  --dataset PRIVATE_DATA/sms_processing/exports/colab-v1/test.jsonl \
  --format both
```

Key optional flags:

- `--format format_a|format_b|both` (default: `both`)
- `--n-ctx 4096`, `--n-gpu-layers -1`, `--seed 0`, `--max-tokens 512`
- `--no-grammar` (disable GBNF constrained decoding), `--no-prefilter`
- `--db <path>` (override default `PRIVATE_DATA/sms_processing/studio/dataset_studio.sqlite3`)

Pressing `Ctrl+C` during a run marks the run `interrupted`, persists completed
predictions to SQLite, and exits with code `130`.

### Compare saved runs

```bash
# Print aggregate comparison table across all benchmark runs in SQLite
python scripts/run_sms_processing.py benchmark-compare
```

You can also open `python scripts/run_sms_processing.py studio-serve` and switch
to **Tab 3 — Benchmark Comparison** for the interactive leaderboard, paired
Format A vs. Format B grouped bar charts, confusion matrices, side-by-side Gold
vs. Predicted error inspector, and the one-click **Run Official `studio-test`
Benchmark** trigger (`POST /api/slm/run-benchmark`). The interactive trigger
uses the Persistent Model Bar's loaded GGUF model, wire format selection, GBNF
grammar toggle, and optional live system prompt override, enforces
`verify_split_isolation(store)["ok"]` fail-closed, streams live progress, and
auto-saves results to SQLite and aggregate-safe `report.json` before refreshing
the comparison view.

## 4. Candidate on-device SLM slate

The benchmark harness is strictly model-agnostic—model weights, chat templates,
and quantization choices live in runtime configuration rather than hardcoded
branches. The active evaluation slate spans sub-300M to 2B-class local GGUF
candidates (typically swept across `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`,
`Q8_0` as available):

| Candidate Model | Parameter Class | Role in Slate |
|---|---|---|
| **LFM3-1.7B** | ~1.7B | Next-gen hybrid Liquid architecture candidate for accuracy ceiling under mobile RAM budgets |
| **LFM2.5-1.2B-Instruct** | ~1.2B | Primary 1B-class hybrid baseline balancing speed and structured JSON reliability |
| **Qwen3.5-0.8B / Qwen3.5-2B** | 0.8B / 2B | Compact and mid-size multilingual dense baselines (strong non-USD/EU currency handling) |
| **FunctionGemma-270M** | ~270M | Ultra-compact function-calling / structured-output specialist for low-RAM devices and fine-tuning |
| **Granite-4.0-Nano** | Sub-1B / Nano | Enterprise-oriented compact instruction model for structured extraction comparison |
| **Gemma 4 E2B** | ~2B effective | Multimodal/efficient 2B-class upper-bound quality reference |
| **1-bit Bonsai (optional track)** | Extreme-quant (`Q1_0`) | Experimental 1-bit quantization track evaluated separately when `llama.cpp` runtime support is available |

## 5. Stateful pipeline mechanics tests

End-to-end deterministic host pipeline mechanics (same-source admission,
prefilter and `none` tombstones, 5-minute duplicate window, crash recovery,
concurrency, and LIN-1 regressions) remain verified independently in
[tests/sms_processing/test_pipeline_mechanics.py](../tests/sms_processing/test_pipeline_mechanics.py)
using `SyntheticPipelineRun` and `SuppliedRuntime`.
