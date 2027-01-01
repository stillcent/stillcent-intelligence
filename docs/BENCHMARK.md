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

The benchmark and fine-tuning harnesses are strictly model-agnostic—model
weights, HF repo IDs, chat-template flags (such as `enable_thinking: false`
for Qwen3/Qwen3.5), LoRA target modules, and quantization sweeps live in
`configs/training/models/*.yaml` rather than hardcoded branches. The canonical
7-model evaluation and SFT slate (synchronized 1:1 with
[scripts/fetch_models.sh](../scripts/fetch_models.sh) and
`configs/training/models/`) spans 270M to 2B-class local GGUF candidates swept
across `Q3_K_M`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0`:

| Candidate Model | Config YAML | Parameter Class | Memory Class | GGUF Repo (`scripts/fetch_models.sh`) | Role in Slate |
|---|---|---|---|---|---|
| **Gemma-3-270M-IT** | `gemma-3-270m-it.yaml` | 270M | `sub_500m` | `unsloth/gemma-3-270m-it-GGUF` | Ultra-compact low-RAM baseline & fast SFT smoke-test candidate (gated HF repo) |
| **Qwen3-0.6B** | `qwen3-0.6b.yaml` | 0.6B | `sub_1b` | `unsloth/Qwen3-0.6B-GGUF` | Compact multilingual dense baseline (`enable_thinking: false`) |
| **Qwen3.5-0.8B** | `qwen3.5-0.8b.yaml` | 0.8B | `sub_1b` | `unsloth/Qwen3.5-0.8B-GGUF` | Sub-1B multilingual dense baseline with strong non-USD/EU currency handling (`enable_thinking: false`) |
| **LFM2.5-1.2B-Instruct** | `lfm2.5-1.2b-instruct.yaml` | 1.2B | `1b_class` | `unsloth/LFM2.5-1.2B-Instruct-GGUF` | Primary 1B-class hybrid baseline balancing speed and structured JSON reliability |
| **Arcee-Lite** | `arcee-lite.yaml` | 1.5B | `2b_class` | `arcee-ai/arcee-lite-GGUF` | Compact 1.5B instruction baseline for structured extraction comparison |
| **Qwen3-1.7B** | `qwen3-1.7b.yaml` | 1.7B | `2b_class` | `unsloth/Qwen3-1.7B-GGUF` | Mid-size multilingual dense candidate (`enable_thinking: false`) |
| **Gemma-4-E2B-IT** | `gemma-4-e2b-it.yaml` | ~2B effective | `2b_class` | `unsloth/gemma-4-E2B-it-GGUF` (+ `Q3_K_S`, `IQ4_XS`) | 2B-class upper-bound quality reference (gated HF repo) |

> **Excluded / experimental track**: 1-bit Bonsai (`Q1_0`) is currently excluded
> from `scripts/fetch_models.sh` because `llama.cpp` runtime support for `Q1_0`
> fails in the active environment. See [docs/TRAINING.md](TRAINING.md) for the
> fine-tuning workflow and YAML config hierarchy.

## 5. Stateful pipeline mechanics tests

End-to-end deterministic host pipeline mechanics (same-source admission,
prefilter and `none` tombstones, 5-minute duplicate window, crash recovery,
concurrency, and LIN-1 regressions) remain verified independently in
[tests/sms_processing/test_pipeline_mechanics.py](../tests/sms_processing/test_pipeline_mechanics.py)
using `SyntheticPipelineRun` and `SuppliedRuntime`.
