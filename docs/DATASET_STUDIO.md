# Dataset Studio Guide

Dataset Studio (`src/stillcent_sms/studio/`) is StillCent's plain local SQLite
tool for exploring alert corpora, generating multi-channel synthetic data,
labeling examples with Tap-the-Word source grounding, running interactive local
GGUF SLM inference (single-sample X-Ray, filtered slice runs, and official
`studio-test` benchmarks), enforcing leakage-free template-disjoint splits, and
exporting training-ready JSONL bundles for Google Colab fine-tuning.

All private state stays local inside ignored `PRIVATE_DATA/sms_processing/`
with `0700` directory and `0600` file permissions. Zero third-party database
encryption drivers or OS keyring dependencies are required—Dataset Studio uses
Python's standard-library `sqlite3` in WAL mode.

## 1. Storage layout and privacy invariants

- **Default database path**: `PRIVATE_DATA/sms_processing/studio/dataset_studio.sqlite3`
- **Loopback-only local UI**: `studio-serve` binds strictly to `127.0.0.1`,
  sets `Content-Security-Policy: default-src 'self'`, `X-Frame-Options: DENY`,
  `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and
  `Cache-Control: no-store`, validates same-`Origin` on `POST`/`DELETE`, and
  suppresses request-path logging so private search terms never print to stderr.
- **Aggregate-safe CLI output**: Every `studio-*` command prints aggregate
  counts, ratios, and hashes only—never raw message text, sender IDs, or
  per-row labels.
- **Zero external CDNs**: All HTML, CSS, SVG charts, and JavaScript are served
  locally from `src/stillcent_sms/studio/assets/`.

## 2. Ingesting real, gold, and synthetic alerts

### Import local SMS archive and/or `global-alerts-v1.json`

```bash
# Ingest a local private SMS export plus the versioned global-alerts-v1.json gold set
python scripts/run_sms_processing.py studio-ingest \
  --sms-json all_sms.json \
  --include-global-alerts \
  --primary-currency INR
```

Ingestion computes deterministic template normalization (`normalized_template`),
sender families (`sender_family`), `alert-prefilter/2` decisions, and 27-category
semantic classifications, marks outgoing messages (`is_from_me`) as
`split="excluded_outgoing"`, and selects one representative row per unique
`template_id` (`is_template_representative=1`). Re-ingesting is idempotent on
`source_id` and never overwrites existing human labels.

### Generate multi-channel synthetic training data

```bash
# Generate 600 synthetic alerts across 6 real-world families and ingest into Studio
python scripts/run_sms_processing.py studio-generate-synthetic \
  --count 600 \
  --seed 42 \
  --ingest \
  --output PRIVATE_DATA/sms_processing/studio/synthetic-600.jsonl
```

The deterministic Span-Tracking Template Builder (`src/stillcent_sms/studio/synthetic.py`)
generates 100% invented alerts with exact 0-based half-open Unicode-scalar
spans by construction across 6 families:

1. **Indian UPI & Wallet Push (`app_notification`)**: Google Pay, PhonePe,
   Paytm, BHIM, Amazon Pay, CRED, Jupiter, Fi Money, slice—covering debits,
   credits, refunds, digit-less `account: null` alerts, and masked/VPA alerts.
2. **Global Bank & Neobank Push (`app_notification`)**: US, UK, EU, APAC, and
   MENA apps covering `$`, `£`, European comma-decimals (`12,50 €`,
   `1.250,50 €`), space-grouped numbers, dual-currency FX, regional dollar
   prefixes (`A$`, `S$`, `C$`, `HK$`, `NZ$`, `R$`, `Fr.`), and 0-decimal
   currencies (`JPY`, `KRW`, `VND`).
3. **Verb-Free Tap-to-Pay Wallets & P2P (`app_notification`)**: `[Google Wallet]`
   and `[Samsung Wallet]` verb-free tap banners (`direction.evidence` grounded
   on `[Google Wallet]`), plus Venmo, Cash App, Zelle, and PayPal.
4. **Banking Email Alerts (`email_notification`)**: `[Gmail]` and `[Outlook]`
   notifications for card purchases, transfers, refunds, and credit card bill
   payments received.
5. **Global SMS (`sms`)**: Multi-region bank SMS templates (card spend, debit,
   credit, ATM cash, refund, UPI).
6. **Hard Negatives (`none`) & Deliberate `abstain` Cases**: Payment/collect
   requests, declined wallet taps, pre-auth/holds, bill-due & statement emails,
   OTPs with amounts, cashback promos, OS-redacted notices, notification group
   summaries, and ambiguous truncated alerts.

Every generated record is programmatically validated against
`configs/sms_processing/schemas/sms-extractor.schema.json`,
`parse_and_normalize_extraction(..., strict_span_coordinates=True)`, and
`alert-prefilter/2` (asserting 100% prefilter pass-through on `posted` rows).

## 3. 27-category semantic collapse & visualization dashboard

`src/stillcent_sms/studio/categorizer.py` classifies templates into 27 semantic
categories rolled up into 3 macro groups:

- **`posted_candidate` (8)**: `card_spend`, `upi_debit`, `upi_credit`,
  `bank_account_debit`, `bank_account_credit`, `refund_reversal`,
  `cc_bill_payment`, `atm_cash`
- **`hard_negative` (11)**: `otp_with_amount`, `otp_plain`,
  `autopay_mandate_upcoming`, `bill_due_reminder`, `failed_or_declined`,
  `collect_or_payment_request`, `brokerage_demat_investment`,
  `loan_emi_insurance_offer`, `cashback_reward_promo`, `balance_or_summary`,
  `bank_service_security_notice`
- **`noise` (8)**: `telecom_recharge_data`, `delivery_ecommerce_order`,
  `travel_booking_ticket`, `govt_utility_service`, `general_promo_link`,
  `office_commute_cab`, `missed_call_voicemail`, `uncategorized_or_personal`

Start the local web UI to explore the dataset:

```bash
python scripts/run_sms_processing.py studio-serve --port 8765
```

- **Tab 1 — Dataset Explorer**: Interactive KPI strip, Macro vs. 27-category
  composition donut, Prefilter & Labeling funnel, Template Long-Tail Pareto
  coverage chart, and Channel / Top Senders / Monthly Timeline charts. Clicking
  any chart slice filters the Message Explorer table; clicking **Label this
  slice** jumps directly into Tab 2 with that filtered queue (with optional
  **Representatives only (1 per template)** deduplication). Includes the
  contextual **Level 2 — Slice Runner** bar to run the loaded local SLM across
  the active filtered slice.
- **Tab 2 — Tap-the-Word Grounded Labeling**: Mirroring `stillcent-android`'s
  4-field grounded editor, tap word tokens to assign exact 0-based
  Unicode-scalar spans to **Amount**, **Direction**, **Account** (nullable for
  digit-less app notifications), and **Counterparty** (nullable).
  - Keyboard shortcuts: `[1]` Posted, `[2]` None, `[3]` Abstain, `[Enter]` Save
    & Next, `[S]` Skip, `[Q/W/E/R]` active field, `[D/C]` Debit/Credit, `[X]`
    Clear active field, `←`/`→` navigate queue.
  - **Template Leverage Badge** shows how many raw rows and SLM-eligible rows
    share the current template.
  - **Blinded Test Split guard**: Analyzer pre-highlights default OFF when
    opening any `test`-split row and show a warning if manually enabled.
  - **Level 1 — Single-Sample X-Ray & Draft Label**: Run the loaded local SLM
    directly on the active sample, inspect its raw output and validation trace,
    and optionally populate the labeling form from a valid prediction on
    unlabeled rows.
  - Every saved label is validated live against `sms-extractor.schema.json` and
    `parse_and_normalize_extraction(..., strict_span_coordinates=True)`.
- **Tab 3 — Benchmark Comparison**: Compare local GGUF benchmark runs across
  Format A and Format B, launch **Level 3 — Official `studio-test` Benchmark**
  runs directly from the UI, inspect confusion matrices and per-field bars, and
  drill into side-by-side Gold vs. Predicted error rows.

## 4. Interactive Local SLM Playground & X-Ray

Dataset Studio integrates a local, loopback-only GGUF runtime
(`src/stillcent_sms/studio/slm_runtime.py`) so you can inspect model behavior
live across all three tabs without leaving the browser. All inference runs
locally via `llama-cpp-python` against `MODELS/*.gguf`; no prompts, messages,
or outputs ever leave `127.0.0.1`.

### Persistent Model Bar & Live System Prompt Editor

A persistent **Model Bar** sits below the top navigation bar across all three
tabs:

- **Model selector**: Discovers local `.gguf` files under `MODELS/` (showing
  file size in MB) and displays a helpful empty state if no GGUFs are present.
- **Wire format**: Switch between `Format A (Offsets)`,
  `Format B (Text-Only)`, and `Both (A vs B)`.
- **GBNF Grammar toggle**: Enable (`ON`, default) or disable (`OFF`) constrained
  GBNF decoding (`sms-extractor.gbnf` / `sms-extractor-text-only.gbnf`).
- **Load / Unload & status pill**: Load a model into memory once and reuse it
  across Level 1, Level 2, and Level 3 runs (`Idle` / `Loading…` /
  `Loaded: <model>` / `Running…` / `Error`). Switching models cleanly unloads
  the previous model first.
- **Live System Prompt Editor**: Click **Prompt** in the Model Bar to open the
  collapsible prompt editor pre-filled with the active format's default system
  prompt. Editing the prompt marks the button with a customized indicator and
  sends your override on Level 1, Level 2, and Level 3 runs without mutating
  the files under `configs/sms_processing/prompts/`. Click **Reset to Default**
  to restore the canonical prompt.

### Level 1 — Single-Sample X-Ray & Draft Label (Tab 2)

On any sample card in **Tab 2 — Grounded Labeling**, click **Run SLM**
(`POST /api/slm/run-sample`) to inspect the loaded model's prediction in a
4-part X-Ray panel (supporting single-format or side-by-side/stacked A vs. B
views when `Both` is selected):

1. **Parsed Fields vs. Gold**: Field badges (`decision`, `amount/currency`,
   `direction`, `account`, `counterparty`) with match/mismatch indicators on
   labeled rows (or neutral inspection badges on unlabeled rows) and highlighted
   predicted spans on the message text.
2. **Raw Model Output**: Collapsible monospace block showing the exact raw
   string emitted by the model.
3. **Pipeline Trace**: Advisory analyzer summary (`alert-analysis/3`), host
   span resolver / strict validator verdict, and `reason_code` whenever output
   is malformed or fails grounding validation.
4. **Speed Pill**: `latency_ms · completion_tokens tok · tokens_per_sec tok/s · finish_reason`.

Prefilter-excluded rows are clearly badged (`Filtered before SLM — prefilter
excluded`) while still allowing explicit single-sample inspection. On unlabeled
rows where the SLM produces a valid `stillcent.alert-extractor/2` prediction,
click **Use as Draft Label** to populate the Tap-the-Word labeling form so you
can review, adjust, and save.

### Level 2 — Filtered Slice Runner & Save to Benchmarks (Tab 1)

Inside **Tab 1 — Dataset Explorer**, a contextual action bar tracks the active
Explorer filters (category, macro group, channel, origin, split, search,
representatives-only):

- Shows the count of SLM-eligible rows (`reaches_slm = true`) alongside the
  number of skipped prefilter-excluded rows.
- Lets you choose a sample limit (`20`, `50`, or `All`) and click **Run SLM on
  Slice** (`POST /api/slm/run-slice`). Prefilter-excluded rows are always
  skipped during slice runs, while both labeled and unlabeled eligible rows are
  evaluated.
- Opens a live **Progress Drawer** polling `GET /api/slm/job` with a progress
  bar, live counters (`completed / total`, `avg_ms`, `tok/s`, `exact`,
  `mismatch`, `malformed`, `unlabeled`), a **Stop** button
  (`POST /api/slm/job/stop`), and a clickable feed of completed rows that opens
  each row's full X-Ray details.
- Once finished (and when at least one labeled row was evaluated), click **Save
  to Benchmarks** (`POST /api/slm/job/save`) to persist the labeled results to
  SQLite (`benchmark_runs` + `benchmark_predictions`) and write an
  aggregate-safe `report.json` under `PRIVATE_DATA/sms_processing/benchmarks/`
  (zero raw message text). Only one background GPU job can run at a time
  (concurrent starts return `409 Conflict`).

### Level 3 — Official `studio-test` Benchmark Trigger (Tab 3)

Inside **Tab 3 — Benchmark Comparison**, click **Run Official studio-test
Benchmark** (`POST /api/slm/run-benchmark`) to evaluate the loaded model with
the currently selected format(s), GBNF toggle, and optional system prompt
override against the full labeled `studio-test` split:

- Enforces `verify_split_isolation(store)["ok"]` fail-closed before starting so
  leaked splits cannot produce official benchmark runs.
- Streams live progress in the Job Drawer and automatically persists completed
  runs to SQLite and aggregate-safe `report.json` before refreshing the
  Benchmark Comparison leaderboard and charts.

## 5. Template-disjoint stratified splits (`studio-split`)

```bash
python scripts/run_sms_processing.py studio-split \
  --train 0.75 \
  --val 0.10 \
  --test 0.15 \
  --seed 42
```

`assign_stratified_splits` runs Union-Find over both `template_id` and
`canonical_exact_body` so every connected component lands atomically in a
single split (`train`, `val`, or `test`), stratified by
`(dataset_origin, category)`. `verify_split_isolation` confirms zero template
or exact-body overlap across splits before any export or benchmark run. Pass
`--reset` to reassign existing splits from scratch.

Inspect aggregate counts and split isolation at any time:

```bash
python scripts/run_sms_processing.py studio-stats
```

## 6. Exporting Google Colab JSONL bundles (`studio-export`)

```bash
python scripts/run_sms_processing.py studio-export \
  --output-dir PRIVATE_DATA/sms_processing/exports/colab-v1 \
  --format both
```

`studio-export` verifies split isolation, attaches real
`DeterministicSmsAnalyzer(ANALYSIS_CONTRACT_V3)` `advisory_evidence` via
`build_extractor_input(...)`, and writes `train.jsonl`, `val.jsonl`,
`test.jsonl`, and an aggregate-safe `export_manifest.json` inside the specified
private directory:

- `--format a`: Format A (`target_format_a` & `messages_format_a`, with
  `start_scalar`/`end_scalar`/`text` spans)
- `--format b`: Format B (`target_format_b` & `messages_format_b`, verbatim
  text-only evidence strings)
- `--format both` (default): Includes both formats in every exported row so one
  export powers side-by-side Format A vs. Format B QLoRA fine-tuning experiments
  in Google Colab.

Never commit, share, or upload private exports outside your own secure local
workflow.
