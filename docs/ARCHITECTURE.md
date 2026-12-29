# Unified Alert Processing Architecture

StillCent processes financial alerts (`sms`, `app_notification`, and
`email_notification`) on-device using a single unified contract release
(`stillcent.alert-pipeline/2`) shared across Python, Android
([stillcent-android](https://github.com/stillcent/stillcent-android),
`llama.cpp` + GGUF), and iOS
([stillcent-ios](https://github.com/stillcent/stillcent-ios),
Apple `FoundationModels` guided generation).

The local small language model (SLM) performs semantic classification and
source-grounded extraction. Deterministic host code enforces admission,
prefiltering, strict JSON/Unicode-scalar validation, exact 64-bit integer money
handling across 33 currencies, account resolution against the caller-supplied
owned account catalog, duplicate detection, persistence gating, and body-free
tombstones. The synchronized 69-entry `app-catalog.json` asset and the
standalone `CrossSourceMerger` 4-signal reconciliation module
(`reconciliation.py`) are distributed alongside the pipeline.

## End-to-end pipeline stages

```mermaid
flowchart TD
    A["1. Same-source admission (same-source-admission/1)"] --> B["2. Fail-open prefilter (alert-prefilter/2)"]
    B -->|"exclude"| E1["tombstoned_excluded (body cleared)"]
    B -->|"pass"| C["3. Advisory analyzer (alert-analysis/3)"]
    C --> D["4. SLM extraction (alert-extractor/2 or apple-fm-flat/2)"]
    D --> F["5. Strict parse + Unicode-scalar grounding"]
    F -->|"valid none"| E2["tombstoned_none (body cleared)"]
    F -->|"abstain / invalid / error / cancelled"| R["Review (stillcent.review-case/2)"]
    F -->|"valid posted"| G["6. Account resolution + duplicate check"]
    G -->|"resolved & clear"| T["Transactions (atomic persistence + settlement)"]
    G -->|"unresolved / ambiguous / duplicate"| R
```

### 1. Same-source admission (`src/stillcent_sms/admission.py`)

Connector-scoped reliable source identity (`admission_action`) decides before
inference whether an incoming message is `new`, `resume` (ready work resumes its
stored frozen configuration), `in_flight` (busy work never opens duplicate
Review or spawns a parallel model call), `reuse` (settled or interrupted work),
`conflict` (reliable identity changed evidence digest), or explicit `retry`
(creates a new child operation linked via `parent_operation_id`). Body hashes
are integrity checks only, never source identities. Conformance vectors live in
[tests/sms_processing/golden/admission-v1.json](../tests/sms_processing/golden/admission-v1.json).

### 2. Deterministic fail-open prefilter (`src/stillcent_sms/prefilter.py`)

`alert-prefilter/2` inspects only the immutable alert body (never sender, metadata,
or model state) and excludes unambiguously non-transactional messages before
model invocation:

- `empty` — blank or whitespace-only text
- `no_digits` — no ASCII or Unicode decimal digit
- `gaming_promo` — fantasy/gaming promotional keywords
- `collect_or_mandate_request`, `otp_verification`, `telecom_notice` — gated
  against `_COMPLETED_GUARD` after stripping `_FUTURE_OR_CONDITIONAL` phrases
  (`once approved ...`, `will be debited`, etc.) so completed transactions
  mentioning OTP or collect phrases still pass to the SLM
- `brokerage_eod_report` — end-of-day brokerage balance/turnover statements
- `no_financial_cue` — no currency marker or financial keyword

Exclusions settle immediately as `tombstoned_excluded` with the raw SMS body
purged (`body_retained=False`). Any uncertainty passes (`pass`, `eligible`).
All 75 cross-platform conformance vectors live in
[tests/sms_processing/golden/prefilter-vectors.json](../tests/sms_processing/golden/prefilter-vectors.json).

### 3. Advisory structural analyzer (`src/stillcent_sms/analyzer.py`)

`DeterministicSmsAnalyzer` (`stillcent.alert-analysis/3`, behavior
`stillcent.structural-sms-analyzer/2`) uses configured profiles
(`core-en`, `india`, `currency`) to detect
candidate amounts, directions, accounts, counterparties, payment rails, and
risk cues (`failure`, `negation`, `pending`, `due`, `request`, `expectation`,
`authorization_hold`, etc.). Output is strictly advisory (`advisory_evidence`
in `stillcent.alert-extractor-input/2`)—never an allowlist or validity gate.
Separately, `configs/sms_processing/profiles/app-catalog.json`
(`stillcent.app-catalog/1`, 69 built-in financial app profiles) is synchronized
for native apps and validated by contract tests, though not currently loaded by
the Python analyzer.

### 4. Local SLM extraction (`configs/sms_processing/`)

Runtime policy (`release-manifest.json` & `profiles/extractor-validation.json`):

- Generation mode: `DIRECT_NON_THINKING`
- Decoding: `greedy` (temperature `0.0`)
- Answer token limit: `512`
- Raw output UTF-8 byte limit: `16,384`
- Parser deadline: `0` (no arbitrary wall-clock cutoff; cooperative cancellation
  fences late output)

Two wire transports share the exact same host semantic contract
`stillcent.alert-extractor/2`:

- **GGUF / Android (`direct_json`)**: Uses embedded GGUF chat template,
  [prompts/sms-extractor.txt](../configs/sms_processing/prompts/sms-extractor.txt)
  (`stillcent.extractor-prompt/2`), optional
  [grammars/sms-extractor.gbnf](../configs/sms_processing/grammars/sms-extractor.gbnf)
  (`stillcent.extractor-grammar/2`), and strict JSON matching
  [schemas/sms-extractor.schema.json](../configs/sms_processing/schemas/sms-extractor.schema.json).
- **Apple Foundation Models / iOS (`apple_fm_guided_flat`)**: Uses
  [prompts/apple-fm-sms-extractor.txt](../configs/sms_processing/prompts/apple-fm-sms-extractor.txt)
  (`stillcent.apple-fm-extractor-prompt/2`) and the 18-field guided schema
  [schemas/apple-fm-flat.schema.json](../configs/sms_processing/schemas/apple-fm-flat.schema.json)
  (`stillcent.apple-fm-flat/2`), projected without repair to
  `stillcent.alert-extractor/2` via `project_apple_fm_flat_output(...)`.

### 5. Strict host parsing, grounding & exact money (`extractor.py`, `currency.py`)

`parse_and_normalize_extraction` rejects malformed JSON, duplicate keys at any
nesting depth, trailing content, markdown fences, `NaN`/`Infinity` constants,
and any unlisted fields (including model-invented `transaction_time`—host
receipt timestamp provenance must be `platform_received` or
`acquisition_supplied_message_time`).

For `decision == "posted"`, mandatory fields (`amount`, `direction`, `account`)
and optional `counterparty` must provide zero-based half-open **Unicode scalar**
`SourceSpan` evidence (`start_scalar`, `end_scalar`, `text`) matching the exact
immutable SMS substring. By default (`strict_span_coordinates: false`, matching
`profiles/extractor-validation.json`), runtime extraction uses relaxed verbatim
matching—accepting exact coordinate matches on the fast path or resolving the
nearest verbatim substring occurrence in the source when model-reported offsets
are shifted, negative, or out of bounds—while enabling
`strict_span_coordinates: true` (as well as ground-truth Dataset Studio
labeling and `CanonicalLabelV2` validation) enforces exact scalar coordinates:

- **Money**: `parse_money` uses isolated 64-digit `Decimal` precision to
  validate against `ISO_MINOR_UNITS` (`currency.json`) and signed 64-bit integer
  minor units (`MAX_SIGNED_64`), verifying exact agreement between `amount.value`
  and `amount.evidence.text`, plus currency grounding (`ISO_4217_CURRENT_CODES`
  and profile markers).
- **Direction**: `_direction_is_grounded` checks the normalized evidence span
  against explicit debit/credit lexical cues.
- **Account & counterparty**: `normalize_account_reference` extracts normalized
  VPA (`user@bank`) or a single 3–8 digit account/card suffix;
  `normalize_counterparty` applies NFKC + whitespace collapse + casefolding
  (<= 256 chars).

Failed validations salvage independently grounded fields into `ReviewCase` via
`collect_grounded_extractor_fields` without ever promoting invalid output.

### 6. Account resolution, duplicate window & routing (`account_resolution.py`, `processing.py`)

- **Account resolution** (`stillcent.account-resolution-profile/2`):
  `resolve_account` checks the caller-supplied local owned account catalog
  (`bank_account`, `card`, `vpa`). Under `stillcent.persistence-policy/2`,
  `requires_unique_existing_account` is `false`, `allows_automatic_account_creation`
  is `true`, and `allows_source_app_account_fallback` is `true` (while
  `allows_default_account_fallback` remains `false`). `resolve_or_create_catalog_account`
  can still return unresolved/missing when no account reference or source-app
  fallback is available, and `evaluate_persistence` requires `UNIQUELY_RESOLVED`.
- **Duplicate detection** (`DUPLICATE_WINDOW_MS = 300_000`):
  `ExtractionCoordinator` invokes `assess_duplicate`, checking persisted
  `idempotency_key` / `source_event_key` (`already_persisted`), known
  transaction fingerprints, and `is_within_duplicate_window` matching
  `(account_id, direction, minor_units, currency)` within `+/-300,000 ms`
  (5 min), excluding the current `source_id` and `operation_id`.
  Opposite-direction reversals and different-account transfers do not collide.
- **Standalone 4-signal reconciliation (`reconciliation.py`)**:
  `CrossSourceMerger` is implemented as a separate reconciliation component (not
  currently wired into `ExtractionCoordinator`) and defines cross-source
  windows from `profiles/persistence-policy.json`: tight `300,000 ms` (5 min),
  ambiguous review `21,600,000 ms` (6 h), extended `86,400,000 ms` (24 h),
  embedded-time tolerance `300,000 ms` (5 min) / max lag `172,800,000 ms`
  (48 h), and UTR `604,800,000 ms` (7 d).
- **Persistence routing** (`profiles/persistence-policy.json`, `stillcent.persistence-policy/2`):
  - Complete, valid, uniquely resolved, clear `posted` -> `transactions`
    (atomic with operation settlement; result contract `stillcent.processing-result/3`)
  - Valid `none` -> `tombstoned_none` (raw alert body purged, no review case)
  - Prefilter / invalid / outgoing exclusion -> `tombstoned_excluded` (raw alert
    body purged)
  - `abstain`, validation failure, runtime error/truncation, interruption,
    unresolved/ambiguous account, or duplicate match -> `review`
    (`stillcent.review-case/2`, append-only
    `stillcent.user-feedback/3`, and hash-chained
    `stillcent.processing-trace/3`).

## Cross-platform contract distribution

[scripts/sync_native_assets.py](../scripts/sync_native_assets.py) builds
[configs/sms_processing/release-manifest.json](../configs/sms_processing/release-manifest.json)
(binding `release_id`, `duplicate_window_ms`, `routing_policy`,
`runtime_policy`, and per-artifact SHA-256 hashes over LF-normalized bytes) and
copies or verifies Android assets, iOS assets, and `prefilter-vectors.json`.

## Status vocabulary

- **Implemented**: Code, schemas, and automated tests exist in this repository
  and pass in the stated verification lane.
- **Planned**: Designed contract or downstream capability not yet implemented or
  trained (such as future model-agnostic fine-tuning on `CanonicalLabelV2`).
- **Grandfathered**: Preserved regression fixture (`DATA/extraction_ds.jsonl`,
  203 rows) retained solely for non-production regression checks.
- **Unverified**: A runtime lane (for example physical Android/iOS device or
  live macOS Apple Silicon `apple-fm-sdk`) was not executed in the current run.

## Model-agnostic fine-tuning & benchmarking architecture

Fine-tuning datasets are curated and exported cleanly from the local plain
SQLite Dataset Studio (`src/stillcent_sms/studio/`):

1. **Source truth**: Human Tap-the-Word labels, imported `global-alerts-v1.json`
   gold vectors, and programmatically grounded multi-channel synthetic alerts
   are stored in `PRIVATE_DATA/sms_processing/studio/dataset_studio.sqlite3`
   and validated strictly against `stillcent.alert-extractor/2`
   (`parse_and_normalize_extraction(..., strict_span_coordinates=True)`).
2. **Dual-format Colab export**: `studio-export` attaches real
   `DeterministicSmsAnalyzer(ANALYSIS_CONTRACT_V3)` `advisory_evidence` via
   `build_extractor_input(...)` and exports both Format A (Unicode-scalar
   offsets) and Format B (verbatim text-only evidence) targets in
   `train.jsonl`, `val.jsonl`, and `test.jsonl`.
3. **Strict split isolation**: `assign_stratified_splits` runs Union-Find over
   both `template_id` and `canonical_exact_body` so zero templates or exact
   message bodies leak across `train`, `val`, and `test` (verified by
   `verify_split_isolation(...)`).
4. **Model-agnostic training & benchmarking**: Chat templates, tokenizers,
   LoRA/QLoRA hyperparameters, and GGUF quantization targets live in
   configuration and are benchmarked head-to-head on Format A vs. Format B
   through `benchmark-run` and `benchmark-compare` (see
   [docs/BENCHMARK.md](BENCHMARK.md)).
