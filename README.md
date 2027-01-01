# StillCent Intelligence

> **StillCent — On-device money tracking. No logging. No cloud. Every cent.**

[![CI](https://github.com/stillcent/stillcent-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/stillcent/stillcent-intelligence/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Pipeline Contract](https://img.shields.io/badge/contract-alert--pipeline%2F2-2E7D32)](configs/sms_processing/release-manifest.json)

`stillcent-intelligence` is the canonical owner of StillCent's
platform-neutral financial alert processing contracts (`stillcent.alert-pipeline/2`),
deterministic Python reference pipeline, native asset synchronization,
local SQLite Dataset Studio, and dual-format SLM benchmark harness. Native
mobile implementations live in
[stillcent-android](https://github.com/stillcent/stillcent-android)
and [stillcent-ios](https://github.com/stillcent/stillcent-ios).

On-device small language models (GGUF via `llama.cpp` on Android and Apple
Foundation Models on iOS) perform classification and direct grounded field
extraction. Deterministic host code owns same-source admission, fail-open
prefiltering, advisory structural analysis, strict JSON and Unicode-scalar span
validation, exact 64-bit integer money normalization across 33 currencies,
account resolution against the local owned account catalog (with automatic
account creation enabled under `persistence-policy/2`), duplicate detection,
persistence gating, and body-free tombstones. The repo also ships the
synchronized 69-entry `app-catalog.json` asset and the standalone
`CrossSourceMerger` 4-signal reconciliation component (`reconciliation.py`).

## System overview

```mermaid
flowchart LR
    A["Immutable alert + config"] --> B["Same-source admission"]
    B --> C["alert-prefilter/2"]
    C -->|"exclude"| T1["tombstoned_excluded (body purged)"]
    C -->|"pass"| D["Advisory analyzer (alert-analysis/3)"]
    D --> E["Local SLM extractor (alert-extractor/2)"]
    E --> F["Strict JSON + Unicode-scalar grounding"]
    F -->|"valid none"| T2["tombstoned_none (body purged)"]
    F -->|"abstain / invalid / runtime error"| R["Review (review-case/2)"]
    F -->|"valid posted"| G["Account resolution + duplicate assessment"]
    G -->|"resolved & clear"| P["Transactions (atomic settlement)"]
    G -->|"unresolved / ambiguous / duplicate"| R
```

All active contracts, JSON schemas, prompts, GBNF grammar, runtime policy, and
SHA-256 bindings are published through
[configs/sms_processing/release-manifest.json](configs/sms_processing/release-manifest.json)
and synchronized into Android and iOS by
[scripts/sync_native_assets.py](scripts/sync_native_assets.py).

## Repository layout

```text
configs/sms_processing/
  release-manifest.json   SHA-256-bound release manifest for native apps
  prompts/                SLM extractor prompts (GGUF & Apple FM guided flat)
  grammars/               GBNF grammar for direct JSON decoding
  profiles/               App catalog (69 apps), 33 currencies, analyzer, validation, account, persistence & reason profiles
  schemas/                JSON Schemas for pipeline, extractor, trace, feedback, label, review
  evaluations/            Versioned synthetic global-alerts-v1.json evaluation corpus
src/stillcent_sms/        Python reference pipeline, corpus builder, Dataset Studio & dual-format benchmark
scripts/                  CLI entry points, native asset sync, repo safety & WSL setup
tests/                    Contract, prefilter, analyzer, pipeline mechanics, studio, benchmark & guard suites
DATA/                     Grandfathered 203-row regression fixture
docs/                     Architecture, Dataset Studio, benchmark & WSL setup guides
```

Local and generated paths are ignored by Git and enforced by
[scripts/check_repo_safety.py](scripts/check_repo_safety.py):

| Ignored path | Contents |
|---|---|
| `PRIVATE_DATA/` | Raw-derived corpus runs, Dataset Studio SQLite DB, Colab exports, local benchmark reports |
| `MODELS/` | Local `.gguf` and Hugging Face model assets |
| `RESULTS/` | Local benchmark and evaluation outputs |
| `TRAINING_ARTIFACTS/` | Future model-agnostic fine-tuning checkpoints and exports |
| `PUBLIC_CANDIDATE/` | Unreleased synthetic candidate artifacts |
| `UPSTREAM/` | Local external tool checkouts |
| `all_sms.json`, `*.db`, `*.csv` | Private local message exports and SQLite databases |

## Quickstart

### 1. Lightweight verification (CI parity)

From a Python 3.11 environment with `requirements-ci.txt` (or the prepared WSL
environment described in [docs/WSL_AND_LOCAL_SETUP.md](docs/WSL_AND_LOCAL_SETUP.md)):

```bash
python scripts/check_repo_safety.py
python scripts/sync_native_assets.py --check --manifest-only
python -m ruff check .
python -m ruff check --select E4,E7,E9,F src scripts tests
shellcheck --external-sources --exclude=SC1090,SC1091,SC2086,SC2162,SC2317 -- $(git ls-files '*.sh')
python -m pytest -v
```

### 2. Synchronize native contract assets

```bash
# Regenerate release-manifest.json hashes after editing configs/sms_processing/
python scripts/sync_native_assets.py --manifest-only

# Sync contracts, prompts, grammar, profiles, and prefilter vectors to sibling repos
python scripts/sync_native_assets.py --target android
python scripts/sync_native_assets.py --target ios
python scripts/sync_native_assets.py --check
```

### 3. CLI command summary (`scripts/run_sms_processing.py`)

Every subcommand prints aggregate-safe JSON only and keeps private state under
ignored `PRIVATE_DATA/sms_processing/`.

| Subcommand | Purpose | Guide |
|---|---|---|
| `prefilter [--text "<sms>"]` | Run `alert-prefilter/2` on a string or stdin | [Architecture](docs/ARCHITECTURE.md) |
| `sync-native-assets [--manifest-only] [--check]` | Manifest build/verify wrapper | [Architecture](docs/ARCHITECTURE.md) |
| `build-corpus [--config <path>]` | Build or reuse the canonical corpus run | [Architecture](docs/ARCHITECTURE.md) |
| `studio-ingest [--sms-json <path>] [--include-global-alerts]` | Ingest local SMS archive and/or `global-alerts-v1.json` into Dataset Studio SQLite | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `studio-generate-synthetic [--count 600] [--seed 42] [--ingest]` | Generate multi-channel synthetic alerts with exact spans | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `studio-split [--train 0.75 --val 0.10 --test 0.15] [--reset]` | Assign template-disjoint stratified `train`/`val`/`test` splits | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `studio-serve [--port 8765]` | Serve the local loopback Dataset Studio UI (`127.0.0.1` only) with interactive local SLM playground, X-Ray, slice runs, and official benchmarks | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `studio-export --output-dir <dir> [--format a\|b\|both]` | Export leakage-verified Google Colab JSONL (`train`/`val`/`test`) | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `studio-stats` | Print aggregate Dataset Studio counts and split isolation status | [Dataset Studio](docs/DATASET_STUDIO.md) |
| `benchmark-run --gguf <path> [--source studio-test\|global-alerts\|jsonl] [--format format_a\|format_b\|both]` | Run dual-format (Format A vs. Format B) local GGUF benchmark | [Benchmark](docs/BENCHMARK.md) |
| `benchmark-compare` | Print aggregate comparison table across saved benchmark runs | [Benchmark](docs/BENCHMARK.md) |

## Fine-tuning and benchmarking direction

Dataset Studio exports leakage-verified, template-disjoint `train.jsonl`,
`val.jsonl`, and `test.jsonl` bundles containing both Format A (offsets) and
Format B (verbatim text-only) targets for model-agnostic SFT (BF16 LoRA, BF16
Full FT, and QLoRA) driven by `configs/training/` YAML configs, tracked with
aggregate-only metrics, and evaluated head-to-head via `benchmark-run`. See
[Training guide](docs/TRAINING.md) for the full Phase 0–1 workflow.

## Privacy and benchmark rules

- Real personal SMS, senders, account identifiers, private per-row outputs, and
  model weights must stay local and ignored—never commit, print, log, or upload
  them to external services or APIs.
- All unit tests, golden vectors, docs, PR descriptions, and UI screenshots must
  use 100% invented synthetic data.
- `DATA/extraction_ds.jsonl` is a grandfathered 203-row regression fixture only;
  never train on it or cite it as a fresh test or production evidence.

## Documentation

- [Architecture](docs/ARCHITECTURE.md) — unified `alert-pipeline/2` stages, contracts, reconciliation, asset sync, status vocabulary, and fine-tuning architecture
- [Dataset Studio guide](docs/DATASET_STUDIO.md) — plain SQLite Dataset Studio, 27-category collapse, visualization dashboard, Tap-the-Word labeling, interactive local SLM playground/X-Ray & slice runs, synthetic generator, splits, and Colab export
- [Benchmark guide](docs/BENCHMARK.md) — dual-format Format A vs. Format B GGUF harness, 4 metric groups, and candidate SLM slate
- [Training guide](docs/TRAINING.md) — Phase 0–1 model-agnostic SFT architecture, YAML config hierarchy, aggregate-only W&B privacy contract, and WSL2 RTX 4070 workflow
- [WSL and local setup](docs/WSL_AND_LOCAL_SETUP.md) — WSL Ubuntu `.venv`, native WSL2 `ext4` CUDA setup, CI parity, macOS Apple FM, and local archive utilities
- [Repository & agent instructions](AGENTS.md) — canonical rules for humans and coding agents
- [Contributing guide](CONTRIBUTING.md) — branch, testing, contract-sync, and PR workflow
