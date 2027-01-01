# Model-Agnostic SFT Training Guide (Phase 0–1)

This guide documents the Phase 0–1 supervised fine-tuning (SFT) architecture,
reconciled candidate model slate, YAML configuration hierarchy, aggregate-only
Weights & Biases (W&B) privacy contract, and local WSL2 RTX 4070 workflow for
`stillcent-intelligence`.

## 1. Phase 0–1 architecture

The training subsystem (`src/stillcent_sms/training/`) is **strictly
model-agnostic** and **pure-Python CI-safe**:

- **Zero model-name branches in Python**: Hugging Face repo IDs, chat-template
  and non-thinking flags (e.g., `enable_thinking: false` for Qwen3/Qwen3.5),
  LoRA target modules, GGUF metadata, and training hyperparameters live solely
  in `configs/training/` YAML files.
- **CI-safe lazy imports**: `src/stillcent_sms/training/` modules load, merge,
  and validate configs, verify dataset manifests and split isolation, apply
  completion-only loss masking, run deterministic advisory-evidence dropout,
  enforce the W&B privacy allowlist, and run greedy validation with fake models
  without requiring `torch`, `transformers`, `peft`, `trl`, `wandb`, or CUDA in
  `requirements-ci.txt`.
- **Fail-closed dataset provenance**: Training consumes `studio-export` bundles
  (`train.jsonl`, `val.jsonl`, `test.jsonl`, `export_manifest.json`) and
  verifies both manifest SHA-256 checksums and `verify_split_isolation`
  (template-disjoint and exact-body-disjoint splits) before a single batch is
  loaded.
- **Completion-only loss masking**: Prompt tokens (system prompt + serialized
  `extractor_input` JSON + chat template headers) are masked with `-100` so
  loss is computed strictly over the assistant's target JSON completion plus
  its exact EOS token.
- **Deterministic advisory-evidence dropout**: A configurable fraction of
  training rows drops or empties `advisory_evidence` deterministically using
  the configured seed while keeping `extractor_input` valid JSON, preventing
  the model from over-relying on heuristic hints.

```mermaid
flowchart LR
    C1["configs/training/base_sft.yaml"] --> M["Deep merge + schema & privacy validation"]
    C2["configs/training/models/<model>.yaml"] --> M
    C3["configs/training/experiments/<exp>.yaml"] --> M
    M -->|"config_sha256"| D["studio-export JSONL + export_manifest.json"]
    D -->|"SHA-256 + split isolation"| T["SFT Trainer (BF16 LoRA / Full FT / QLoRA)"]
    T --> E["Greedy val eval (extractor.py + benchmark/metrics.py)"]
    E -->|"Aggregate scalars only"| W["W&B (allowlist-guarded) / local summary"]
    T -->|"Ignored local checkpoints"| A["TRAINING_ARTIFACTS/<exp>/"]
```

## 2. YAML configuration hierarchy

Configurations under `configs/training/` are composed in deterministic
deep-merge order:

1. **`configs/training/base_sft.yaml`** — Shared defaults: `schema_version`
   (`stillcent.training-sft-config/1`), deterministic seeds, BF16 precision,
   completion-only loss masking, early stopping, manifest/split verification,
   and strict privacy defaults (`log_model: false`, `log_tables: false`,
   `log_predictions: false`, `log_dataset_artifacts: false`).
2. **`configs/training/models/<model>.yaml`** — Per-model metadata for the
   canonical 7-model slate (synchronized 1:1 with `scripts/fetch_models.sh` and
   [docs/BENCHMARK.md](BENCHMARK.md)):
   - `gemma-3-270m-it.yaml` (`sub_500m`, 270M, gated)
   - `qwen3-0.6b.yaml` (`sub_1b`, 0.6B, `enable_thinking: false`)
   - `qwen3.5-0.8b.yaml` (`sub_1b`, 0.8B, `enable_thinking: false`)
   - `lfm2.5-1.2b-instruct.yaml` (`1b_class`, 1.2B)
   - `arcee-lite.yaml` (`2b_class`, 1.5B)
   - `qwen3-1.7b.yaml` (`2b_class`, 1.7B, `enable_thinking: false`)
   - `gemma-4-e2b-it.yaml` (`2b_class`, ~2B effective, gated)
3. **`configs/training/experiments/<exp>.yaml`** — Experiment-specific
   overrides:
   - `smoke_format_b_lora.yaml` — Fast 20-step Format B LoRA sanity check
     (`max_train_samples: 64`, `max_val_samples: 32`, `tracking.mode: offline`)
   - `sft_format_b_lora.yaml` — Full Format B (verbatim text-only + host offset
     resolution) BF16 LoRA SFT run
   - `sft_format_a_lora.yaml` — Full Format A (explicit Unicode-scalar offsets)
     BF16 LoRA SFT run for head-to-head comparison

Every resolved configuration computes a deterministic `config_sha256` digest
over the merged dictionary so runs and benchmarks can be traced back to their
exact hyperparameters without exposing any private paths.

### Pure-Python YAML compatibility

Because `requirements-ci.txt` intentionally stays lightweight without `pyyaml`,
committed files under `configs/training/` use standard block mappings, lists,
scalars, and comments without YAML anchors, aliases, or multiline block
scalars. This guarantees identical parsing whether `PyYAML` (`yaml.safe_load`)
or the built-in pure-Python fallback is active.

## 3. Aggregate-only W&B privacy contract

StillCent's privacy invariants forbid sending raw SMS text, sender IDs, phone
numbers, account digits, per-row predictions, datasets, or model weights to any
external service. The W&B wrapper (`src/stillcent_sms/training/wandb_logger.py`)
enforces this contract fail-closed:

| Guard | Enforcement |
|---|---|
| **Config validation** | Rejects `tracking.log_model: true`, `log_tables: true`, `log_predictions: true`, or `log_dataset_artifacts: true`. |
| **Public path hygiene** | When `experiment.visibility: "public"`, rejects private or host-specific paths (`PRIVATE_DATA`, `all_sms`, `sms.db`, `/home/`, `/Users/`, `/mnt/`, Windows drive letters) in `dataset.export_dir`, `training.output_dir`, and `model.local_dir`. Committed YAMLs keep `dataset.export_dir: null` and pass `--export-dir` at runtime. |
| **Strict metric allowlist** | Only explicitly allowlisted scalar metrics (training/eval loss, learning rate, step/epoch, gradient norm, throughput, GPU memory, and aggregate benchmark metrics such as `decision.*`, `exact_match.*`, `per_field.*`, `efficiency.*`, plus hashes `git_sha`, `config_sha256`, `manifest_sha256`) are accepted. Unknown keys, arbitrary strings, `wandb.Table`, and artifact uploads are rejected. |
| **Offline / disabled fallback** | Setting `tracking.mode: "offline"` (or `WANDB_MODE=offline`) writes aggregate-only metrics locally without network access; `tracking.mode: "disabled"` or `provider: "none"` disables tracking cleanly even when `wandb` is not installed. |

## 4. WSL2 RTX 4070 local workflow

Local CUDA training runs inside a **native WSL2 `ext4`** checkout (not under
`/mnt/*`) with an NVIDIA RTX 4070 (12 GB VRAM, native BF16 support).

### Environment setup

1. Bootstrap the native WSL2 Python 3.11 `.venv` (installs PyTorch `cu124`,
   `llama-cpp-python`, `requirements.txt`, and `requirements-training.txt`
   including `datasets`, `peft`, `trl`, `bitsandbytes`, `pyyaml`, `wandb`, and
   `nvidia-ml-py`):
   ```bash
   ./scripts/setup_wsl.sh
   source scripts/activate_wsl.sh
   ```
2. Verify CUDA and BF16 availability:
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
   ```
3. Verify Dataset Studio split isolation and export leakage-verified JSONL
   bundles (private output stays under ignored `PRIVATE_DATA/`):
   ```bash
   python scripts/run_sms_processing.py studio-stats
   python scripts/run_sms_processing.py studio-export \
     --output-dir PRIVATE_DATA/sms_processing/exports/sft-v1 \
     --format both
   ```

### CPU dry-run validation (`--dry-run`)

Before allocating GPU memory, validate the merged YAML config, privacy rules,
manifest SHA-256, and split isolation on CPU:

```bash
python scripts/run_sms_processing.py train-sft \
  --model-config configs/training/models/lfm2.5-1.2b-instruct.yaml \
  --experiment-config configs/training/experiments/smoke_format_b_lora.yaml \
  --export-dir PRIVATE_DATA/sms_processing/exports/sft-v1 \
  --dry-run
```

### Live SFT training on RTX 4070 (12 GB VRAM)

Recommended training modes on a 12 GB RTX 4070:

| Memory Class | Example Models | Recommended Mode | Notes |
|---|---|---|---|
| `sub_500m` | `gemma-3-270m-it` | BF16 LoRA or BF16 Full FT | Fits comfortably with `bf16: true` and `per_device_train_batch_size: 4` |
| `sub_1b` | `qwen3-0.6b`, `qwen3.5-0.8b` | BF16 LoRA or BF16 Full FT (`adamw_bnb_8bit` + grad checkpointing) | `enable_thinking: false` set via model YAML |
| `1b_class` | `lfm2.5-1.2b-instruct` | BF16 LoRA (default) or BF16 Full FT (`adamw_bnb_8bit` + grad checkpointing) | `max_seq_length: 2048`, `grad_accum: 8` |
| `2b_class` | `arcee-lite`, `qwen3-1.7b`, `gemma-4-e2b-it` | BF16 LoRA (with gradient checkpointing) or 4-bit QLoRA (`nf4`) | Use `per_device_train_batch_size: 1–2` + higher `gradient_accumulation_steps` to stay within 12 GB VRAM |

Run a smoke test first, then full Format B and Format A LoRA runs:

```bash
python scripts/run_sms_processing.py train-sft \
  --model-config configs/training/models/lfm2.5-1.2b-instruct.yaml \
  --experiment-config configs/training/experiments/sft_format_b_lora.yaml \
  --export-dir PRIVATE_DATA/sms_processing/exports/sft-v1
```

All checkpoints and adapters write under ignored `TRAINING_ARTIFACTS/` and are
never committed to Git.

## 5. Phone monitoring notes

Because the W&B integration is strictly aggregate-only (numeric training loss,
eval loss, learning rate, throughput, VRAM, and aggregate `decision` /
`exact_match` / `per_field` / `efficiency` scores—never raw SMS text, sender
IDs, tables, or model weights), you can safely monitor long local RTX 4070 runs
from your phone:

1. Authenticate once in WSL2 with `wandb login` (or set `WANDB_API_KEY` in your
   local shell environment—never commit keys).
2. Run with `tracking.mode: "online"` (or override via `--wandb-mode online`)
   in a private W&B project (`stillcent-sft`).
3. Open the W&B mobile web dashboard on your phone to watch live loss curves,
   greedy validation `strict_end_to_end_exact_match`, `hard_negative_fpr`, and
   early-stopping progress while away from your workstation.
4. For fully air-gapped runs, keep `tracking.mode: "offline"` (the default in
   `base_sft.yaml`) and inspect local run summaries or run `wandb sync` only
   after confirming the offline run contains aggregate metrics alone.
