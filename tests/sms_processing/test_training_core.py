"""Pure-Python CI unit tests for `stillcent_sms.training` (zero ML/GPU deps required)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from stillcent_sms.cli import main as cli_main
from stillcent_sms.provenance import file_sha256
from stillcent_sms.training.config import (
    TRAINING_CONFIG_SCHEMA_VERSION,
    ChatTemplateConfig,
    TrainingConfigError,
    _parse_simple_yaml,
    deep_merge,
    load_training_config,
    validate_training_config,
)
from stillcent_sms.training.dataset import (
    IGNORE_INDEX,
    DatasetValidationError,
    apply_advisory_evidence_dropout,
    format_chat_example,
    load_sft_split,
    mask_prompt_labels,
    maybe_drop_advisory_evidence,
    tokenize_with_completion_only_mask,
    verify_export_manifest,
)
from stillcent_sms.training.eval_callback import (
    GreedyValEvalCallback,
    evaluate_val_predictions,
)
from stillcent_sms.training.wandb_logger import (
    SafeWandbLogger,
    WandbPrivacyError,
    flatten_benchmark_metrics,
    is_allowed_metric_key,
    log_benchmark_summary,
)


def _base_config_dict() -> dict[str, Any]:
    return {
        "schema_version": TRAINING_CONFIG_SCHEMA_VERSION,
        "experiment": {
            "name": "synthetic_sft_base",
            "description": "Synthetic CI test experiment",
            "visibility": "public",
            "tags": ["sft", "synthetic"],
            "seed": 42,
        },
        "model": {
            "name": "synthetic-slm-1b",
            "hf_model_id": "example-org/synthetic-slm-1b",
            "torch_dtype": "bfloat16",
            "max_seq_length": 1024,
            "parameter_class": "1b",
            "memory_class": "1b_class",
            "gated": False,
            "lora_target_modules": ["q_proj", "v_proj"],
            "chat_template": {
                "enable_thinking": False,
                "add_generation_prompt": True,
                "append_eos_to_target": True,
            },
            "gguf": {
                "repo_id": "example-org/synthetic-slm-1b-GGUF",
                "filename_prefix": "synthetic-slm-1b",
                "quant_sweep": ["Q4_K_M", "Q8_0"],
                "extra_files": [],
            },
        },
        "dataset": {
            "export_dir": None,
            "grounding_format": "format_b",
            "verify_manifest_sha256": True,
            "verify_split_isolation": True,
            "advisory_evidence_dropout_prob": 0.25,
            "advisory_evidence_dropout_seed": 42,
            "enabled_profile_ids": ["core-en", "india"],
        },
        "training": {
            "mode": "lora",
            "output_dir": "TRAINING_ARTIFACTS/synthetic_sft_base",
            "num_train_epochs": 2.0,
            "learning_rate": 2.0e-4,
            "bf16": True,
            "fp16": False,
            "early_stopping_patience": 3,
            "early_stopping_threshold": 0.0,
        },
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "bias": "none",
        },
        "tracking": {
            "provider": "wandb",
            "project": "stillcent-sft-test",
            "mode": "offline",
            "log_model": False,
            "log_tables": False,
            "log_predictions": False,
            "log_dataset_artifacts": False,
        },
    }


def _make_synthetic_posted_row(
    source_id: str,
    template_id: str,
    amount_str: str,
    merchant: str,
    acct_digits: str,
) -> dict[str, Any]:
    msg = f"Rs {amount_str} debited from A/c XX{acct_digits} at {merchant}."
    amt_start = msg.index(f"Rs {amount_str}")
    amt_end = amt_start + len(f"Rs {amount_str}")
    dir_start = msg.index("debited")
    dir_end = dir_start + len("debited")
    acct_start = msg.index(f"XX{acct_digits}")
    acct_end = acct_start + len(f"XX{acct_digits}")
    cp_start = msg.index(merchant)
    cp_end = cp_start + len(merchant)

    extractor_input = {
        "contract": "stillcent.alert-extractor-input/2",
        "output_contract": "stillcent.alert-extractor/2",
        "message": msg,
        "sender_family": "SYNTHBANK",
        "source_channel": "sms",
        "source_app_id": None,
        "source_app_display_name": None,
        "primary_currency": "INR",
        "enabled_profile_ids": ["core-en", "india"],
        "advisory_evidence": [
            {
                "kind": "amount",
                "source_span": {
                    "start_scalar": amt_start,
                    "end_scalar": amt_end,
                    "text": f"Rs {amount_str}",
                },
                "clause": "c0",
                "suggested_interpretation": amount_str,
                "provenance": {"candidate_id": "cand-0", "analyzer_kind": "candidate"},
                "analyzer_version": "stillcent.alert-analysis/3",
            }
        ],
        "output_rules": {
            "one_json_document": True,
            "decisions": ["none", "abstain", "posted"],
            "posted_required_fields": ["amount", "direction", "account", "counterparty"],
            "source_spans": "zero_based_half_open_unicode_scalars",
            "transaction_time_forbidden": True,
        },
    }
    target_a = {
        "decision": "posted",
        "amount": {
            "value": amount_str,
            "currency": "INR",
            "evidence": {
                "start_scalar": amt_start,
                "end_scalar": amt_end,
                "text": f"Rs {amount_str}",
            },
        },
        "direction": {
            "value": "debit",
            "evidence": {
                "start_scalar": dir_start,
                "end_scalar": dir_end,
                "text": "debited",
            },
        },
        "account": {
            "reference": acct_digits,
            "evidence": {
                "start_scalar": acct_start,
                "end_scalar": acct_end,
                "text": f"XX{acct_digits}",
            },
        },
        "counterparty": {
            "value": merchant,
            "evidence": {
                "start_scalar": cp_start,
                "end_scalar": cp_end,
                "text": merchant,
            },
        },
    }
    target_b = {
        "decision": "posted",
        "amount": {"value": amount_str, "currency": "INR", "evidence": f"Rs {amount_str}"},
        "direction": {"value": "debit", "evidence": "debited"},
        "account": {"reference": acct_digits, "evidence": f"XX{acct_digits}"},
        "counterparty": {"value": merchant, "evidence": merchant},
    }
    user_json = json.dumps(extractor_input, ensure_ascii=False, separators=(",", ":"))
    return {
        "source_id": source_id,
        "dataset_origin": "synthetic_multi_channel",
        "source_channel": "sms",
        "category": "bank_debit",
        "macro_group": "posted_candidate",
        "template_id": template_id,
        "label_origin": "synthetic_programmatic",
        "extractor_input": extractor_input,
        "target_format_a": target_a,
        "target_format_b": target_b,
        "messages_format_a": [
            {"role": "system", "content": "Extract alert JSON (Format A)."},
            {"role": "user", "content": user_json},
            {
                "role": "assistant",
                "content": json.dumps(target_a, ensure_ascii=False, separators=(",", ":")),
            },
        ],
        "messages_format_b": [
            {"role": "system", "content": "Extract alert JSON (Format B)."},
            {"role": "user", "content": user_json},
            {
                "role": "assistant",
                "content": json.dumps(target_b, ensure_ascii=False, separators=(",", ":")),
            },
        ],
    }


def _make_synthetic_none_row(source_id: str, template_id: str, body: str) -> dict[str, Any]:
    extractor_input = {
        "contract": "stillcent.alert-extractor-input/2",
        "output_contract": "stillcent.alert-extractor/2",
        "message": body,
        "sender_family": "SYNTHPROMO",
        "source_channel": "sms",
        "source_app_id": None,
        "source_app_display_name": None,
        "primary_currency": "INR",
        "enabled_profile_ids": ["core-en", "india"],
        "advisory_evidence": [],
        "output_rules": {
            "one_json_document": True,
            "decisions": ["none", "abstain", "posted"],
            "posted_required_fields": ["amount", "direction", "account", "counterparty"],
            "source_spans": "zero_based_half_open_unicode_scalars",
            "transaction_time_forbidden": True,
        },
    }
    target = {"decision": "none"}
    user_json = json.dumps(extractor_input, ensure_ascii=False, separators=(",", ":"))
    target_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    return {
        "source_id": source_id,
        "dataset_origin": "synthetic_multi_channel",
        "source_channel": "sms",
        "category": "promo",
        "macro_group": "hard_negative",
        "template_id": template_id,
        "label_origin": "synthetic_programmatic",
        "extractor_input": extractor_input,
        "target_format_a": target,
        "target_format_b": target,
        "messages_format_a": [
            {"role": "system", "content": "Extract alert JSON (Format A)."},
            {"role": "user", "content": user_json},
            {"role": "assistant", "content": target_json},
        ],
        "messages_format_b": [
            {"role": "system", "content": "Extract alert JSON (Format B)."},
            {"role": "user", "content": user_json},
            {"role": "assistant", "content": target_json},
        ],
    }


def _write_synthetic_export(
    export_dir: Path,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]] | None = None,
) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    splits_data = {"train": train_rows, "val": val_rows, "test": test_rows or []}
    splits_manifest: dict[str, Any] = {}
    for split_name, rows in splits_data.items():
        path = export_dir / f"{split_name}.jsonl"
        payload = "".join(
            json.dumps({**r, "split": split_name}, ensure_ascii=False, separators=(",", ":"))
            + "\n"
            for r in rows
        )
        path.write_text(payload, encoding="utf-8")
        splits_manifest[split_name] = {
            "file": path.name,
            "row_count": len(rows),
            "unique_templates": len({r["template_id"] for r in rows}),
            "file_sha256": file_sha256(path),
        }

    manifest = {
        "contract": "stillcent.studio-colab-export/1",
        "exported_at_iso": "2027-01-01T00:00:00Z",
        "formats": ["format_a", "format_b"],
        "include_prefilter_excluded": False,
        "enabled_profile_ids": ["core-en", "india"],
        "split_isolation": {
            "ok": True,
            "template_overlaps": 0,
            "exact_body_overlaps": 0,
            "counts": {k: len(v) for k, v in splits_data.items()},
        },
        "total_exported_rows": sum(len(v) for v in splits_data.values()),
        "splits": splits_manifest,
    }
    (export_dir / "export_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return export_dir


class _FakeTokenizer:
    eos_token = "<|eos|>"
    eos_token_id = 999
    pad_token = "<|pad|>"
    pad_token_id = 0

    def __init__(self) -> None:
        self.last_template_kwargs: dict[str, Any] = {}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        assert tokenize is False
        self.last_template_kwargs = dict(kwargs)
        chunks = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            chunks.append("<assistant>")
        return "".join(chunks)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        idx = 0
        while idx < len(text):
            if text.startswith(self.eos_token, idx):
                tokens.append(self.eos_token_id)
                idx += len(self.eos_token)
            else:
                tokens.append((ord(text[idx]) % 250) + 1)
                idx += 1
        return tokens


class _FakeWandbRun:
    def __init__(self, init_kwargs: dict[str, Any]) -> None:
        self.init_kwargs = init_kwargs
        self.logged: list[tuple[dict[str, Any], int | None]] = []
        self.summary: dict[str, Any] = {}
        self.finished = False

    def log(self, payload: dict[str, Any], step: int | None = None) -> None:
        self.logged.append((dict(payload), step))

    def finish(self) -> None:
        self.finished = True


class _FakeWandbModule:
    def __init__(self) -> None:
        self.runs: list[_FakeWandbRun] = []

    def init(self, **kwargs: Any) -> _FakeWandbRun:
        run = _FakeWandbRun(kwargs)
        self.runs.append(run)
        return run


# ---------------------------------------------------------------------------
# 1. Config loading, pure-Python YAML parser, merging, privacy, & SHA-256
# ---------------------------------------------------------------------------


def test_simple_yaml_parser_handles_nested_blocks_lists_and_scalars() -> None:
    text = """
    # Header comment
    schema_version: "stillcent.training-sft-config/1"
    experiment:
      name: test_exp
      visibility: public
      tags:
        - sft
        - format_b
      seed: 123
    training:
      learning_rate: 2.0e-4
      bf16: true
      fp16: false
      eval_steps: null
      lora_targets: ["q_proj", "v_proj"]
    """
    parsed = _parse_simple_yaml(text)
    assert parsed["schema_version"] == "stillcent.training-sft-config/1"
    assert parsed["experiment"]["tags"] == ["sft", "format_b"]
    assert parsed["experiment"]["seed"] == 123
    assert parsed["training"]["learning_rate"] == pytest.approx(2.0e-4)
    assert parsed["training"]["bf16"] is True
    assert parsed["training"]["fp16"] is False
    assert parsed["training"]["eval_steps"] is None
    assert parsed["training"]["lora_targets"] == ["q_proj", "v_proj"]


def test_config_merge_validation_and_sha256_stability(tmp_path: Path) -> None:
    base_yaml = tmp_path / "base_sft.yaml"
    model_yaml = tmp_path / "model.yaml"
    exp_yaml = tmp_path / "exp.yaml"

    base_yaml.write_text(
        """
schema_version: "stillcent.training-sft-config/1"
experiment:
  name: base_sft
  visibility: public
  seed: 42
dataset:
  grounding_format: format_b
  verify_manifest_sha256: true
  verify_split_isolation: true
  advisory_evidence_dropout_prob: 0.25
training:
  mode: lora
  output_dir: "TRAINING_ARTIFACTS/base"
  learning_rate: 2.0e-4
  early_stopping_patience: 3
tracking:
  provider: wandb
  mode: offline
  log_model: false
  log_tables: false
  log_predictions: false
  log_dataset_artifacts: false
""".strip()
        + "\n",
        encoding="utf-8",
    )
    model_yaml.write_text(
        """
model:
  name: synthetic-1b
  hf_model_id: "example/synthetic-1b"
  parameter_class: "1b"
  memory_class: "1b_class"
  gated: false
  lora_target_modules: ["q_proj", "k_proj", "v_proj"]
  chat_template:
    enable_thinking: false
""".strip()
        + "\n",
        encoding="utf-8",
    )
    exp_yaml.write_text(
        f"""
base_config: "{base_yaml.name}"
model_config: "{model_yaml.name}"
experiment:
  name: synthetic_full_ft_exp
training:
  mode: full_ft
  optim: adamw_bnb_8bit
  output_dir: "TRAINING_ARTIFACTS/synthetic_full_ft_exp"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg1 = load_training_config(experiment_path=exp_yaml)
    cfg2 = load_training_config(base_path=base_yaml, model_path=model_yaml, experiment_path=exp_yaml)
    assert cfg1.config_sha256 == cfg2.config_sha256
    assert cfg1.model.name == "synthetic-1b"
    assert cfg1.model.chat_template.enable_thinking is False
    assert cfg1.training.mode == "full_ft"
    assert cfg1.training.optim == "adamw_bnb_8bit"
    assert cfg1.resolved_lora_target_modules() == ("q_proj", "k_proj", "v_proj")

    cfg3 = load_training_config(
        experiment_path=exp_yaml, overrides={"training": {"learning_rate": 1.0e-4}}
    )
    assert cfg3.config_sha256 != cfg1.config_sha256


@pytest.mark.parametrize(
    "mutation",
    [
        {"tracking": {"log_model": True}},
        {"tracking": {"log_tables": True}},
        {"tracking": {"log_predictions": True}},
        {"tracking": {"log_dataset_artifacts": True}},
        {"dataset": {"verify_manifest_sha256": False}},
        {"dataset": {"verify_split_isolation": False}},
        {"dataset": {"export_dir": "PRIVATE_DATA/sms_processing/exports/run1"}},
        {"training": {"output_dir": "/home/user/private_runs"}},
        {"model": {"local_dir": "C:\\Users\\alice\\private_models"}},
        {"unknown_section": {"foo": 1}},
    ],
)
def test_config_privacy_and_schema_guardrails_reject_unsafe_configs(
    mutation: dict[str, Any],
) -> None:
    bad = deep_merge(_base_config_dict(), mutation)
    with pytest.raises(TrainingConfigError):
        validate_training_config(bad)


# ---------------------------------------------------------------------------
# 2. Manifest SHA-256 & split isolation fail-closed checks
# ---------------------------------------------------------------------------


def test_manifest_sha256_and_split_isolation_fail_closed(tmp_path: Path) -> None:
    train_rows = [
        _make_synthetic_posted_row("s1", "tmpl_a", "450.00", "Coffee Shop", "1234"),
        _make_synthetic_none_row("s2", "tmpl_b", "Get 50% off your next order today!"),
    ]
    val_rows = [
        _make_synthetic_posted_row("s3", "tmpl_c", "920.50", "Book Store", "5678"),
    ]
    export_dir = _write_synthetic_export(tmp_path / "export_ok", train_rows, val_rows)

    verified = verify_export_manifest(export_dir)
    assert verified["split_isolation_ok"] is True
    assert verified["split_counts"]["train"] == 2
    assert verified["split_counts"]["val"] == 1
    assert len(verified["manifest_sha256"]) == 64

    # 1. Tamper train.jsonl without updating manifest -> SHA-256 mismatch
    (export_dir / "train.jsonl").write_text(
        (export_dir / "train.jsonl").read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="SHA-256 mismatch"):
        verify_export_manifest(export_dir)

    # 2. Cross-split template overlap even if manifest claims ok=True
    leaked_val = [
        _make_synthetic_posted_row("s4", "tmpl_a", "120.00", "Bakery", "9999"),
    ]
    leaked_dir = _write_synthetic_export(tmp_path / "export_leaked", train_rows, leaked_val)
    with pytest.raises(DatasetValidationError, match="cross-split isolation failed"):
        verify_export_manifest(leaked_dir)

    # 3. Manifest explicitly reports split_isolation.ok = False
    bad_iso_dir = _write_synthetic_export(tmp_path / "export_bad_iso", train_rows, val_rows)
    manifest_path = bad_iso_dir / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["split_isolation"]["ok"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="split_isolation"):
        verify_export_manifest(bad_iso_dir)


# ---------------------------------------------------------------------------
# 3. Completion-only loss masking & model-agnostic chat template formatting
# ---------------------------------------------------------------------------


def test_completion_only_loss_masking_and_chat_template() -> None:
    tokenizer = _FakeTokenizer()
    row = _make_synthetic_posted_row("s1", "tmpl_a", "250.00", "Metro Mart", "4321")
    chat_cfg = ChatTemplateConfig(
        enable_thinking=False,
        add_generation_prompt=True,
        extra_kwargs={"custom_flag": True},
        append_eos_to_target=True,
    )

    prompt_text, target_text = format_chat_example(row["messages_format_b"], tokenizer, chat_cfg)
    assert tokenizer.last_template_kwargs == {"enable_thinking": False, "custom_flag": True}
    assert target_text.endswith(tokenizer.eos_token)

    encoded = tokenize_with_completion_only_mask(
        prompt_text, target_text, tokenizer, max_seq_length=2048
    )
    prompt_len = encoded["prompt_token_count"]
    assert prompt_len > 0
    assert encoded["labels"][:prompt_len] == [IGNORE_INDEX] * prompt_len
    assert encoded["labels"][prompt_len:] == encoded["input_ids"][prompt_len:]
    assert encoded["labels"][-1] == tokenizer.eos_token_id
    assert all(tok != IGNORE_INDEX for tok in encoded["labels"][prompt_len:])

    # Direct low-level mask helper
    assert mask_prompt_labels([10, 20, 30, 40, 999], 3) == [-100, -100, -100, 40, 999]


# ---------------------------------------------------------------------------
# 4. Deterministic advisory-evidence dropout & JSON validity
# ---------------------------------------------------------------------------


def test_advisory_evidence_dropout_determinism_and_json_validity(tmp_path: Path) -> None:
    rows = [
        _make_synthetic_posted_row(f"s{i}", f"tmpl_{i}", f"{100 + i}.00", f"Shop{i}", f"{1000 + i}")
        for i in range(20)
    ]

    # Single-row helper preserves valid extractor_input contract
    dropped_input = apply_advisory_evidence_dropout(rows[0]["extractor_input"], drop=True)
    assert dropped_input["advisory_evidence"] == []
    assert dropped_input["message"] == rows[0]["extractor_input"]["message"]
    assert rows[0]["extractor_input"]["advisory_evidence"] != []  # original not mutated

    # Deterministic across repeated calls
    run_a = [
        maybe_drop_advisory_evidence(r, dropout_prob=0.5, seed=77, row_index=i)
        for i, r in enumerate(rows)
    ]
    run_b = [
        maybe_drop_advisory_evidence(r, dropout_prob=0.5, seed=77, row_index=i)
        for i, r in enumerate(rows)
    ]
    flags_a = [flag for _, flag in run_a]
    flags_b = [flag for _, flag in run_b]
    assert flags_a == flags_b
    assert any(flags_a) and not all(flags_a)

    for updated, was_dropped in run_a:
        user_msg = json.loads(updated["messages_format_b"][1]["content"])
        assert user_msg["contract"] == "stillcent.alert-extractor-input/2"
        if was_dropped:
            assert updated["extractor_input"]["advisory_evidence"] == []
            assert user_msg["advisory_evidence"] == []
        else:
            assert len(updated["extractor_input"]["advisory_evidence"]) == 1
            assert len(user_msg["advisory_evidence"]) == 1

    # End-to-end via load_sft_split
    export_dir = _write_synthetic_export(tmp_path / "export_drop", rows[:10], rows[10:12])
    loaded, info = load_sft_split(
        export_dir,
        "train",
        grounding_format="format_b",
        dropout_prob=1.0,
        dropout_seed=42,
    )
    assert info["advisory_dropout_applied"] == 10
    assert all(r["extractor_input"]["advisory_evidence"] == [] for r in loaded)


# ---------------------------------------------------------------------------
# 5. W&B privacy allowlist guard, offline/disabled fallback, benchmark logging
# ---------------------------------------------------------------------------


def test_wandb_privacy_guard_and_benchmark_summary() -> None:
    assert is_allowed_metric_key("train/loss") is True
    assert is_allowed_metric_key("val/exact_match/resolved_span_exact_match") is True
    assert is_allowed_metric_key("benchmark/per_field/by_channel/sms/posted_f1") is True
    assert is_allowed_metric_key("benchmark/per_field/by_channel/unknown_chan/posted_f1") is False
    assert is_allowed_metric_key("raw_sms_body") is False

    fake_wandb = _FakeWandbModule()
    logger = SafeWandbLogger(
        project="stillcent-sft-test",
        run_name="synthetic-run",
        mode="offline",
        wandb_module=fake_wandb,
        metadata={"model_name": "synthetic-1b", "seed": 42},
    )
    assert logger.active_mode == "offline"
    assert len(fake_wandb.runs) == 1

    # Reject unknown keys, strings, booleans, NaN, tables, artifacts, models
    with pytest.raises(WandbPrivacyError):
        logger.log_metrics({"unknown/metric": 1.0})
    with pytest.raises(WandbPrivacyError):
        logger.log_metrics({"train/loss": "raw text leak"})
    with pytest.raises(WandbPrivacyError):
        logger.log_metrics({"train/loss": True})
    with pytest.raises(WandbPrivacyError):
        logger.log_metrics({"train/loss": math.nan})
    with pytest.raises(WandbPrivacyError):
        logger.log_metrics({"train/loss": {"nested": "table"}})
    with pytest.raises(WandbPrivacyError):
        logger.log_table("predictions", data=[])
    with pytest.raises(WandbPrivacyError):
        logger.log_artifact("model.safetensors")
    with pytest.raises(WandbPrivacyError):
        logger.log_model("checkpoint-1")

    # Log benchmark aggregate metrics + verified hashes
    sample_metrics = {
        "decision": {"total_rows": 10, "accuracy": 0.9, "posted_f1": 0.92, "none_fpr": 0.05},
        "exact_match": {
            "strict_end_to_end_exact_match": 0.85,
            "resolved_span_exact_match": 0.9,
        },
        "per_field": {
            "amount_currency_accuracy": 0.95,
            "direction_accuracy": 1.0,
            "by_channel": {"sms": {"count": 10, "posted_f1": 0.92}},
        },
        "efficiency": {"tokens_per_sec": 48.5, "ms_per_alert_mean": 31.2},
    }
    logged = log_benchmark_summary(
        logger,
        sample_metrics,
        prefix="benchmark",
        gguf_size_mb=980.5,
        git_sha="abcdef1234567",
        config_sha256="a" * 64,
        manifest_sha256="b" * 64,
        step=100,
    )
    assert logged["benchmark/decision/posted_f1"] == 0.92
    assert logged["benchmark/efficiency/gguf_size_mb"] == 980.5
    assert logged["benchmark/per_field/by_channel/sms/posted_f1"] == 0.92
    assert logger.recorded_metadata["git_sha"] == "abcdef1234567"
    assert logger.recorded_metadata["config_sha256"] == "a" * 64
    assert logger.recorded_metadata["manifest_sha256"] == "b" * 64

    # Disabled fallback works with no wandb module
    disabled = SafeWandbLogger(mode="disabled")
    assert disabled.active_mode == "disabled"
    flat = flatten_benchmark_metrics(sample_metrics, prefix="val")
    disabled.log_metrics(flat, step=1)
    assert len(disabled.recorded_events) == 1
    logger.finish()
    assert fake_wandb.runs[0].finished is True


# ---------------------------------------------------------------------------
# 6. GreedyValEvalCallback aggregate-only evaluation with fake model
# ---------------------------------------------------------------------------


def test_eval_callback_aggregate_only_with_fake_model() -> None:
    posted_row = _make_synthetic_posted_row("v1", "tmpl_v1", "799.00", "City Diner", "8877")
    none_row = _make_synthetic_none_row("v2", "tmpl_v2", "Reminder: pay your utility bill soon.")
    val_rows = [posted_row, none_row]

    def _fake_generate(prompt_messages: list[dict[str, str]]) -> tuple[str, int, int]:
        user_payload = json.loads(prompt_messages[-1]["content"])
        if "City Diner" in user_payload["message"]:
            return (
                json.dumps(posted_row["target_format_b"], ensure_ascii=False, separators=(",", ":")),
                40,
                25,
            )
        return (json.dumps({"decision": "none"}), 30, 5)

    metrics = evaluate_val_predictions(val_rows, _fake_generate, grounding_format="format_b")
    assert metrics["decision"]["accuracy"] == 1.0
    assert metrics["exact_match"]["resolved_span_exact_match"] == 1.0
    assert metrics["per_field"]["amount_currency_accuracy"] == 1.0

    # Ensure zero raw SMS text appears in serialized aggregate metrics
    serialized = json.dumps(metrics)
    assert "City Diner" not in serialized
    assert "8877" not in serialized
    assert "utility bill" not in serialized

    logger = SafeWandbLogger(mode="disabled")
    cb = GreedyValEvalCallback(val_rows, grounding_format="format_b", wandb_logger=logger)
    result = cb.run_eval(_fake_generate, step=5)
    assert result["flat"]["val/decision/accuracy"] == 1.0
    assert len(logger.recorded_events) == 1
    assert logger.recorded_events[0]["step"] == 5


# ---------------------------------------------------------------------------
# 7. CLI `train-check` and `train-sft --dry-run` pure-Python end-to-end
# ---------------------------------------------------------------------------


def test_cli_train_check_and_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train_rows = [_make_synthetic_posted_row("t1", "tmpl_t1", "300.00", "Fresh Mart", "1122")]
    val_rows = [_make_synthetic_none_row("v1", "tmpl_v1", "Your verification code is 998877.")]
    export_dir = _write_synthetic_export(tmp_path / "export", train_rows, val_rows)

    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(
        """
schema_version: "stillcent.training-sft-config/1"
experiment:
  name: cli_smoke_exp
  visibility: private
model:
  name: synthetic-1b
  hf_model_id: "example/synthetic-1b"
dataset:
  grounding_format: format_b
  advisory_evidence_dropout_prob: 0.5
training:
  mode: lora
  output_dir: "TRAINING_ARTIFACTS/cli_smoke_exp"
tracking:
  provider: wandb
  mode: disabled
  log_model: false
  log_tables: false
  log_predictions: false
  log_dataset_artifacts: false
""".strip()
        + "\n",
        encoding="utf-8",
    )

    rc = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "train-check",
            "--experiment-config",
            str(cfg_path),
            "--export-dir",
            str(export_dir),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["dry_run"] is True
    assert out["dataset_verified"] is True
    assert out["train_rows"] == 1
    assert out["val_rows"] == 1
    assert len(out["config_sha256"]) == 64
    assert len(out["manifest_sha256"]) == 64

    rc2 = cli_main(
        [
            "--repo-root",
            str(tmp_path),
            "train-sft",
            "--experiment-config",
            str(cfg_path),
            "--export-dir",
            str(export_dir),
            "--dry-run",
        ]
    )
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["config_sha256"] == out["config_sha256"]


def test_committed_training_configs_validate_and_match_pure_python_yaml_parser() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_root = repo_root / "configs" / "training"
    base_yaml = cfg_root / "base_sft.yaml"
    model_yamls = sorted((cfg_root / "models").glob("*.yaml"))
    exp_yamls = sorted((cfg_root / "experiments").glob("*.yaml"))

    assert base_yaml.is_file()
    assert model_yamls
    assert exp_yamls

    # Every committed YAML file must parse cleanly via the pure-Python fallback parser
    for yaml_path in [base_yaml, *model_yamls, *exp_yamls]:
        text = yaml_path.read_text(encoding="utf-8")
        simple_parsed = _parse_simple_yaml(text)
        assert isinstance(simple_parsed, dict) and simple_parsed

    # Every committed model x experiment combination must validate cleanly
    for exp_path in exp_yamls:
        standalone = load_training_config(experiment_path=exp_path, repo_root=repo_root)
        assert len(standalone.config_sha256) == 64
        for model_path in model_yamls:
            merged = load_training_config(
                base_path=base_yaml,
                model_path=model_path,
                experiment_path=exp_path,
                repo_root=repo_root,
            )
            assert merged.model.hf_model_id
            assert len(merged.config_sha256) == 64


def test_cli_train_check_public_yaml_allows_runtime_private_cli_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    train_rows = [_make_synthetic_posted_row("t1", "tmpl_pub1", "300.00", "Fresh Mart", "1122")]
    val_rows = [_make_synthetic_none_row("v1", "tmpl_pub2", "Your verification code is 998877.")]
    private_export = _write_synthetic_export(
        tmp_path / "PRIVATE_DATA" / "sms_processing" / "exports" / "sft-v1",
        train_rows,
        val_rows,
    )
    private_out = tmp_path / "PRIVATE_DATA" / "runs" / "smoke"

    rc = cli_main(
        [
            "--repo-root",
            str(repo_root),
            "train-check",
            "--model-config",
            "configs/training/models/lfm2.5-1.2b-instruct.yaml",
            "--experiment-config",
            "configs/training/experiments/smoke_format_b_lora.yaml",
            "--export-dir",
            str(private_export),
            "--output-dir",
            str(private_out),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["dataset_verified"] is True
    assert out["train_rows"] == 1
    assert out["val_rows"] == 1

    # A visibility="public" YAML that hardcodes a private path inside the YAML MUST still fail
    bad_public_yaml = tmp_path / "bad_public.yaml"
    bad_public_yaml.write_text(
        """
schema_version: "stillcent.training-sft-config/1"
experiment:
  name: bad_public
  visibility: public
model:
  name: synthetic-1b
  hf_model_id: "example/synthetic-1b"
dataset:
  export_dir: "PRIVATE_DATA/sms_processing/exports/sft-v1"
training:
  mode: lora
  output_dir: "TRAINING_ARTIFACTS/bad_public"
tracking:
  provider: wandb
  mode: disabled
  log_model: false
  log_tables: false
  log_predictions: false
  log_dataset_artifacts: false
""".strip()
        + "\n",
        encoding="utf-8",
    )
    rc_bad = cli_main(
        [
            "--repo-root",
            str(repo_root),
            "train-check",
            "--experiment-config",
            str(bad_public_yaml),
            "--export-dir",
            str(private_export),
        ]
    )
    assert rc_bad == 2
    err_out = json.loads(capsys.readouterr().out)
    assert err_out["status"] == "failed"
    assert "privacy guardrail" in err_out["reason"]


