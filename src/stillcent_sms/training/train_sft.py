"""Model-agnostic HF transformers + peft + trl SFT training entry point."""

from __future__ import annotations

import importlib
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from stillcent_sms.provenance import atomic_write_json, ensure_private_directory

from .config import TrainingConfig, TrainingConfigError, load_training_config
from .dataset import (
    DatasetValidationError,
    format_chat_example,
    load_sft_split,
    tokenize_with_completion_only_mask,
)
from .eval_callback import GreedyValEvalCallback, build_hf_eval_callback
from .wandb_logger import SafeWandbLogger


def _current_git_sha(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    sha = completed.stdout.strip()
    return sha if sha else None


def _resolve_torch_dtype(torch_mod: Any, dtype_name: str) -> Any:
    if dtype_name == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "float32": torch_mod.float32,
    }
    if dtype_name not in mapping:
        raise TrainingConfigError(f"unsupported torch_dtype: {dtype_name!r}")
    return mapping[dtype_name]


def validate_training_setup(
    *,
    repo_root: Path,
    base_config: Path | None = None,
    model_config: Path | None = None,
    experiment_config: Path | None = None,
    export_dir: Path | None = None,
    output_dir: Path | None = None,
    wandb_mode: str | None = None,
    require_export_dir: bool = False,
) -> tuple[TrainingConfig, dict[str, Any]]:
    """Validate config, privacy guardrails, and optional export manifest without GPU/ML deps."""

    overrides: dict[str, Any] = {}
    if export_dir is not None:
        overrides.setdefault("dataset", {})["export_dir"] = str(export_dir)
    if output_dir is not None:
        overrides.setdefault("training", {})["output_dir"] = str(output_dir)
    if wandb_mode is not None:
        overrides.setdefault("tracking", {})["mode"] = wandb_mode

    config = load_training_config(
        base_path=base_config,
        model_path=model_config,
        experiment_path=experiment_config,
        overrides=overrides or None,
        repo_root=repo_root,
        allow_runtime_private_paths=bool(overrides),
    )

    summary: dict[str, Any] = {
        "status": "ok",
        "dry_run": True,
        "experiment_name": config.experiment.name,
        "model_name": config.model.name,
        "hf_model_id": config.model.hf_model_id,
        "training_mode": config.training.mode,
        "grounding_format": config.dataset.grounding_format,
        "config_sha256": config.config_sha256,
        "git_sha": _current_git_sha(repo_root),
        "lora_target_modules": list(config.resolved_lora_target_modules()),
    }

    resolved_export_dir = config.dataset.export_dir
    if resolved_export_dir is None:
        if require_export_dir:
            raise DatasetValidationError("dataset.export_dir is required for training")
        summary["dataset_verified"] = False
        return config, summary

    export_path = Path(resolved_export_dir)
    if not export_path.is_absolute():
        export_path = (repo_root / export_path).resolve()

    train_rows, train_manifest = load_sft_split(
        export_path,
        config.dataset.train_split,
        grounding_format=config.dataset.grounding_format,
        dropout_prob=config.dataset.advisory_evidence_dropout_prob,
        dropout_seed=config.dataset.advisory_evidence_dropout_seed,
        max_samples=config.dataset.max_train_samples,
        verify_manifest=config.dataset.verify_manifest_sha256,
        require_split_isolation=config.dataset.verify_split_isolation,
    )
    val_rows, _ = load_sft_split(
        export_path,
        config.dataset.val_split,
        grounding_format=config.dataset.grounding_format,
        dropout_prob=0.0,
        max_samples=config.dataset.max_val_samples,
        verify_manifest=False,
        require_split_isolation=False,
    )

    summary["dataset_verified"] = True
    summary["manifest_sha256"] = train_manifest.get("manifest_sha256")
    summary["train_rows"] = len(train_rows)
    summary["val_rows"] = len(val_rows)
    summary["advisory_dropout_applied"] = train_manifest.get("advisory_dropout_applied", 0)
    return config, summary


def run_train_sft(
    *,
    repo_root: Path,
    base_config: Path | None = None,
    model_config: Path | None = None,
    experiment_config: Path | None = None,
    export_dir: Path | None = None,
    output_dir: Path | None = None,
    wandb_mode: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run SFT training (or pure-Python `--dry-run` validation) from YAML config."""

    config, summary = validate_training_setup(
        repo_root=repo_root,
        base_config=base_config,
        model_config=model_config,
        experiment_config=experiment_config,
        export_dir=export_dir,
        output_dir=output_dir,
        wandb_mode=wandb_mode,
        require_export_dir=not dry_run,
    )

    if dry_run:
        # Exercise W&B privacy logger in disabled mode during dry-run to confirm metadata validity
        logger = SafeWandbLogger(
            project=config.tracking.project,
            entity=config.tracking.entity,
            run_name=config.experiment.name,
            mode="disabled",
            enabled=False,
            metadata={
                "git_sha": summary["git_sha"],
                "config_sha256": config.config_sha256,
                "manifest_sha256": summary.get("manifest_sha256"),
                "model_name": config.model.name,
                "experiment_name": config.experiment.name,
                "grounding_format": config.dataset.grounding_format,
                "training_mode": config.training.mode,
                "seed": config.training.seed,
            },
        )
        logger.finish()
        return summary

    # Lazy-import heavy ML stack only during live training
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    datasets_mod = importlib.import_module("datasets")
    trl = importlib.import_module("trl")
    peft = (
        importlib.import_module("peft")
        if config.training.mode in {"lora", "qlora"}
        else None
    )

    assert config.dataset.export_dir is not None
    export_path = Path(config.dataset.export_dir)
    if not export_path.is_absolute():
        export_path = (repo_root / export_path).resolve()

    train_rows, train_manifest = load_sft_split(
        export_path,
        config.dataset.train_split,
        grounding_format=config.dataset.grounding_format,
        dropout_prob=config.dataset.advisory_evidence_dropout_prob,
        dropout_seed=config.dataset.advisory_evidence_dropout_seed,
        max_samples=config.dataset.max_train_samples,
        verify_manifest=config.dataset.verify_manifest_sha256,
        require_split_isolation=config.dataset.verify_split_isolation,
    )
    val_rows, _ = load_sft_split(
        export_path,
        config.dataset.val_split,
        grounding_format=config.dataset.grounding_format,
        dropout_prob=0.0,
        max_samples=config.dataset.max_val_samples,
        verify_manifest=False,
        require_split_isolation=False,
    )

    out_path = Path(config.training.output_dir)
    if not out_path.is_absolute():
        out_path = (repo_root / out_path).resolve()
    ensure_private_directory(out_path)

    model_source = config.model.local_dir or config.model.hf_model_id
    if config.model.local_dir and not Path(config.model.local_dir).is_absolute():
        candidate = (repo_root / config.model.local_dir).resolve()
        if candidate.exists():
            model_source = str(candidate)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_source,
        revision=config.model.revision,
        trust_remote_code=config.model.trust_remote_code,
    )
    if config.model.chat_template.pad_token is not None:
        tokenizer.pad_token = config.model.chat_template.pad_token
    elif tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {
        "revision": config.model.revision,
        "trust_remote_code": config.model.trust_remote_code,
        "torch_dtype": _resolve_torch_dtype(torch, config.model.torch_dtype),
    }
    if config.model.attn_implementation:
        model_kwargs["attn_implementation"] = config.model.attn_implementation

    if config.training.mode == "qlora" or config.quantization.load_in_4bit:
        model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.quantization.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.quantization.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=_resolve_torch_dtype(
                torch, config.quantization.bnb_4bit_compute_dtype
            ),
        )

    model = transformers.AutoModelForCausalLM.from_pretrained(model_source, **model_kwargs)
    if config.training.gradient_checkpointing:
        model.config.use_cache = False

    peft_config = None
    if config.training.mode in {"lora", "qlora"}:
        assert peft is not None
        peft_config = peft.LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            lora_dropout=config.lora.dropout,
            bias=config.lora.bias,
            task_type="CAUSAL_LM",
            target_modules=list(config.resolved_lora_target_modules()),
            modules_to_save=list(config.lora.modules_to_save) or None,
        )

    def _prepare_features(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        features: list[dict[str, Any]] = []
        for row in rows:
            prompt_text, target_text = format_chat_example(
                row["messages"], tokenizer, config.model.chat_template
            )
            encoded = tokenize_with_completion_only_mask(
                prompt_text,
                target_text,
                tokenizer,
                max_seq_length=config.model.max_seq_length,
            )
            features.append(
                {
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "labels": encoded["labels"],
                }
            )
        return features

    train_dataset = datasets_mod.Dataset.from_list(_prepare_features(train_rows))
    eval_dataset = datasets_mod.Dataset.from_list(_prepare_features(val_rows)) if val_rows else None

    logger = SafeWandbLogger(
        project=config.tracking.project,
        entity=config.tracking.entity,
        run_name=config.experiment.name,
        mode=config.tracking.mode,
        enabled=config.tracking.provider == "wandb",
        metadata={
            "git_sha": summary["git_sha"],
            "config_sha256": config.config_sha256,
            "manifest_sha256": train_manifest.get("manifest_sha256"),
            "model_name": config.model.name,
            "experiment_name": config.experiment.name,
            "grounding_format": config.dataset.grounding_format,
            "training_mode": config.training.mode,
            "seed": config.training.seed,
        },
    )

    # Always set report_to="none" so HF cannot bypass SafeWandbLogger privacy guardrails.
    sft_args = trl.SFTConfig(
        output_dir=str(out_path),
        num_train_epochs=config.training.num_train_epochs,
        max_steps=config.training.max_steps,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        warmup_ratio=config.training.warmup_ratio,
        lr_scheduler_type=config.training.lr_scheduler_type,
        optim=config.training.optim,
        bf16=config.training.bf16,
        fp16=config.training.fp16,
        gradient_checkpointing=config.training.gradient_checkpointing,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        eval_strategy=config.training.eval_strategy if eval_dataset is not None else "no",
        eval_steps=config.training.eval_steps,
        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        load_best_model_at_end=(
            config.training.load_best_model_at_end and eval_dataset is not None
        ),
        metric_for_best_model=config.training.metric_for_best_model,
        greater_is_better=config.training.greater_is_better,
        dataloader_num_workers=config.training.dataloader_num_workers,
        seed=config.training.seed,
        max_length=config.model.max_seq_length,
        packing=config.training.packing,
        report_to="none",
    )

    callbacks: list[Any] = []
    if config.evaluation.run_greedy_val_eval and val_rows:
        evaluator = GreedyValEvalCallback(
            val_rows,
            grounding_format=config.dataset.grounding_format,
            enabled_profile_ids=config.dataset.enabled_profile_ids,
            apply_prefilter=config.evaluation.apply_prefilter,
            wandb_logger=logger,
            metric_prefix="val",
        )
        callbacks.append(
            build_hf_eval_callback(
                evaluator,
                tokenizer=tokenizer,
                chat_config=config.model.chat_template,
                max_new_tokens=config.evaluation.max_new_tokens,
            )
        )

    if (
        config.training.early_stopping_patience is not None
        and eval_dataset is not None
        and config.training.eval_strategy != "no"
    ):
        callbacks.append(
            transformers.EarlyStoppingCallback(
                early_stopping_patience=config.training.early_stopping_patience,
                early_stopping_threshold=config.training.early_stopping_threshold,
            )
        )

    trainer = trl.SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    try:
        train_result = trainer.train()
        trainer.save_model(str(out_path / "final_checkpoint"))
        tokenizer.save_pretrained(str(out_path / "final_checkpoint"))

        train_metrics: Mapping[str, Any] = getattr(train_result, "metrics", {}) or {}
        scalar_log: dict[str, int | float] = {"train/num_examples": len(train_rows)}
        if "train_loss" in train_metrics:
            scalar_log["train/loss"] = float(train_metrics["train_loss"])
        if "train_runtime" in train_metrics:
            scalar_log["train/runtime_sec"] = float(train_metrics["train_runtime"])
        if "train_samples_per_second" in train_metrics:
            scalar_log["train/samples_per_sec"] = float(train_metrics["train_samples_per_second"])
        logger.log_metrics(scalar_log, step=int(getattr(trainer.state, "global_step", 0)))

        final_summary = {
            **summary,
            "dry_run": False,
            "output_dir": str(out_path),
            "global_step": int(getattr(trainer.state, "global_step", 0)),
            "train_metrics": scalar_log,
        }
        atomic_write_json(out_path / "training_summary.json", final_summary)
        return final_summary
    finally:
        logger.finish()
