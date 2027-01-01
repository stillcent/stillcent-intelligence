"""Model-agnostic, privacy-guarded SFT training utilities for StillCent.

All modules in this package are pure-Python CI-safe at import time: heavy ML
dependencies (`torch`, `transformers`, `peft`, `trl`, `wandb`) are imported
lazily inside runtime entry points only.
"""

from __future__ import annotations

from .config import (
    TRAINING_CONFIG_SCHEMA_VERSION,
    ChatTemplateConfig,
    DatasetConfig,
    EvaluationConfig,
    ExperimentConfig,
    GgufModelConfig,
    LoraConfig,
    ModelConfig,
    QuantizationConfig,
    TrackingConfig,
    TrainingConfig,
    TrainingConfigError,
    TrainingHyperparamsConfig,
    deep_merge,
    load_training_config,
    load_yaml_file,
    parse_yaml_text,
    validate_training_config,
)
from .dataset import (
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
from .eval_callback import (
    GreedyValEvalCallback,
    evaluate_val_predictions,
)
from .wandb_logger import (
    ALLOWED_METADATA_KEYS,
    SafeWandbLogger,
    WandbPrivacyError,
    flatten_benchmark_metrics,
    is_allowed_metric_key,
    log_benchmark_summary,
)

__all__ = [
    "ALLOWED_METADATA_KEYS",
    "ChatTemplateConfig",
    "DatasetConfig",
    "DatasetValidationError",
    "EvaluationConfig",
    "ExperimentConfig",
    "GgufModelConfig",
    "GreedyValEvalCallback",
    "IGNORE_INDEX",
    "LoraConfig",
    "ModelConfig",
    "QuantizationConfig",
    "SafeWandbLogger",
    "TRAINING_CONFIG_SCHEMA_VERSION",
    "TrackingConfig",
    "TrainingConfig",
    "TrainingConfigError",
    "TrainingHyperparamsConfig",
    "WandbPrivacyError",
    "apply_advisory_evidence_dropout",
    "deep_merge",
    "evaluate_val_predictions",
    "flatten_benchmark_metrics",
    "format_chat_example",
    "is_allowed_metric_key",
    "load_sft_split",
    "load_training_config",
    "load_yaml_file",
    "log_benchmark_summary",
    "mask_prompt_labels",
    "maybe_drop_advisory_evidence",
    "parse_yaml_text",
    "tokenize_with_completion_only_mask",
    "validate_training_config",
    "verify_export_manifest",
]
