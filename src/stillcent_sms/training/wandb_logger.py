"""Strict aggregate-only Weights & Biases logger with explicit key allowlist."""

from __future__ import annotations

import importlib
import math
import os
import re
from collections.abc import Mapping
from typing import Any

from stillcent_sms.extractor import SUPPORTED_SOURCE_CHANNELS

_TRAINING_METRIC_KEYS = frozenset(
    {
        "train/loss",
        "train/grad_norm",
        "train/learning_rate",
        "train/epoch",
        "train/step",
        "train/tokens_per_sec",
        "train/samples_per_sec",
        "train/runtime_sec",
        "train/advisory_dropout_rate",
        "train/num_examples",
        "eval/loss",
        "eval/runtime_sec",
        "eval/samples_per_sec",
        "val/loss",
    }
)

_DECISION_SUBKEYS = frozenset(
    {
        "total_rows",
        "accuracy",
        "macro_f1",
        "posted_precision",
        "posted_recall",
        "posted_f1",
        "none_fpr",
        "none_total",
        "none_false_positives",
        "hard_negative_fpr",
        "hard_negative_total",
        "hard_negative_false_positives",
        "abstain_recall",
        "abstain_support",
        "prefilter_excluded_count",
        "prefilter_false_exclusions",
        "malformed_count",
        "runtime_failure_count",
    }
)

_EXACT_MATCH_SUBKEYS = frozenset(
    {
        "strict_end_to_end_exact_match",
        "strict_posted_exact_match",
        "strict_coordinate_exact_match",
        "resolved_span_exact_match",
        "coordinate_offset_penalty",
        "strict_exact_match_count",
        "strict_posted_exact_match_count",
        "resolved_span_exact_match_count",
        "posted_gold_count",
    }
)

_PER_FIELD_SUBKEYS = frozenset(
    {
        "amount_currency_accuracy",
        "direction_accuracy",
        "account_accuracy",
        "counterparty_accuracy",
        "span_offset_error_rate",
        "span_offset_error_count",
        "span_offset_error_denominator",
    }
)

_CHANNEL_SUBKEYS = frozenset(
    {
        "count",
        "posted_gold_count",
        "decision_accuracy",
        "posted_f1",
        "strict_end_to_end_exact_match",
        "resolved_span_exact_match",
        "amount_currency_accuracy",
        "direction_accuracy",
        "account_accuracy",
        "counterparty_accuracy",
        "span_offset_error_rate",
    }
)

_EFFICIENCY_SUBKEYS = frozenset(
    {
        "gguf_size_mb",
        "tokens_per_sec",
        "ms_per_alert_mean",
        "ms_per_alert_p50",
        "ms_per_alert_p95",
        "ms_per_alert_max",
        "model_ms_per_alert_mean",
        "model_ms_per_alert_p50",
        "model_ms_per_alert_p95",
        "total_completion_tokens",
        "total_prompt_tokens",
        "total_generation_sec",
        "model_invoked_rows",
    }
)

_ALLOWED_BENCHMARK_PREFIXES = frozenset({"val", "benchmark", "test"})

ALLOWED_METADATA_KEYS = frozenset(
    {
        "git_sha",
        "config_sha256",
        "manifest_sha256",
        "gguf_sha256",
        "gguf_size_mb",
        "model_name",
        "experiment_name",
        "grounding_format",
        "training_mode",
        "seed",
    }
)

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")


class WandbPrivacyError(ValueError):
    """Raised when a caller attempts to log disallowed or potentially private W&B data."""


def is_allowed_metric_key(key: str) -> bool:
    """Return True iff `key` is explicitly allowlisted for aggregate scalar logging."""

    if not isinstance(key, str) or not key:
        return False
    if key in _TRAINING_METRIC_KEYS:
        return True

    parts = key.split("/")
    if len(parts) < 3:
        return False
    prefix, group = parts[0], parts[1]
    if prefix not in _ALLOWED_BENCHMARK_PREFIXES:
        return False

    if len(parts) == 3:
        subkey = parts[2]
        if group == "decision":
            return subkey in _DECISION_SUBKEYS
        if group == "exact_match":
            return subkey in _EXACT_MATCH_SUBKEYS
        if group == "per_field":
            return subkey in _PER_FIELD_SUBKEYS
        if group == "efficiency":
            return subkey in _EFFICIENCY_SUBKEYS
        return False

    if len(parts) == 5 and group == "per_field" and parts[2] == "by_channel":
        channel, subkey = parts[3], parts[4]
        return channel in SUPPORTED_SOURCE_CHANNELS and subkey in _CHANNEL_SUBKEYS

    return False


def _validate_scalar_value(key: str, value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WandbPrivacyError(
            f"privacy guard: metric {key!r} must be a finite int/float scalar, "
            f"got {type(value).__name__}"
        )
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise WandbPrivacyError(f"privacy guard: metric {key!r} must be finite")
    return value


def _validate_metadata_entry(key: str, value: Any) -> str | int | float:
    if key not in ALLOWED_METADATA_KEYS:
        raise WandbPrivacyError(f"privacy guard: metadata key {key!r} is not allowlisted")
    if key in {"git_sha", "config_sha256", "manifest_sha256", "gguf_sha256"}:
        if not isinstance(value, str) or not _HEX_SHA_RE.match(value):
            raise WandbPrivacyError(f"privacy guard: {key!r} must be a hex digest")
        return value
    if key in {"seed"}:
        if isinstance(value, bool) or not isinstance(value, int):
            raise WandbPrivacyError("privacy guard: seed must be an integer")
        return value
    if key == "gguf_size_mb":
        return _validate_scalar_value(key, value)
    if not isinstance(value, str) or not _SAFE_IDENT_RE.match(value):
        raise WandbPrivacyError(
            f"privacy guard: metadata {key!r} must be a short safe identifier"
        )
    return value


def flatten_benchmark_metrics(
    metrics: Mapping[str, Any],
    *,
    prefix: str = "benchmark",
    gguf_size_mb: float | None = None,
) -> dict[str, int | float]:
    """Flatten `compute_benchmark_metrics(...)` output into allowlisted scalar keys only."""

    if prefix not in _ALLOWED_BENCHMARK_PREFIXES:
        raise WandbPrivacyError(f"unsupported benchmark metric prefix: {prefix!r}")

    flat: dict[str, int | float] = {}
    group_allowlists: tuple[tuple[str, frozenset[str]], ...] = (
        ("decision", _DECISION_SUBKEYS),
        ("exact_match", _EXACT_MATCH_SUBKEYS),
        ("per_field", _PER_FIELD_SUBKEYS),
        ("efficiency", _EFFICIENCY_SUBKEYS),
    )

    for group_name, allowed_keys in group_allowlists:
        section = metrics.get(group_name)
        if not isinstance(section, Mapping):
            continue
        for subkey in sorted(allowed_keys):
            if subkey in section and section[subkey] is not None:
                metric_key = f"{prefix}/{group_name}/{subkey}"
                flat[metric_key] = _validate_scalar_value(metric_key, section[subkey])

    per_field = metrics.get("per_field")
    if isinstance(per_field, Mapping):
        by_channel = per_field.get("by_channel")
        if isinstance(by_channel, Mapping):
            for channel in sorted(by_channel):
                if channel not in SUPPORTED_SOURCE_CHANNELS:
                    continue
                ch_metrics = by_channel[channel]
                if not isinstance(ch_metrics, Mapping):
                    continue
                for subkey in sorted(_CHANNEL_SUBKEYS):
                    if subkey in ch_metrics and ch_metrics[subkey] is not None:
                        metric_key = f"{prefix}/per_field/by_channel/{channel}/{subkey}"
                        flat[metric_key] = _validate_scalar_value(metric_key, ch_metrics[subkey])

    if gguf_size_mb is not None:
        key = f"{prefix}/efficiency/gguf_size_mb"
        flat[key] = _validate_scalar_value(key, float(gguf_size_mb))

    return flat


class SafeWandbLogger:
    """Aggregate-only W&B wrapper that rejects tables, artifacts, raw text, and unknown keys."""

    def __init__(
        self,
        *,
        project: str = "stillcent-sft",
        entity: str | None = None,
        run_name: str | None = None,
        mode: str = "offline",
        enabled: bool = True,
        metadata: Mapping[str, Any] | None = None,
        wandb_module: Any | None = None,
    ) -> None:
        if mode not in {"offline", "online", "disabled"}:
            raise WandbPrivacyError(f"unsupported W&B mode: {mode!r}")

        self.project = project
        self.entity = entity
        self.run_name = run_name
        self.requested_mode = mode
        self.enabled = bool(enabled and mode != "disabled")
        self.active_mode = "disabled"
        self.recorded_events: list[dict[str, Any]] = []
        self.recorded_metadata: dict[str, str | int | float] = {}
        self._run: Any | None = None

        sanitized_meta: dict[str, str | int | float] = {}
        if metadata:
            for k, v in metadata.items():
                if v is not None:
                    sanitized_meta[k] = _validate_metadata_entry(k, v)
        self.recorded_metadata.update(sanitized_meta)

        if not self.enabled:
            return

        mod = wandb_module
        if mod is None:
            try:
                mod = importlib.import_module("wandb")
            except ImportError:
                self.active_mode = "disabled"
                return

        env_mode = os.environ.get("WANDB_MODE", "").strip().lower()
        effective_mode = env_mode if env_mode in {"offline", "online", "disabled"} else mode
        if effective_mode == "disabled":
            self.active_mode = "disabled"
            return

        self._run = mod.init(
            project=project,
            entity=entity,
            name=run_name,
            mode=effective_mode,
            config=dict(sanitized_meta),
            reinit=True,
        )
        self.active_mode = effective_mode

    def update_metadata(self, metadata: Mapping[str, Any]) -> dict[str, str | int | float]:
        """Validate and record allowlisted run metadata (hashes/IDs only)."""

        validated: dict[str, str | int | float] = {}
        for k, v in metadata.items():
            if v is None:
                continue
            validated[k] = _validate_metadata_entry(k, v)
        self.recorded_metadata.update(validated)
        if self._run is not None and validated:
            summary = getattr(self._run, "summary", None)
            if summary is not None and hasattr(summary, "update"):
                summary.update(validated)
        return validated

    def log_metrics(
        self, metrics: Mapping[str, Any], *, step: int | None = None
    ) -> dict[str, int | float]:
        """Strictly validate every key/value against the scalar allowlist before logging."""

        if not isinstance(metrics, Mapping):
            raise WandbPrivacyError("privacy guard: metrics payload must be a mapping")
        sanitized: dict[str, int | float] = {}
        for key, value in metrics.items():
            if not is_allowed_metric_key(key):
                raise WandbPrivacyError(
                    f"privacy guard: metric key {key!r} is not in the aggregate allowlist"
                )
            sanitized[key] = _validate_scalar_value(key, value)

        event = {"step": step, "metrics": dict(sanitized)}
        self.recorded_events.append(event)

        if self._run is not None and sanitized:
            if step is not None:
                self._run.log(sanitized, step=step)
            else:
                self._run.log(sanitized)
        return sanitized

    def log_table(self, *args: Any, **kwargs: Any) -> None:
        raise WandbPrivacyError("privacy guard: wandb.Table logging is strictly forbidden")

    def log_artifact(self, *args: Any, **kwargs: Any) -> None:
        raise WandbPrivacyError("privacy guard: W&B artifact logging is strictly forbidden")

    def log_model(self, *args: Any, **kwargs: Any) -> None:
        raise WandbPrivacyError("privacy guard: W&B model weight upload is strictly forbidden")

    def finish(self) -> None:
        if self._run is not None:
            finish_fn = getattr(self._run, "finish", None)
            if callable(finish_fn):
                finish_fn()
            self._run = None


def log_benchmark_summary(
    logger: SafeWandbLogger,
    metrics: Mapping[str, Any],
    *,
    prefix: str = "benchmark",
    gguf_size_mb: float | None = None,
    git_sha: str | None = None,
    config_sha256: str | None = None,
    manifest_sha256: str | None = None,
    step: int | None = None,
) -> dict[str, int | float]:
    """Log aggregate benchmark metrics + verified SHA metadata to a `SafeWandbLogger`."""

    meta: dict[str, Any] = {}
    if git_sha is not None:
        meta["git_sha"] = git_sha
    if config_sha256 is not None:
        meta["config_sha256"] = config_sha256
    if manifest_sha256 is not None:
        meta["manifest_sha256"] = manifest_sha256
    if gguf_size_mb is not None:
        meta["gguf_size_mb"] = float(gguf_size_mb)
    if meta:
        logger.update_metadata(meta)

    flat = flatten_benchmark_metrics(metrics, prefix=prefix, gguf_size_mb=gguf_size_mb)
    return logger.log_metrics(flat, step=step)
