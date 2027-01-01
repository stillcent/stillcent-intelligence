"""YAML configuration loader, deep-merger, and privacy validator for SFT training."""

from __future__ import annotations

import copy
import importlib
import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from stillcent_sms.provenance import object_sha256

TRAINING_CONFIG_SCHEMA_VERSION = "stillcent.training-sft-config/1"

_ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "experiment",
        "model",
        "dataset",
        "training",
        "lora",
        "quantization",
        "evaluation",
        "tracking",
    }
)
_OPTIONAL_POINTER_KEYS = frozenset({"base_config", "model_config"})

_ALLOWED_SECTION_KEYS: dict[str, frozenset[str]] = {
    "experiment": frozenset({"name", "description", "visibility", "tags", "seed"}),
    "model": frozenset(
        {
            "name",
            "hf_model_id",
            "revision",
            "local_dir",
            "torch_dtype",
            "attn_implementation",
            "trust_remote_code",
            "max_seq_length",
            "lora_target_modules",
            "chat_template",
            "parameter_class",
            "memory_class",
            "gated",
            "gguf",
        }
    ),
    "gguf": frozenset({"repo_id", "filename_prefix", "quant_sweep", "extra_files"}),
    "chat_template": frozenset(
        {
            "enable_thinking",
            "add_generation_prompt",
            "extra_kwargs",
            "assistant_prefix",
            "eos_token",
            "pad_token",
            "append_eos_to_target",
        }
    ),
    "dataset": frozenset(
        {
            "export_dir",
            "grounding_format",
            "train_split",
            "val_split",
            "verify_manifest_sha256",
            "verify_split_isolation",
            "advisory_evidence_dropout_prob",
            "advisory_evidence_dropout_seed",
            "max_train_samples",
            "max_val_samples",
            "enabled_profile_ids",
        }
    ),
    "training": frozenset(
        {
            "mode",
            "output_dir",
            "num_train_epochs",
            "max_steps",
            "per_device_train_batch_size",
            "per_device_eval_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "weight_decay",
            "warmup_ratio",
            "lr_scheduler_type",
            "optim",
            "bf16",
            "fp16",
            "gradient_checkpointing",
            "max_grad_norm",
            "completion_only_loss",
            "packing",
            "logging_steps",
            "eval_strategy",
            "eval_steps",
            "save_strategy",
            "save_steps",
            "save_total_limit",
            "load_best_model_at_end",
            "metric_for_best_model",
            "greater_is_better",
            "early_stopping_patience",
            "early_stopping_threshold",
            "dataloader_num_workers",
            "seed",
        }
    ),
    "lora": frozenset(
        {
            "r",
            "alpha",
            "dropout",
            "bias",
            "target_modules",
            "modules_to_save",
        }
    ),
    "quantization": frozenset(
        {
            "load_in_4bit",
            "bnb_4bit_quant_type",
            "bnb_4bit_use_double_quant",
            "bnb_4bit_compute_dtype",
        }
    ),
    "evaluation": frozenset(
        {
            "run_greedy_val_eval",
            "max_new_tokens",
            "apply_prefilter",
            "eval_on_start",
        }
    ),
    "tracking": frozenset(
        {
            "provider",
            "project",
            "entity",
            "mode",
            "log_model",
            "log_tables",
            "log_predictions",
            "log_dataset_artifacts",
        }
    ),
}

_PRIVATE_PATH_PATTERNS = (
    re.compile(r"(?:^|[/\\])PRIVATE_DATA(?:[/\\]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])all_sms\.(?:json|csv)$", re.IGNORECASE),
    re.compile(r"(?:^|[/\\])sms\.db$", re.IGNORECASE),
    re.compile(r"^/(?:home|Users|mnt)/"),
    re.compile(r"^[A-Za-z]:[/\\]"),
    re.compile(r"^~(?:[/\\]|$)"),
)

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")


class TrainingConfigError(ValueError):
    """Aggregate-safe training configuration or privacy validation failure."""


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
            continue
        if not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                token = "".join(buf).strip()
                if token:
                    items.append(token)
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_colon_split(text: str) -> int:
    in_single = False
    in_double = False
    escaped = False
    depth = 0
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == ":" and depth == 0:
                if idx + 1 == len(text) or text[idx + 1].isspace():
                    return idx
    return -1


def _parse_scalar(raw: str) -> Any:
    value = raw.strip()
    if value == "" or value in {"null", "Null", "NULL", "~"}:
        return None
    if value in {"true", "True", "TRUE"}:
        return True
    if value in {"false", "False", "FALSE"}:
        return False
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise TrainingConfigError(f"invalid double-quoted YAML string: {value!r}") from exc
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_flow_items(inner)]
    if value.startswith("{") and value.endswith("}"):
        inner = value[1:-1].strip()
        if not inner:
            return {}
        mapping: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            colon = _find_colon_split(item)
            if colon == -1:
                raise TrainingConfigError(f"invalid inline YAML mapping entry: {item!r}")
            k = str(_parse_scalar(item[:colon].strip()))
            v = _parse_scalar(item[colon + 1 :].strip())
            mapping[k] = v
        return mapping
    if _INT_RE.match(value):
        return int(value)
    if _FLOAT_RE.match(value) and ("." in value or "e" in value or "E" in value):
        return float(value)
    return value


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Pure-Python YAML subset parser for CI environments without PyYAML."""

    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        stripped = cleaned.strip()
        if not stripped or stripped in {"---", "..."}:
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise TrainingConfigError("YAML indentation must use spaces, not tabs")
        tokens.append((indent, stripped))

    if not tokens:
        return {}

    def _parse_block(index: int, expected_indent: int) -> tuple[Any, int]:
        if index >= len(tokens):
            return {}, index
        indent, content = tokens[index]
        if indent < expected_indent:
            return {}, index
        if content == "-" or content.startswith("- "):
            return _parse_sequence(index, indent)
        return _parse_mapping(index, indent)

    def _parse_sequence(index: int, seq_indent: int) -> tuple[list[Any], int]:
        result: list[Any] = []
        while index < len(tokens):
            indent, content = tokens[index]
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise TrainingConfigError(f"unexpected indentation in YAML sequence: {content!r}")
            if not (content == "-" or content.startswith("- ")):
                break
            rest = content[1:].strip()
            index += 1
            if not rest:
                if index < len(tokens) and tokens[index][0] > seq_indent:
                    item, index = _parse_block(index, tokens[index][0])
                    result.append(item)
                else:
                    result.append(None)
                continue
            colon = _find_colon_split(rest)
            if colon != -1 and not rest.startswith(("{", "[", '"', "'")):
                item_map: dict[str, Any] = {}
                key = str(_parse_scalar(rest[:colon].strip()))
                val_str = rest[colon + 1 :].strip()
                if val_str:
                    item_map[key] = _parse_scalar(val_str)
                elif index < len(tokens) and tokens[index][0] > seq_indent:
                    nested, index = _parse_block(index, tokens[index][0])
                    item_map[key] = nested
                else:
                    item_map[key] = None
                if index < len(tokens) and tokens[index][0] > seq_indent:
                    extra, index = _parse_mapping(index, tokens[index][0])
                    item_map.update(extra)
                result.append(item_map)
            else:
                result.append(_parse_scalar(rest))
        return result, index

    def _parse_mapping(index: int, map_indent: int) -> tuple[dict[str, Any], int]:
        result: dict[str, Any] = {}
        while index < len(tokens):
            indent, content = tokens[index]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise TrainingConfigError(f"unexpected indentation in YAML mapping: {content!r}")
            if content == "-" or content.startswith("- "):
                break
            colon = _find_colon_split(content)
            if colon == -1:
                raise TrainingConfigError(f"expected YAML 'key: value' mapping entry: {content!r}")
            key = str(_parse_scalar(content[:colon].strip()))
            if key in result:
                raise TrainingConfigError(f"duplicate YAML key: {key!r}")
            val_str = content[colon + 1 :].strip()
            index += 1
            if val_str:
                result[key] = _parse_scalar(val_str)
            elif index < len(tokens) and tokens[index][0] > map_indent:
                nested, index = _parse_block(index, tokens[index][0])
                result[key] = nested
            else:
                result[key] = None
        return result, index

    parsed, next_idx = _parse_block(0, tokens[0][0])
    if next_idx != len(tokens):
        raise TrainingConfigError("trailing unparsed YAML content")
    if not isinstance(parsed, dict):
        raise TrainingConfigError("top-level YAML document must be a mapping")
    return parsed


def parse_yaml_text(text: str) -> dict[str, Any]:
    """Parse a YAML mapping using PyYAML when installed, else pure-Python fallback."""

    try:
        yaml_mod = importlib.import_module("yaml")
    except ImportError:
        return _parse_simple_yaml(text)

    try:
        loaded = yaml_mod.safe_load(text)
    except Exception as exc:
        raise TrainingConfigError(f"failed to parse YAML: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise TrainingConfigError("top-level YAML document must be a mapping")
    return loaded


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Read and parse a UTF-8 YAML mapping file."""

    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"training config file not found: {resolved}")
    return parse_yaml_text(resolved.read_text(encoding="utf-8"))


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge two config mappings without mutating inputs."""

    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _reject_unknown_keys(
    mapping: Mapping[str, Any], allowed: frozenset[str], context: str
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise TrainingConfigError(f"unknown keys in {context}: {', '.join(unknown)}")


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainingConfigError(f"{context} must be a mapping")
    return value


def _require_bool(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise TrainingConfigError(f"{context} must be a boolean")
    return value


def _require_int(value: Any, context: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrainingConfigError(f"{context} must be an integer")
    if min_value is not None and value < min_value:
        raise TrainingConfigError(f"{context} must be >= {min_value}")
    return value


def _require_float(
    value: Any,
    context: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
    strictly_less_than: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrainingConfigError(f"{context} must be a number")
    fval = float(value)
    if strictly_positive and fval <= 0.0:
        raise TrainingConfigError(f"{context} must be > 0")
    if min_value is not None and fval < min_value:
        raise TrainingConfigError(f"{context} must be >= {min_value}")
    if max_value is not None and fval > max_value:
        raise TrainingConfigError(f"{context} must be <= {max_value}")
    if strictly_less_than is not None and fval >= strictly_less_than:
        raise TrainingConfigError(f"{context} must be < {strictly_less_than}")
    return fval


def _require_str(value: Any, context: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TrainingConfigError(f"{context} must be a string")
    if not allow_empty and not value.strip():
        raise TrainingConfigError(f"{context} must be a nonempty string")
    return value


def _optional_str(value: Any, context: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, context, allow_empty=False)


def _require_str_list(value: Any, context: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise TrainingConfigError(f"{context} must be a list of strings")
    items: list[str] = []
    for item in value:
        items.append(_require_str(item, f"{context}[]"))
    return tuple(items)


def _is_private_path(path_value: str) -> bool:
    return any(pattern.search(path_value) for pattern in _PRIVATE_PATH_PATTERNS)


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    name: str = "default_sft"
    description: str = ""
    visibility: str = "private"
    tags: tuple[str, ...] = ()
    seed: int = 42


@dataclass(frozen=True, slots=True)
class ChatTemplateConfig:
    enable_thinking: bool | None = None
    add_generation_prompt: bool = True
    extra_kwargs: dict[str, Any] = field(default_factory=dict)
    assistant_prefix: str | None = None
    eos_token: str | None = None
    pad_token: str | None = None
    append_eos_to_target: bool = True


@dataclass(frozen=True, slots=True)
class GgufModelConfig:
    repo_id: str | None = None
    filename_prefix: str | None = None
    quant_sweep: tuple[str, ...] = ()
    extra_files: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    hf_model_id: str
    revision: str | None = None
    local_dir: str | None = None
    torch_dtype: str = "bfloat16"
    attn_implementation: str | None = "sdpa"
    trust_remote_code: bool = False
    max_seq_length: int = 2048
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    chat_template: ChatTemplateConfig = field(default_factory=ChatTemplateConfig)
    parameter_class: str | None = None
    memory_class: str | None = None
    gated: bool = False
    gguf: GgufModelConfig | None = None


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    export_dir: str | None = None
    grounding_format: str = "format_b"
    train_split: str = "train"
    val_split: str = "val"
    verify_manifest_sha256: bool = True
    verify_split_isolation: bool = True
    advisory_evidence_dropout_prob: float = 0.0
    advisory_evidence_dropout_seed: int = 42
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india")


@dataclass(frozen=True, slots=True)
class TrainingHyperparamsConfig:
    mode: str = "lora"
    output_dir: str = "TRAINING_ARTIFACTS/runs/default"
    num_train_epochs: float = 3.0
    max_steps: int = -1
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_torch"
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0
    completion_only_loss: bool = True
    packing: bool = False
    logging_steps: int = 10
    eval_strategy: str = "epoch"
    eval_steps: int | None = None
    save_strategy: str = "epoch"
    save_steps: int | None = None
    save_total_limit: int = 2
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "val/exact_match/resolved_span_exact_match"
    greater_is_better: bool = True
    early_stopping_patience: int | None = 3
    early_stopping_threshold: float = 0.0
    dataloader_num_workers: int = 0
    seed: int = 42


@dataclass(frozen=True, slots=True)
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"
    target_modules: tuple[str, ...] | None = None
    modules_to_save: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class QuantizationConfig:
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    run_greedy_val_eval: bool = True
    max_new_tokens: int = 512
    apply_prefilter: bool = False
    eval_on_start: bool = False


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    provider: str = "wandb"
    project: str = "stillcent-sft"
    entity: str | None = None
    mode: str = "offline"
    log_model: bool = False
    log_tables: bool = False
    log_predictions: bool = False
    log_dataset_artifacts: bool = False


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    schema_version: str
    experiment: ExperimentConfig
    model: ModelConfig
    dataset: DatasetConfig
    training: TrainingHyperparamsConfig
    lora: LoraConfig
    quantization: QuantizationConfig
    evaluation: EvaluationConfig
    tracking: TrackingConfig

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        # Convert tuples to lists for canonical JSON serialization
        def _normalize(obj: Any) -> Any:
            if isinstance(obj, tuple):
                return [_normalize(x) for x in obj]
            if isinstance(obj, list):
                return [_normalize(x) for x in obj]
            if isinstance(obj, dict):
                return {k: _normalize(v) for k, v in obj.items()}
            return obj

        return _normalize(raw)

    @property
    def config_sha256(self) -> str:
        return object_sha256(self.to_dict())

    def resolved_lora_target_modules(self) -> tuple[str, ...]:
        if self.lora.target_modules is not None:
            return self.lora.target_modules
        return self.model.lora_target_modules


def validate_training_config(
    raw: Mapping[str, Any],
    *,
    allow_runtime_private_paths: bool = False,
) -> TrainingConfig:
    """Strictly validate a merged training config dict and enforce privacy guardrails."""

    if not isinstance(raw, Mapping):
        raise TrainingConfigError("training config must be a mapping")

    filtered = {k: v for k, v in raw.items() if k not in _OPTIONAL_POINTER_KEYS}
    _reject_unknown_keys(filtered, _ALLOWED_TOP_LEVEL_KEYS, "root")

    schema_version = _require_str(
        filtered.get("schema_version", TRAINING_CONFIG_SCHEMA_VERSION), "schema_version"
    )
    if schema_version != TRAINING_CONFIG_SCHEMA_VERSION:
        raise TrainingConfigError(
            f"unsupported schema_version {schema_version!r}; "
            f"expected {TRAINING_CONFIG_SCHEMA_VERSION!r}"
        )

    # 1. Experiment
    exp_raw = _require_mapping(filtered.get("experiment", {}), "experiment")
    _reject_unknown_keys(exp_raw, _ALLOWED_SECTION_KEYS["experiment"], "experiment")
    visibility = _require_str(exp_raw.get("visibility", "private"), "experiment.visibility")
    if visibility not in {"private", "public"}:
        raise TrainingConfigError("experiment.visibility must be 'private' or 'public'")
    experiment = ExperimentConfig(
        name=_require_str(exp_raw.get("name", "default_sft"), "experiment.name"),
        description=_require_str(
            exp_raw.get("description", ""), "experiment.description", allow_empty=True
        ),
        visibility=visibility,
        tags=_require_str_list(exp_raw.get("tags", []), "experiment.tags"),
        seed=_require_int(exp_raw.get("seed", 42), "experiment.seed", min_value=0),
    )

    # 2. Model
    model_raw = _require_mapping(filtered.get("model"), "model")
    _reject_unknown_keys(model_raw, _ALLOWED_SECTION_KEYS["model"], "model")
    torch_dtype = _require_str(model_raw.get("torch_dtype", "bfloat16"), "model.torch_dtype")
    if torch_dtype not in {"bfloat16", "float16", "float32", "auto"}:
        raise TrainingConfigError("model.torch_dtype must be bfloat16, float16, float32, or auto")
    ct_raw = _require_mapping(model_raw.get("chat_template", {}), "model.chat_template")
    _reject_unknown_keys(ct_raw, _ALLOWED_SECTION_KEYS["chat_template"], "model.chat_template")
    enable_thinking = ct_raw.get("enable_thinking", None)
    if enable_thinking is not None:
        enable_thinking = _require_bool(enable_thinking, "model.chat_template.enable_thinking")
    extra_kwargs_raw = ct_raw.get("extra_kwargs", {})
    if not isinstance(extra_kwargs_raw, Mapping):
        raise TrainingConfigError("model.chat_template.extra_kwargs must be a mapping")
    chat_template = ChatTemplateConfig(
        enable_thinking=enable_thinking,
        add_generation_prompt=_require_bool(
            ct_raw.get("add_generation_prompt", True),
            "model.chat_template.add_generation_prompt",
        ),
        extra_kwargs=copy.deepcopy(dict(extra_kwargs_raw)),
        assistant_prefix=_optional_str(
            ct_raw.get("assistant_prefix", None), "model.chat_template.assistant_prefix"
        ),
        eos_token=_optional_str(ct_raw.get("eos_token", None), "model.chat_template.eos_token"),
        pad_token=_optional_str(ct_raw.get("pad_token", None), "model.chat_template.pad_token"),
        append_eos_to_target=_require_bool(
            ct_raw.get("append_eos_to_target", True),
            "model.chat_template.append_eos_to_target",
        ),
    )
    lora_targets_default = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    gguf_raw = model_raw.get("gguf", None)
    gguf_cfg: GgufModelConfig | None = None
    if gguf_raw is not None:
        gguf_map = _require_mapping(gguf_raw, "model.gguf")
        _reject_unknown_keys(gguf_map, _ALLOWED_SECTION_KEYS["gguf"], "model.gguf")
        gguf_cfg = GgufModelConfig(
            repo_id=_optional_str(gguf_map.get("repo_id", None), "model.gguf.repo_id"),
            filename_prefix=_optional_str(
                gguf_map.get("filename_prefix", None), "model.gguf.filename_prefix"
            ),
            quant_sweep=_require_str_list(
                gguf_map.get("quant_sweep", []), "model.gguf.quant_sweep"
            ),
            extra_files=_require_str_list(
                gguf_map.get("extra_files", []), "model.gguf.extra_files"
            ),
        )
    model = ModelConfig(
        name=_require_str(model_raw.get("name"), "model.name"),
        hf_model_id=_require_str(model_raw.get("hf_model_id"), "model.hf_model_id"),
        revision=_optional_str(model_raw.get("revision", None), "model.revision"),
        local_dir=_optional_str(model_raw.get("local_dir", None), "model.local_dir"),
        torch_dtype=torch_dtype,
        attn_implementation=_optional_str(
            model_raw.get("attn_implementation", "sdpa"), "model.attn_implementation"
        ),
        trust_remote_code=_require_bool(
            model_raw.get("trust_remote_code", False), "model.trust_remote_code"
        ),
        max_seq_length=_require_int(
            model_raw.get("max_seq_length", 2048), "model.max_seq_length", min_value=64
        ),
        lora_target_modules=_require_str_list(
            model_raw.get("lora_target_modules", lora_targets_default),
            "model.lora_target_modules",
        ),
        chat_template=chat_template,
        parameter_class=_optional_str(
            model_raw.get("parameter_class", None), "model.parameter_class"
        ),
        memory_class=_optional_str(model_raw.get("memory_class", None), "model.memory_class"),
        gated=_require_bool(model_raw.get("gated", False), "model.gated"),
        gguf=gguf_cfg,
    )

    # 3. Dataset
    ds_raw = _require_mapping(filtered.get("dataset", {}), "dataset")
    _reject_unknown_keys(ds_raw, _ALLOWED_SECTION_KEYS["dataset"], "dataset")
    grounding_format = _require_str(
        ds_raw.get("grounding_format", "format_b"), "dataset.grounding_format"
    )
    if grounding_format not in {"format_a", "format_b"}:
        raise TrainingConfigError("dataset.grounding_format must be 'format_a' or 'format_b'")
    verify_manifest_sha256 = _require_bool(
        ds_raw.get("verify_manifest_sha256", True), "dataset.verify_manifest_sha256"
    )
    if not verify_manifest_sha256:
        raise TrainingConfigError(
            "privacy/integrity guardrail: dataset.verify_manifest_sha256 must be true"
        )
    verify_split_isolation = _require_bool(
        ds_raw.get("verify_split_isolation", True), "dataset.verify_split_isolation"
    )
    if not verify_split_isolation:
        raise TrainingConfigError(
            "privacy/integrity guardrail: dataset.verify_split_isolation must be true"
        )
    max_train = ds_raw.get("max_train_samples", None)
    if max_train is not None:
        max_train = _require_int(max_train, "dataset.max_train_samples", min_value=1)
    max_val = ds_raw.get("max_val_samples", None)
    if max_val is not None:
        max_val = _require_int(max_val, "dataset.max_val_samples", min_value=1)
    dataset = DatasetConfig(
        export_dir=_optional_str(ds_raw.get("export_dir", None), "dataset.export_dir"),
        grounding_format=grounding_format,
        train_split=_require_str(ds_raw.get("train_split", "train"), "dataset.train_split"),
        val_split=_require_str(ds_raw.get("val_split", "val"), "dataset.val_split"),
        verify_manifest_sha256=verify_manifest_sha256,
        verify_split_isolation=verify_split_isolation,
        advisory_evidence_dropout_prob=_require_float(
            ds_raw.get("advisory_evidence_dropout_prob", 0.0),
            "dataset.advisory_evidence_dropout_prob",
            min_value=0.0,
            max_value=1.0,
        ),
        advisory_evidence_dropout_seed=_require_int(
            ds_raw.get("advisory_evidence_dropout_seed", 42),
            "dataset.advisory_evidence_dropout_seed",
            min_value=0,
        ),
        max_train_samples=max_train,
        max_val_samples=max_val,
        enabled_profile_ids=_require_str_list(
            ds_raw.get("enabled_profile_ids", ["core-en", "india"]),
            "dataset.enabled_profile_ids",
        ),
    )

    # 4. Training hyperparameters
    tr_raw = _require_mapping(filtered.get("training", {}), "training")
    _reject_unknown_keys(tr_raw, _ALLOWED_SECTION_KEYS["training"], "training")
    mode = _require_str(tr_raw.get("mode", "lora"), "training.mode")
    if mode not in {"lora", "full_ft", "qlora"}:
        raise TrainingConfigError("training.mode must be 'lora', 'full_ft', or 'qlora'")
    bf16 = _require_bool(tr_raw.get("bf16", True), "training.bf16")
    fp16 = _require_bool(tr_raw.get("fp16", False), "training.fp16")
    if bf16 and fp16:
        raise TrainingConfigError("training.bf16 and training.fp16 cannot both be true")
    eval_strategy = _require_str(tr_raw.get("eval_strategy", "epoch"), "training.eval_strategy")
    if eval_strategy not in {"steps", "epoch", "no"}:
        raise TrainingConfigError("training.eval_strategy must be 'steps', 'epoch', or 'no'")
    save_strategy = _require_str(tr_raw.get("save_strategy", "epoch"), "training.save_strategy")
    if save_strategy not in {"steps", "epoch", "no"}:
        raise TrainingConfigError("training.save_strategy must be 'steps', 'epoch', or 'no'")
    eval_steps = tr_raw.get("eval_steps", None)
    if eval_steps is not None:
        eval_steps = _require_int(eval_steps, "training.eval_steps", min_value=1)
    save_steps = tr_raw.get("save_steps", None)
    if save_steps is not None:
        save_steps = _require_int(save_steps, "training.save_steps", min_value=1)
    early_stopping_patience = tr_raw.get("early_stopping_patience", 3)
    if early_stopping_patience is not None:
        early_stopping_patience = _require_int(
            early_stopping_patience, "training.early_stopping_patience", min_value=1
        )
    training = TrainingHyperparamsConfig(
        mode=mode,
        output_dir=_require_str(
            tr_raw.get("output_dir", "TRAINING_ARTIFACTS/runs/default"), "training.output_dir"
        ),
        num_train_epochs=_require_float(
            tr_raw.get("num_train_epochs", 3.0),
            "training.num_train_epochs",
            strictly_positive=True,
        ),
        max_steps=_require_int(tr_raw.get("max_steps", -1), "training.max_steps", min_value=-1),
        per_device_train_batch_size=_require_int(
            tr_raw.get("per_device_train_batch_size", 2),
            "training.per_device_train_batch_size",
            min_value=1,
        ),
        per_device_eval_batch_size=_require_int(
            tr_raw.get("per_device_eval_batch_size", 4),
            "training.per_device_eval_batch_size",
            min_value=1,
        ),
        gradient_accumulation_steps=_require_int(
            tr_raw.get("gradient_accumulation_steps", 8),
            "training.gradient_accumulation_steps",
            min_value=1,
        ),
        learning_rate=_require_float(
            tr_raw.get("learning_rate", 2.0e-4), "training.learning_rate", strictly_positive=True
        ),
        weight_decay=_require_float(
            tr_raw.get("weight_decay", 0.01), "training.weight_decay", min_value=0.0
        ),
        warmup_ratio=_require_float(
            tr_raw.get("warmup_ratio", 0.05),
            "training.warmup_ratio",
            min_value=0.0,
            max_value=1.0,
        ),
        lr_scheduler_type=_require_str(
            tr_raw.get("lr_scheduler_type", "cosine"), "training.lr_scheduler_type"
        ),
        optim=_require_str(tr_raw.get("optim", "adamw_torch"), "training.optim"),
        bf16=bf16,
        fp16=fp16,
        gradient_checkpointing=_require_bool(
            tr_raw.get("gradient_checkpointing", True), "training.gradient_checkpointing"
        ),
        max_grad_norm=_require_float(
            tr_raw.get("max_grad_norm", 1.0), "training.max_grad_norm", min_value=0.0
        ),
        completion_only_loss=_require_bool(
            tr_raw.get("completion_only_loss", True), "training.completion_only_loss"
        ),
        packing=_require_bool(tr_raw.get("packing", False), "training.packing"),
        logging_steps=_require_int(
            tr_raw.get("logging_steps", 10), "training.logging_steps", min_value=1
        ),
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=_require_int(
            tr_raw.get("save_total_limit", 2), "training.save_total_limit", min_value=1
        ),
        load_best_model_at_end=_require_bool(
            tr_raw.get("load_best_model_at_end", True), "training.load_best_model_at_end"
        ),
        metric_for_best_model=_require_str(
            tr_raw.get("metric_for_best_model", "val/exact_match/resolved_span_exact_match"),
            "training.metric_for_best_model",
        ),
        greater_is_better=_require_bool(
            tr_raw.get("greater_is_better", True), "training.greater_is_better"
        ),
        early_stopping_patience=early_stopping_patience,
        early_stopping_threshold=_require_float(
            tr_raw.get("early_stopping_threshold", 0.0),
            "training.early_stopping_threshold",
            min_value=0.0,
        ),
        dataloader_num_workers=_require_int(
            tr_raw.get("dataloader_num_workers", 0),
            "training.dataloader_num_workers",
            min_value=0,
        ),
        seed=_require_int(tr_raw.get("seed", experiment.seed), "training.seed", min_value=0),
    )

    # 5. LoRA
    lora_raw = _require_mapping(filtered.get("lora", {}), "lora")
    _reject_unknown_keys(lora_raw, _ALLOWED_SECTION_KEYS["lora"], "lora")
    lora_bias = _require_str(lora_raw.get("bias", "none"), "lora.bias")
    if lora_bias not in {"none", "all", "lora_only"}:
        raise TrainingConfigError("lora.bias must be 'none', 'all', or 'lora_only'")
    lora_targets_raw = lora_raw.get("target_modules", None)
    lora_targets = (
        None
        if lora_targets_raw is None
        else _require_str_list(lora_targets_raw, "lora.target_modules")
    )
    lora = LoraConfig(
        r=_require_int(lora_raw.get("r", 16), "lora.r", min_value=1),
        alpha=_require_int(lora_raw.get("alpha", 32), "lora.alpha", min_value=1),
        dropout=_require_float(
            lora_raw.get("dropout", 0.05),
            "lora.dropout",
            min_value=0.0,
            strictly_less_than=1.0,
        ),
        bias=lora_bias,
        target_modules=lora_targets,
        modules_to_save=_require_str_list(
            lora_raw.get("modules_to_save", []), "lora.modules_to_save"
        ),
    )

    # 6. Quantization
    quant_raw = _require_mapping(filtered.get("quantization", {}), "quantization")
    _reject_unknown_keys(quant_raw, _ALLOWED_SECTION_KEYS["quantization"], "quantization")
    quant_type = _require_str(
        quant_raw.get("bnb_4bit_quant_type", "nf4"), "quantization.bnb_4bit_quant_type"
    )
    if quant_type not in {"nf4", "fp4"}:
        raise TrainingConfigError("quantization.bnb_4bit_quant_type must be 'nf4' or 'fp4'")
    compute_dtype = _require_str(
        quant_raw.get("bnb_4bit_compute_dtype", "bfloat16"),
        "quantization.bnb_4bit_compute_dtype",
    )
    if compute_dtype not in {"bfloat16", "float16", "float32"}:
        raise TrainingConfigError(
            "quantization.bnb_4bit_compute_dtype must be bfloat16, float16, or float32"
        )
    quantization = QuantizationConfig(
        load_in_4bit=_require_bool(
            quant_raw.get("load_in_4bit", mode == "qlora"), "quantization.load_in_4bit"
        ),
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=_require_bool(
            quant_raw.get("bnb_4bit_use_double_quant", True),
            "quantization.bnb_4bit_use_double_quant",
        ),
        bnb_4bit_compute_dtype=compute_dtype,
    )

    # 7. Evaluation
    eval_raw = _require_mapping(filtered.get("evaluation", {}), "evaluation")
    _reject_unknown_keys(eval_raw, _ALLOWED_SECTION_KEYS["evaluation"], "evaluation")
    evaluation = EvaluationConfig(
        run_greedy_val_eval=_require_bool(
            eval_raw.get("run_greedy_val_eval", True), "evaluation.run_greedy_val_eval"
        ),
        max_new_tokens=_require_int(
            eval_raw.get("max_new_tokens", 512), "evaluation.max_new_tokens", min_value=1
        ),
        apply_prefilter=_require_bool(
            eval_raw.get("apply_prefilter", False), "evaluation.apply_prefilter"
        ),
        eval_on_start=_require_bool(
            eval_raw.get("eval_on_start", False), "evaluation.eval_on_start"
        ),
    )

    # 8. Tracking & strict privacy guardrails
    trk_raw = _require_mapping(filtered.get("tracking", {}), "tracking")
    _reject_unknown_keys(trk_raw, _ALLOWED_SECTION_KEYS["tracking"], "tracking")
    provider = _require_str(trk_raw.get("provider", "wandb"), "tracking.provider")
    if provider not in {"wandb", "none"}:
        raise TrainingConfigError("tracking.provider must be 'wandb' or 'none'")
    trk_mode = _require_str(trk_raw.get("mode", "offline"), "tracking.mode")
    if trk_mode not in {"offline", "online", "disabled"}:
        raise TrainingConfigError("tracking.mode must be 'offline', 'online', or 'disabled'")

    log_model = _require_bool(trk_raw.get("log_model", False), "tracking.log_model")
    log_tables = _require_bool(trk_raw.get("log_tables", False), "tracking.log_tables")
    log_predictions = _require_bool(
        trk_raw.get("log_predictions", False), "tracking.log_predictions"
    )
    log_dataset_artifacts = _require_bool(
        trk_raw.get("log_dataset_artifacts", False), "tracking.log_dataset_artifacts"
    )
    if log_model:
        raise TrainingConfigError("privacy guardrail: tracking.log_model=true is forbidden")
    if log_tables:
        raise TrainingConfigError("privacy guardrail: tracking.log_tables=true is forbidden")
    if log_predictions:
        raise TrainingConfigError("privacy guardrail: tracking.log_predictions=true is forbidden")
    if log_dataset_artifacts:
        raise TrainingConfigError(
            "privacy guardrail: tracking.log_dataset_artifacts=true is forbidden"
        )

    tracking = TrackingConfig(
        provider=provider,
        project=_require_str(trk_raw.get("project", "stillcent-sft"), "tracking.project"),
        entity=_optional_str(trk_raw.get("entity", None), "tracking.entity"),
        mode=trk_mode,
        log_model=log_model,
        log_tables=log_tables,
        log_predictions=log_predictions,
        log_dataset_artifacts=log_dataset_artifacts,
    )

    # Public experiment path guardrail (enforced on YAML-sourced configs)
    if experiment.visibility == "public" and not allow_runtime_private_paths:
        for field_name, path_val in (
            ("dataset.export_dir", dataset.export_dir),
            ("training.output_dir", training.output_dir),
            ("model.local_dir", model.local_dir),
        ):
            if path_val is not None and _is_private_path(path_val):
                raise TrainingConfigError(
                    f"privacy guardrail: public experiment cannot reference private path in {field_name}"
                )

    return TrainingConfig(
        schema_version=schema_version,
        experiment=experiment,
        model=model,
        dataset=dataset,
        training=training,
        lora=lora,
        quantization=quantization,
        evaluation=evaluation,
        tracking=tracking,
    )


def _resolve_config_ref(ref: str, *, repo_root: Path | None, relative_to: Path) -> Path:
    candidate = Path(ref)
    if candidate.is_absolute():
        return candidate
    if repo_root is not None and (repo_root / candidate).is_file():
        return repo_root / candidate
    return relative_to.parent / candidate


def load_training_config(
    base_path: Path | None = None,
    *,
    model_path: Path | None = None,
    experiment_path: Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    repo_root: Path | None = None,
    allow_runtime_private_paths: bool = False,
) -> TrainingConfig:
    """Load and deep-merge base + model + experiment YAML configs and validate strictly."""

    exp_raw: dict[str, Any] = {}
    if experiment_path is not None:
        exp_raw = load_yaml_file(Path(experiment_path))
        if base_path is None and isinstance(exp_raw.get("base_config"), str):
            base_path = _resolve_config_ref(
                exp_raw["base_config"], repo_root=repo_root, relative_to=Path(experiment_path)
            )
        if model_path is None and isinstance(exp_raw.get("model_config"), str):
            model_path = _resolve_config_ref(
                exp_raw["model_config"], repo_root=repo_root, relative_to=Path(experiment_path)
            )

    merged: dict[str, Any] = {}
    if base_path is not None:
        merged = deep_merge(merged, load_yaml_file(Path(base_path)))
    if model_path is not None:
        merged = deep_merge(merged, load_yaml_file(Path(model_path)))
    if exp_raw:
        merged = deep_merge(merged, exp_raw)

    # Always validate the YAML-sourced config strictly before applying runtime CLI overrides
    # so committed visibility="public" YAMLs can never embed private/host paths.
    if allow_runtime_private_paths and overrides:
        validate_training_config(merged, allow_runtime_private_paths=False)

    if overrides:
        merged = deep_merge(merged, overrides)

    return validate_training_config(
        merged, allow_runtime_private_paths=allow_runtime_private_paths
    )
