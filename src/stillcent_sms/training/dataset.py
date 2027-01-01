"""Dataset loading, manifest/split-isolation verification, dropout, and completion masking."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from stillcent_sms.corpus.grouping import canonical_exact_body
from stillcent_sms.provenance import file_sha256

from .config import ChatTemplateConfig

IGNORE_INDEX = -100
EXPECTED_EXPORT_CONTRACT = "stillcent.studio-colab-export/1"

_GROUNDING_FORMAT_KEYS: dict[str, tuple[str, str]] = {
    "format_a": ("messages_format_a", "target_format_a"),
    "format_a_offsets": ("messages_format_a", "target_format_a"),
    "format_b": ("messages_format_b", "target_format_b"),
    "format_b_text_only": ("messages_format_b", "target_format_b"),
}


class DatasetValidationError(ValueError):
    """Aggregate-safe dataset validation failure (never includes raw message text)."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"malformed JSON in {path.name} at line {line_no}"
            ) from exc
        if not isinstance(item, dict):
            raise DatasetValidationError(
                f"expected JSON object in {path.name} at line {line_no}"
            )
        rows.append(item)
    return rows


def _verify_jsonl_cross_split_isolation(
    split_rows_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, int]:
    """Fail-closed check for template_id and exact-body overlap across exported splits."""

    template_splits: dict[str, set[str]] = {}
    body_splits: dict[str, set[str]] = {}

    for split_name, rows in split_rows_by_name.items():
        for row in rows:
            tmpl_id = row.get("template_id")
            if isinstance(tmpl_id, str) and tmpl_id:
                template_splits.setdefault(tmpl_id, set()).add(split_name)

            extractor_input = row.get("extractor_input")
            if isinstance(extractor_input, Mapping):
                message = extractor_input.get("message")
                if isinstance(message, str) and message:
                    body_hash = hashlib.sha256(
                        canonical_exact_body(message).encode("utf-8")
                    ).hexdigest()
                    body_splits.setdefault(body_hash, set()).add(split_name)

    template_overlaps = sum(1 for splits in template_splits.values() if len(splits) > 1)
    exact_body_overlaps = sum(1 for splits in body_splits.values() if len(splits) > 1)
    return {
        "template_overlaps": template_overlaps,
        "exact_body_overlaps": exact_body_overlaps,
    }


def verify_export_manifest(
    export_dir: Path,
    *,
    required_splits: Sequence[str] = ("train", "val"),
    require_split_isolation: bool = True,
    verify_sha256: bool = True,
    store: Any | None = None,
) -> dict[str, Any]:
    """Verify `export_manifest.json` SHA-256 digests and split isolation fail-closed."""

    base = Path(export_dir).expanduser().resolve()
    manifest_path = base / "export_manifest.json"
    if not manifest_path.is_file():
        raise DatasetValidationError("export_manifest.json not found in export_dir")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError("export_manifest.json is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise DatasetValidationError("export_manifest.json must be a JSON object")

    contract = manifest.get("contract")
    if contract != EXPECTED_EXPORT_CONTRACT:
        raise DatasetValidationError(
            f"unsupported export manifest contract: {contract!r}"
        )

    manifest_sha256 = file_sha256(manifest_path)

    if require_split_isolation:
        isolation = manifest.get("split_isolation")
        if not isinstance(isolation, Mapping) or not isolation.get("ok", False):
            raise DatasetValidationError("export manifest split_isolation check is not ok")
        if int(isolation.get("template_overlaps", 1)) != 0:
            raise DatasetValidationError("export manifest reports template_overlaps > 0")
        if int(isolation.get("exact_body_overlaps", 1)) != 0:
            raise DatasetValidationError("export manifest reports exact_body_overlaps > 0")

        if store is not None:
            from stillcent_sms.studio.ingest import verify_split_isolation

            store_iso = verify_split_isolation(store)
            if not store_iso.get("ok", False):
                raise DatasetValidationError("StudioStore verify_split_isolation failed")

    splits_meta = manifest.get("splits")
    if not isinstance(splits_meta, Mapping):
        raise DatasetValidationError("export manifest is missing 'splits' mapping")

    for req_split in required_splits:
        if req_split not in splits_meta:
            raise DatasetValidationError(f"export manifest is missing required split: {req_split!r}")

    split_counts: dict[str, int] = {}
    split_sha256s: dict[str, str] = {}
    loaded_for_isolation: dict[str, list[dict[str, Any]]] = {}

    for split_name, meta in splits_meta.items():
        if not isinstance(meta, Mapping):
            raise DatasetValidationError(f"invalid metadata for split {split_name!r}")
        filename = meta.get("file")
        if not isinstance(filename, str) or not filename or "/" in filename or "\\" in filename:
            raise DatasetValidationError(f"invalid split filename in manifest for {split_name!r}")
        split_path = base / filename
        if not split_path.is_file():
            raise DatasetValidationError(f"exported split file missing: {filename}")

        actual_sha = file_sha256(split_path)
        expected_sha = meta.get("file_sha256")
        if verify_sha256:
            if not isinstance(expected_sha, str) or actual_sha != expected_sha:
                raise DatasetValidationError(
                    f"SHA-256 mismatch for split {split_name!r} ({filename})"
                )
        split_sha256s[split_name] = actual_sha

        rows = _read_jsonl(split_path)
        expected_count = meta.get("row_count")
        if isinstance(expected_count, int) and len(rows) != expected_count:
            raise DatasetValidationError(
                f"row_count mismatch for split {split_name!r}: "
                f"expected {expected_count}, found {len(rows)}"
            )
        split_counts[split_name] = len(rows)
        if require_split_isolation and split_name in {"train", "val", "test"}:
            loaded_for_isolation[split_name] = rows

    if require_split_isolation:
        cross_iso = _verify_jsonl_cross_split_isolation(loaded_for_isolation)
        if cross_iso["template_overlaps"] > 0 or cross_iso["exact_body_overlaps"] > 0:
            raise DatasetValidationError(
                "cross-split isolation failed on exported JSONL files "
                f"(template_overlaps={cross_iso['template_overlaps']}, "
                f"exact_body_overlaps={cross_iso['exact_body_overlaps']})"
            )

    return {
        "contract": contract,
        "manifest_sha256": manifest_sha256,
        "formats": list(manifest.get("formats") or []),
        "split_counts": split_counts,
        "split_sha256s": split_sha256s,
        "split_isolation_ok": True,
    }


def _should_drop_advisory(source_id: str, *, dropout_prob: float, seed: int, row_index: int) -> bool:
    if dropout_prob <= 0.0:
        return False
    if dropout_prob >= 1.0:
        return True
    digest = hashlib.sha256(f"{seed}:{source_id}:{row_index}".encode("utf-8")).digest()
    # Map first 8 bytes uniformly into [0.0, 1.0)
    unit = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return unit < dropout_prob


def apply_advisory_evidence_dropout(
    extractor_input: Mapping[str, Any], *, drop: bool
) -> dict[str, Any]:
    """Return a valid copy of `extractor_input` with `advisory_evidence` cleared if `drop=True`."""

    updated = copy.deepcopy(dict(extractor_input))
    if drop:
        updated["advisory_evidence"] = []
    return updated


def maybe_drop_advisory_evidence(
    row: Mapping[str, Any],
    *,
    dropout_prob: float,
    seed: int = 42,
    row_index: int = 0,
) -> tuple[dict[str, Any], bool]:
    """Deterministically drop `advisory_evidence` on a training row while preserving valid JSON."""

    if not 0.0 <= dropout_prob <= 1.0:
        raise DatasetValidationError("dropout_prob must be in [0.0, 1.0]")

    source_id = str(row.get("source_id") or f"row-{row_index}")
    drop = _should_drop_advisory(
        source_id, dropout_prob=dropout_prob, seed=seed, row_index=row_index
    )
    updated_row = copy.deepcopy(dict(row))
    if not drop:
        return updated_row, False

    extractor_input = updated_row.get("extractor_input")
    if isinstance(extractor_input, Mapping):
        updated_input = apply_advisory_evidence_dropout(extractor_input, drop=True)
        updated_row["extractor_input"] = updated_input
        user_json = json.dumps(updated_input, ensure_ascii=False, separators=(",", ":"))
        for msg_key in ("messages_format_a", "messages_format_b", "messages"):
            msgs = updated_row.get(msg_key)
            if isinstance(msgs, list):
                for msg in msgs:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        msg["content"] = user_json
    else:
        for msg_key in ("messages_format_a", "messages_format_b", "messages"):
            msgs = updated_row.get(msg_key)
            if isinstance(msgs, list):
                for msg in msgs:
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        parsed = json.loads(str(msg.get("content", "{}")))
                        if isinstance(parsed, dict):
                            parsed["advisory_evidence"] = []
                            msg["content"] = json.dumps(
                                parsed, ensure_ascii=False, separators=(",", ":")
                            )
    return updated_row, True


def load_sft_split(
    export_dir: Path,
    split: str,
    *,
    grounding_format: str = "format_b",
    dropout_prob: float = 0.0,
    dropout_seed: int = 42,
    max_samples: int | None = None,
    verify_manifest: bool = True,
    require_split_isolation: bool = True,
    store: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a verified `studio-export` split with normalized `messages` and optional dropout."""

    fmt_key = grounding_format.strip().casefold()
    if fmt_key not in _GROUNDING_FORMAT_KEYS:
        raise DatasetValidationError(f"unsupported grounding_format: {grounding_format!r}")
    messages_key, target_key = _GROUNDING_FORMAT_KEYS[fmt_key]

    base = Path(export_dir).expanduser().resolve()
    manifest_info: dict[str, Any] = {}
    if verify_manifest:
        manifest_info = verify_export_manifest(
            base,
            required_splits=(split,),
            require_split_isolation=require_split_isolation,
            verify_sha256=True,
            store=store,
        )

    split_path = base / f"{split}.jsonl"
    if not split_path.is_file():
        raise DatasetValidationError(f"split file not found: {split_path.name}")

    raw_rows = _read_jsonl(split_path)
    if max_samples is not None:
        raw_rows = raw_rows[:max_samples]

    prepared: list[dict[str, Any]] = []
    dropped_count = 0
    for idx, raw_row in enumerate(raw_rows):
        if messages_key not in raw_row:
            raise DatasetValidationError(
                f"row {idx} in {split_path.name} is missing {messages_key!r}"
            )
        row_out, dropped = maybe_drop_advisory_evidence(
            raw_row,
            dropout_prob=dropout_prob,
            seed=dropout_seed,
            row_index=idx,
        )
        if dropped:
            dropped_count += 1
        row_out["messages"] = row_out[messages_key]
        if target_key in row_out:
            row_out["target"] = row_out[target_key]
        prepared.append(row_out)

    manifest_info["loaded_split"] = split
    manifest_info["loaded_rows"] = len(prepared)
    manifest_info["advisory_dropout_applied"] = dropped_count
    return prepared, manifest_info


def format_chat_example(
    messages: Sequence[Mapping[str, str]],
    tokenizer: Any,
    chat_config: ChatTemplateConfig | None = None,
) -> tuple[str, str]:
    """Format `(prompt_text, target_text)` model-agnostically from chat messages + YAML config."""

    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise DatasetValidationError(
            "chat example must contain at least one prompt message and a final assistant message"
        )
    cfg = chat_config or ChatTemplateConfig()
    prompt_messages = [dict(m) for m in messages[:-1]]
    assistant_content = str(messages[-1].get("content") or "")

    template_kwargs: dict[str, Any] = copy.deepcopy(cfg.extra_kwargs)
    if cfg.enable_thinking is not None:
        template_kwargs["enable_thinking"] = cfg.enable_thinking

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn):
        try:
            prompt_text = apply_fn(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=cfg.add_generation_prompt,
                **template_kwargs,
            )
        except TypeError:
            # Fallback if a tokenizer's apply_chat_template does not accept extra kwargs
            prompt_text = apply_fn(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=cfg.add_generation_prompt,
            )
    else:
        parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in prompt_messages]
        if cfg.add_generation_prompt:
            parts.append("<|assistant|>\n")
        prompt_text = "".join(parts)

    if cfg.assistant_prefix and not prompt_text.endswith(cfg.assistant_prefix):
        prompt_text = f"{prompt_text}{cfg.assistant_prefix}"

    eos_token = cfg.eos_token if cfg.eos_token is not None else getattr(tokenizer, "eos_token", "")
    eos_str = str(eos_token or "")
    if cfg.append_eos_to_target and eos_str and not assistant_content.endswith(eos_str):
        target_text = f"{assistant_content}{eos_str}"
    else:
        target_text = assistant_content

    return str(prompt_text), target_text


def mask_prompt_labels(full_input_ids: Sequence[int], prompt_length: int) -> list[int]:
    """Return labels with `IGNORE_INDEX` (`-100`) on all prompt tokens and exact IDs on completion."""

    if prompt_length < 0 or prompt_length > len(full_input_ids):
        raise DatasetValidationError("prompt_length is out of bounds for full_input_ids")
    return [IGNORE_INDEX] * prompt_length + [int(tok) for tok in full_input_ids[prompt_length:]]


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=False)
        except TypeError:
            ids = encode_fn(text)
        return [int(x) for x in ids]
    if callable(tokenizer):
        out = tokenizer(text, add_special_tokens=False)
        return [int(x) for x in out["input_ids"]]
    raise DatasetValidationError("tokenizer must provide encode() or __call__()")


def tokenize_with_completion_only_mask(
    prompt_text: str,
    target_text: str,
    tokenizer: Any,
    *,
    max_seq_length: int,
    eos_token_id: int | None = None,
    append_eos_id_if_missing: bool = True,
) -> dict[str, Any]:
    """Tokenize prompt + target with `-100` on prompt tokens and unmasked assistant + EOS."""

    if max_seq_length <= 0:
        raise DatasetValidationError("max_seq_length must be > 0")

    prompt_ids = _encode_text(tokenizer, prompt_text)
    target_ids = _encode_text(tokenizer, target_text)

    resolved_eos = (
        eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
    )
    if (
        append_eos_id_if_missing
        and resolved_eos is not None
        and (not target_ids or target_ids[-1] != int(resolved_eos))
    ):
        target_ids = [*target_ids, int(resolved_eos)]

    if not target_ids:
        raise DatasetValidationError("tokenized assistant completion cannot be empty")

    full_ids = prompt_ids + target_ids
    prompt_len = len(prompt_ids)

    if len(full_ids) > max_seq_length:
        if len(target_ids) >= max_seq_length:
            # Keep as much completion as fits (ending with EOS if available)
            if resolved_eos is not None and max_seq_length >= 1:
                trimmed_target = target_ids[: max_seq_length - 1] + [int(resolved_eos)]
            else:
                trimmed_target = target_ids[:max_seq_length]
            full_ids = trimmed_target
            prompt_len = 0
        else:
            allowed_prompt = max_seq_length - len(target_ids)
            full_ids = prompt_ids[:allowed_prompt] + target_ids
            prompt_len = allowed_prompt

    labels = mask_prompt_labels(full_ids, prompt_len)
    if all(tok == IGNORE_INDEX for tok in labels):
        raise DatasetValidationError("all completion tokens were masked out after truncation")

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "prompt_token_count": prompt_len,
        "completion_token_count": len(full_ids) - prompt_len,
    }
