"""Dual-format grounding contracts: Format A (explicit offsets) vs Format B (verbatim text-only)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from stillcent_sms.extractor import (
    RAW_OUTPUT_UTF8_BYTE_LIMIT,
    ExtractionResult,
    ExtractionValidationError,
    _decode_single_extractor_document,
    _find_all_occurrences,
    _find_flexible_occurrences,
    _has_surrogates,
    parse_and_normalize_extraction,
)


class GroundingFormat(StrEnum):
    """Supported SLM extraction grounding formats for A/B benchmarking."""

    FORMAT_A_OFFSETS = "format_a_offsets"
    FORMAT_B_TEXT_ONLY = "format_b_text_only"


_FORMAT_ALIASES: dict[str, GroundingFormat] = {
    "format_a": GroundingFormat.FORMAT_A_OFFSETS,
    "format_a_offsets": GroundingFormat.FORMAT_A_OFFSETS,
    "a": GroundingFormat.FORMAT_A_OFFSETS,
    "format_b": GroundingFormat.FORMAT_B_TEXT_ONLY,
    "format_b_text_only": GroundingFormat.FORMAT_B_TEXT_ONLY,
    "b": GroundingFormat.FORMAT_B_TEXT_ONLY,
}


def normalize_grounding_format(value: str | GroundingFormat) -> GroundingFormat:
    """Resolve CLI or API format aliases into a canonical ``GroundingFormat``."""

    if isinstance(value, GroundingFormat):
        return value
    key = str(value).strip().casefold()
    if key not in _FORMAT_ALIASES:
        raise ValueError(f"unsupported grounding format: {value!r}")
    return _FORMAT_ALIASES[key]


def _extract_evidence_text(evidence: Any) -> str:
    if isinstance(evidence, str):
        return evidence
    if isinstance(evidence, Mapping) and isinstance(evidence.get("text"), str):
        return evidence["text"]
    raise ValueError("evidence must be a span mapping with 'text' or a verbatim string")


def project_target_to_format_b(target: Mapping[str, Any]) -> dict[str, Any]:
    """Convert an ``alert-extractor/2`` target dict to Format B verbatim text-only evidence."""

    if not isinstance(target, Mapping):
        raise ValueError("target must be a mapping")
    decision = target.get("decision")
    if decision in {"none", "abstain"}:
        return {"decision": str(decision)}
    if decision != "posted":
        raise ValueError(f"unsupported target decision: {decision!r}")

    amount = target.get("amount")
    direction = target.get("direction")
    account = target.get("account")
    counterparty = target.get("counterparty")
    if not isinstance(amount, Mapping) or not isinstance(direction, Mapping):
        raise ValueError("posted target requires amount and direction mappings")

    projected: dict[str, Any] = {
        "decision": "posted",
        "amount": {
            "value": str(amount["value"]),
            "currency": str(amount["currency"]),
            "evidence": _extract_evidence_text(amount["evidence"]),
        },
        "direction": {
            "value": str(direction["value"]),
            "evidence": _extract_evidence_text(direction["evidence"]),
        },
        "account": None,
        "counterparty": None,
    }
    if account is not None:
        if not isinstance(account, Mapping):
            raise ValueError("account target must be a mapping or None")
        projected["account"] = {
            "reference": str(account["reference"]),
            "evidence": _extract_evidence_text(account["evidence"]),
        }
    if counterparty is not None:
        if not isinstance(counterparty, Mapping):
            raise ValueError("counterparty target must be a mapping or None")
        projected["counterparty"] = {
            "value": str(counterparty["value"]),
            "evidence": _extract_evidence_text(counterparty["evidence"]),
        }
    return projected


def _require_nonempty_str(value: Any, reason: str) -> str:
    if not isinstance(value, str) or not value:
        raise ExtractionValidationError(reason)
    return value


def _require_evidence_string(field_obj: Mapping[str, Any]) -> str:
    evidence = field_obj.get("evidence")
    if not isinstance(evidence, str):
        raise ExtractionValidationError("extractor_evidence_invalid")
    if not evidence or _has_surrogates(evidence):
        raise ExtractionValidationError("extractor_evidence_mismatch")
    return evidence


def _candidate_spans(source: str, evidence_text: str) -> list[tuple[int, int]]:
    exact = _find_all_occurrences(source, evidence_text)
    if exact:
        return [(start, start + len(evidence_text)) for start in exact]
    flexible = _find_flexible_occurrences(source, evidence_text)
    if flexible:
        return flexible
    raise ExtractionValidationError("extractor_evidence_mismatch")


def _disambiguate_spans(
    candidates_by_field: Mapping[str, list[tuple[int, int]]],
) -> dict[str, tuple[int, int]]:
    """Deterministically resolve multi-occurrence spans using unique sibling anchors.

    When a field matches multiple source spans, select the candidate closest to
    all uniquely-located sibling field anchors (tie-break: earliest start_scalar,
    then shortest end_scalar). If no unique sibling anchors exist, select the
    earliest start_scalar.
    """

    resolved: dict[str, tuple[int, int]] = {}
    unique_anchors: list[tuple[int, int]] = []
    for field, spans in candidates_by_field.items():
        if len(spans) == 1:
            resolved[field] = spans[0]
            unique_anchors.append(spans[0])

    for field, spans in candidates_by_field.items():
        if field in resolved:
            continue
        if not unique_anchors:
            resolved[field] = min(spans, key=lambda pair: (pair[0], pair[1]))
            continue

        def _score(pair: tuple[int, int]) -> tuple[float, int, int]:
            midpoint = (pair[0] + pair[1]) / 2.0
            total_distance = sum(
                abs(midpoint - ((anchor_start + anchor_end) / 2.0))
                for anchor_start, anchor_end in unique_anchors
            )
            return (total_distance, pair[0], pair[1])

        resolved[field] = min(spans, key=_score)
    return resolved


def resolve_text_only_extraction(
    raw_output: str,
    source: str,
    *,
    primary_currency: str,
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> tuple[ExtractionResult, dict[str, Any]]:
    """Parse Format B verbatim text-only JSON, resolve host offsets, and validate strictly."""

    if not isinstance(raw_output, str):
        raise ExtractionValidationError("extractor_malformed_json")
    try:
        if len(raw_output.encode("utf-8")) > RAW_OUTPUT_UTF8_BYTE_LIMIT:
            raise ExtractionValidationError("runtime_output_truncated")
    except UnicodeEncodeError as exc:
        raise ExtractionValidationError("extractor_malformed_json") from exc

    payload = _decode_single_extractor_document(raw_output)
    if not isinstance(payload, dict):
        raise ExtractionValidationError("extractor_output_not_object")
    decision = payload.get("decision")
    if not isinstance(decision, str):
        raise ExtractionValidationError("extractor_decision_type_invalid")
    if decision in {"none", "abstain"}:
        if set(payload) != {"decision"}:
            raise ExtractionValidationError("extractor_non_posted_extra_fields")
        return ExtractionResult(decision), {"decision": decision}
    if decision != "posted":
        raise ExtractionValidationError("extractor_unknown_decision")

    expected = {"decision", "amount", "direction", "account", "counterparty"}
    if set(payload) != expected:
        missing = expected - set(payload)
        if "amount" in missing:
            raise ExtractionValidationError("extractor_missing_amount")
        if "direction" in missing:
            raise ExtractionValidationError("extractor_missing_direction")
        if "account" in missing:
            raise ExtractionValidationError("extractor_missing_account")
        raise ExtractionValidationError("extractor_posted_field_set_invalid")

    if not isinstance(source, str) or _has_surrogates(source):
        raise ExtractionValidationError("extractor_evidence_out_of_bounds")

    amount_obj = payload["amount"]
    if not isinstance(amount_obj, dict) or set(amount_obj) != {"value", "currency", "evidence"}:
        raise ExtractionValidationError("extractor_amount_invalid")
    amount_value = _require_nonempty_str(amount_obj["value"], "extractor_amount_invalid")
    amount_currency = _require_nonempty_str(amount_obj["currency"], "extractor_currency_invalid")
    amount_ev_text = _require_evidence_string(amount_obj)

    direction_obj = payload["direction"]
    if not isinstance(direction_obj, dict) or set(direction_obj) != {"value", "evidence"}:
        raise ExtractionValidationError("extractor_direction_invalid")
    direction_value = _require_nonempty_str(direction_obj["value"], "extractor_direction_invalid")
    direction_ev_text = _require_evidence_string(direction_obj)

    account_obj = payload["account"]
    account_ref: str | None = None
    account_ev_text: str | None = None
    if account_obj is not None:
        if not isinstance(account_obj, dict) or set(account_obj) != {"reference", "evidence"}:
            raise ExtractionValidationError("extractor_account_reference_invalid")
        account_ref = _require_nonempty_str(
            account_obj["reference"], "extractor_account_reference_invalid"
        )
        account_ev_text = _require_evidence_string(account_obj)

    counterparty_obj = payload["counterparty"]
    counterparty_val: str | None = None
    counterparty_ev_text: str | None = None
    if counterparty_obj is not None:
        if not isinstance(counterparty_obj, dict) or set(counterparty_obj) != {"value", "evidence"}:
            raise ExtractionValidationError("extractor_counterparty_invalid")
        counterparty_val = _require_nonempty_str(
            counterparty_obj["value"], "extractor_counterparty_invalid"
        )
        counterparty_ev_text = _require_evidence_string(counterparty_obj)

    candidates: dict[str, list[tuple[int, int]]] = {
        "amount": _candidate_spans(source, amount_ev_text),
        "direction": _candidate_spans(source, direction_ev_text),
    }
    if account_ev_text is not None:
        candidates["account"] = _candidate_spans(source, account_ev_text)
    if counterparty_ev_text is not None:
        candidates["counterparty"] = _candidate_spans(source, counterparty_ev_text)

    resolved_spans = _disambiguate_spans(candidates)

    def _span_dict(field: str) -> dict[str, Any]:
        start_scalar, end_scalar = resolved_spans[field]
        return {
            "start_scalar": start_scalar,
            "end_scalar": end_scalar,
            "text": source[start_scalar:end_scalar],
        }

    resolved_payload: dict[str, Any] = {
        "decision": "posted",
        "amount": {
            "value": amount_value,
            "currency": amount_currency,
            "evidence": _span_dict("amount"),
        },
        "direction": {
            "value": direction_value,
            "evidence": _span_dict("direction"),
        },
        "account": (
            None
            if account_obj is None
            else {"reference": account_ref, "evidence": _span_dict("account")}
        ),
        "counterparty": (
            None
            if counterparty_obj is None
            else {"value": counterparty_val, "evidence": _span_dict("counterparty")}
        ),
    }

    parsed = parse_and_normalize_extraction(
        json.dumps(resolved_payload, ensure_ascii=False, separators=(",", ":")),
        source,
        primary_currency=primary_currency,
        enabled_profile_ids=tuple(enabled_profile_ids),
        strict_span_coordinates=True,
    )
    return parsed, resolved_payload


def _has_span_offset_mismatch(raw_output: str, source: str) -> bool:
    """Return True if any Format A evidence has verbatim text in source but wrong coordinates."""

    try:
        payload = _decode_single_extractor_document(raw_output)
    except ExtractionValidationError:
        return False
    if not isinstance(payload, dict) or payload.get("decision") != "posted":
        return False
    for field_name in ("amount", "direction", "account", "counterparty"):
        field_obj = payload.get(field_name)
        if not isinstance(field_obj, dict):
            continue
        evidence = field_obj.get("evidence")
        if not isinstance(evidence, dict) or set(evidence) != {
            "start_scalar",
            "end_scalar",
            "text",
        }:
            continue
        start = evidence["start_scalar"]
        end = evidence["end_scalar"]
        text = evidence["text"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or not isinstance(text, str)
            or not text
            or _has_surrogates(text)
            or _has_surrogates(source)
        ):
            continue
        strict_ok = 0 <= start < end <= len(source) and source[start:end] == text
        if not strict_ok and (
            _find_all_occurrences(source, text) or _find_flexible_occurrences(source, text)
        ):
            return True
    return False


def evaluate_format_a_extraction(
    raw_output: str,
    source: str,
    *,
    primary_currency: str,
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> dict[str, Any]:
    """Evaluate a Format A output under both strict and relaxed span coordinate modes."""

    result_strict: ExtractionResult | None = None
    result_relaxed: ExtractionResult | None = None
    reason_strict: str | None = None
    reason_relaxed: str | None = None

    try:
        result_strict = parse_and_normalize_extraction(
            raw_output,
            source,
            primary_currency=primary_currency,
            enabled_profile_ids=tuple(enabled_profile_ids),
            strict_span_coordinates=True,
        )
    except ExtractionValidationError as exc:
        reason_strict = exc.reason_code

    if result_strict is not None:
        result_relaxed = result_strict
    else:
        try:
            result_relaxed = parse_and_normalize_extraction(
                raw_output,
                source,
                primary_currency=primary_currency,
                enabled_profile_ids=tuple(enabled_profile_ids),
                strict_span_coordinates=False,
            )
        except ExtractionValidationError as exc:
            reason_relaxed = exc.reason_code

    valid_strict = result_strict is not None
    valid_relaxed = result_relaxed is not None
    span_offset_error = (not valid_strict) and (
        valid_relaxed or _has_span_offset_mismatch(raw_output, source)
    )
    return {
        "valid_strict": valid_strict,
        "valid_relaxed": valid_relaxed,
        "span_offset_error": span_offset_error,
        "result_strict": result_strict,
        "result_relaxed": result_relaxed,
        "reason_code": None if valid_strict else reason_strict,
        "reason_code_relaxed": None if valid_relaxed else reason_relaxed,
    }
