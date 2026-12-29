"""Dual-format local GGUF benchmark runner (Format A Offsets vs Format B Text-Only)."""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stillcent_sms.analyzer import ANALYSIS_CONTRACT_V3, DeterministicSmsAnalyzer
from stillcent_sms.corpus.grouping import sender_family as normalize_sender_family
from stillcent_sms.currency import CurrencyContext
from stillcent_sms.extractor import (
    ExtractionResult,
    ExtractionValidationError,
    build_extractor_input,
    parse_and_normalize_extraction,
)
from stillcent_sms.prefilter import POLICY_ID as PREFILTER_POLICY_ID
from stillcent_sms.prefilter import prefilter
from stillcent_sms.provenance import (
    PrivateArtifactError,
    atomic_write_json,
    ensure_private_directory,
    file_sha256,
    object_sha256,
    require_private_output,
)

from .formats import (
    GroundingFormat,
    evaluate_format_a_extraction,
    normalize_grounding_format,
    resolve_text_only_extraction,
)
from .metrics import compute_benchmark_metrics


BENCHMARK_REPORT_CONTRACT = "stillcent.dual-format-benchmark-report/1"
FORMAT_A_PROMPT_PATH = Path("configs/sms_processing/prompts/sms-extractor.txt")
FORMAT_A_GRAMMAR_PATH = Path("configs/sms_processing/grammars/sms-extractor.gbnf")
FORMAT_B_PROMPT_PATH = Path("configs/sms_processing/prompts/sms-extractor-text-only.txt")
FORMAT_B_GRAMMAR_PATH = Path("configs/sms_processing/grammars/sms-extractor-text-only.gbnf")
GLOBAL_ALERTS_PATH = Path("configs/sms_processing/evaluations/global-alerts-v1.json")


class BenchmarkError(RuntimeError):
    """Aggregate-safe dual-format benchmark error (contains no raw message text)."""


@dataclass(frozen=True, slots=True)
class BenchmarkRow:
    source_id: str
    message: str
    gold: Mapping[str, Any]
    gold_parsed: ExtractionResult
    primary_currency: str
    source_channel: str
    sender_family: str
    source_app_id: str | None
    source_app_display_name: str | None
    category: str | None
    macro_group: str | None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_gold_target(
    gold: Mapping[str, Any],
    source: str,
    *,
    primary_currency: str,
    enabled_profile_ids: tuple[str, ...],
) -> ExtractionResult:
    raw_gold = json.dumps(dict(gold), ensure_ascii=False, separators=(",", ":"))
    try:
        return parse_and_normalize_extraction(
            raw_gold,
            source,
            primary_currency=primary_currency,
            enabled_profile_ids=enabled_profile_ids,
            strict_span_coordinates=True,
        )
    except ExtractionValidationError:
        return parse_and_normalize_extraction(
            raw_gold,
            source,
            primary_currency=primary_currency,
            enabled_profile_ids=enabled_profile_ids,
            strict_span_coordinates=False,
        )


def _infer_category_and_macro(
    message: str,
    source_channel: str,
    existing_category: str | None,
    existing_macro: str | None,
) -> tuple[str | None, str | None]:
    if existing_category is not None and existing_macro is not None:
        return existing_category, existing_macro
    try:
        from stillcent_sms.corpus.grouping import normalized_template
        from stillcent_sms.studio.categorizer import categorize_template

        cat, macro = categorize_template(
            normalized_template(message),
            source_channel=source_channel,
            raw_text=message,
        )
        return existing_category or cat, existing_macro or macro
    except Exception:
        return existing_category, existing_macro


def _build_benchmark_row(
    record: Mapping[str, Any],
    *,
    index: int,
    enabled_profile_ids: tuple[str, ...],
) -> BenchmarkRow:
    extractor_input = record.get("extractor_input")
    if not isinstance(extractor_input, Mapping):
        extractor_input = {}

    source_id = str(
        record.get("source_id")
        or record.get("id")
        or record.get("case_id")
        or f"row-{index:05d}"
    )
    message = (
        record.get("text")
        or record.get("body")
        or record.get("message")
        or record.get("source")
        or extractor_input.get("message")
    )
    if not isinstance(message, str) or not message:
        raise BenchmarkError(f"benchmark row {source_id!r} is missing message text")

    gold = record.get("gold") or record.get("target_format_a") or record.get("target")
    if not isinstance(gold, Mapping):
        raise BenchmarkError(f"benchmark row {source_id!r} is missing a gold target mapping")

    primary_currency = str(
        record.get("primary_currency") or extractor_input.get("primary_currency") or "INR"
    ).upper()
    source_channel = str(
        record.get("source_channel") or extractor_input.get("source_channel") or "sms"
    )
    source_app_id = record.get("source_app_id", extractor_input.get("source_app_id"))
    source_app_display_name = record.get(
        "source_app_display_name", extractor_input.get("source_app_display_name")
    )
    raw_sender = (
        record.get("sender_family")
        or extractor_input.get("sender_family")
        or source_app_display_name
        or record.get("region")
        or "unknown"
    )
    sender_fam = normalize_sender_family(str(raw_sender))
    category, macro_group = _infer_category_and_macro(
        message,
        source_channel,
        record.get("category") if isinstance(record.get("category"), str) else None,
        record.get("macro_group") if isinstance(record.get("macro_group"), str) else None,
    )
    gold_parsed = _parse_gold_target(
        gold,
        message,
        primary_currency=primary_currency,
        enabled_profile_ids=enabled_profile_ids,
    )
    return BenchmarkRow(
        source_id=source_id,
        message=message,
        gold=dict(gold),
        gold_parsed=gold_parsed,
        primary_currency=primary_currency,
        source_channel=source_channel,
        sender_family=sender_fam,
        source_app_id=str(source_app_id) if isinstance(source_app_id, str) and source_app_id else None,
        source_app_display_name=(
            str(source_app_display_name)
            if isinstance(source_app_display_name, str) and source_app_display_name
            else None
        ),
        category=category,
        macro_group=macro_group,
    )


def _load_studio_test_rows(
    store: Any,
    *,
    enabled_profile_ids: tuple[str, ...],
) -> tuple[list[BenchmarkRow], str]:
    if hasattr(store, "split_isolation_report"):
        from stillcent_sms.studio.ingest import verify_split_isolation

        isolation = verify_split_isolation(store)
    elif hasattr(store, "verify_split_isolation"):
        isolation = store.verify_split_isolation()
    else:
        isolation = {"ok": True}
    if not isolation.get("ok", False):
        raise BenchmarkError("studio split isolation verification failed")

    raw_rows = list(store.iter_labeled_rows(split="test"))
    if not raw_rows:
        raise BenchmarkError("studio test split has no labeled rows")
    rows = [
        _build_benchmark_row(item, index=idx, enabled_profile_ids=enabled_profile_ids)
        for idx, item in enumerate(raw_rows)
    ]
    fingerprint = object_sha256(
        [
            {"source_id": r.source_id, "msg_sha": hashlib.sha256(r.message.encode("utf-8")).hexdigest()}
            for r in rows
        ]
    )
    return rows, fingerprint


def _load_global_alerts_rows(
    repo_root: Path,
    *,
    dataset_path: Path | None,
    enabled_profile_ids: tuple[str, ...],
) -> tuple[list[BenchmarkRow], str]:
    path = (dataset_path or (repo_root / GLOBAL_ALERTS_PATH)).resolve()
    if not path.is_file():
        raise BenchmarkError("global-alerts evaluation file is unavailable")
    payload = json.loads(path.read_text(encoding="utf-8"))
    vectors = payload.get("vectors") if isinstance(payload, Mapping) else None
    if not isinstance(vectors, list) or not vectors:
        raise BenchmarkError("global-alerts evaluation file has no vectors")
    rows = [
        _build_benchmark_row(vec, index=idx, enabled_profile_ids=enabled_profile_ids)
        for idx, vec in enumerate(vectors)
    ]
    return rows, file_sha256(path)


def _load_jsonl_rows(
    dataset_path: Path | None,
    *,
    enabled_profile_ids: tuple[str, ...],
) -> tuple[list[BenchmarkRow], str]:
    if dataset_path is None:
        raise BenchmarkError("dataset_path is required when source='jsonl'")
    path = dataset_path.expanduser().resolve()
    if not path.is_file():
        raise BenchmarkError("jsonl dataset file is unavailable")
    rows: list[BenchmarkRow] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        item = json.loads(stripped)
        if not isinstance(item, Mapping):
            raise BenchmarkError(f"jsonl line {idx + 1} is not a JSON object")
        rows.append(_build_benchmark_row(item, index=idx, enabled_profile_ids=enabled_profile_ids))
    if not rows:
        raise BenchmarkError("jsonl dataset file has no rows")
    return rows, file_sha256(path)


def _results_semantically_equal(pred: ExtractionResult, gold: ExtractionResult) -> bool:
    if pred.decision != gold.decision:
        return False
    if pred.decision != "posted":
        return True
    assert pred.transaction is not None and gold.transaction is not None
    return (
        pred.transaction.minor_units == gold.transaction.minor_units
        and pred.transaction.currency == gold.transaction.currency
        and pred.transaction.direction == gold.transaction.direction
        and pred.transaction.account_reference == gold.transaction.account_reference
        and pred.transaction.counterparty == gold.transaction.counterparty
    )


def _field_matches(
    pred: ExtractionResult | None, gold: ExtractionResult
) -> dict[str, bool]:
    if gold.decision != "posted" or pred is None or pred.decision != "posted":
        return {
            "amount_currency_match": False,
            "direction_match": False,
            "account_match": False,
            "counterparty_match": False,
        }
    assert pred.transaction is not None and gold.transaction is not None
    return {
        "amount_currency_match": (
            pred.transaction.minor_units == gold.transaction.minor_units
            and pred.transaction.currency == gold.transaction.currency
        ),
        "direction_match": pred.transaction.direction == gold.transaction.direction,
        "account_match": pred.transaction.account_reference == gold.transaction.account_reference,
        "counterparty_match": pred.transaction.counterparty == gold.transaction.counterparty,
    }


def _extract_chat_response(response: Any) -> tuple[str, str, int, int]:
    try:
        choice = response["choices"][0]
        raw_output = choice["message"]["content"]
        finish_reason = str(choice.get("finish_reason") or "stop")
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("invalid local runtime response") from exc
    if not isinstance(raw_output, str):
        raise RuntimeError("invalid local runtime response")
    return raw_output, finish_reason, prompt_tokens, completion_tokens


def _format_assets(repo_root: Path, fmt: GroundingFormat) -> tuple[Path, Path]:
    if fmt == GroundingFormat.FORMAT_A_OFFSETS:
        prompt_path = (repo_root / FORMAT_A_PROMPT_PATH).resolve()
        grammar_path = (repo_root / FORMAT_A_GRAMMAR_PATH).resolve()
    else:
        prompt_path = (repo_root / FORMAT_B_PROMPT_PATH).resolve()
        grammar_path = (repo_root / FORMAT_B_GRAMMAR_PATH).resolve()
    if not prompt_path.is_file():
        raise BenchmarkError(f"prompt asset is unavailable for {fmt.value}")
    if not grammar_path.is_file():
        raise BenchmarkError(f"grammar asset is unavailable for {fmt.value}")
    return prompt_path, grammar_path


def _open_optional_store(
    repo_root: Path,
    *,
    source: str,
    db_path: Path | None,
    injected_store: Any | None,
) -> tuple[Any | None, bool]:
    if injected_store is not None:
        return injected_store, False
    try:
        from stillcent_sms.studio.store import StudioStore, default_studio_db_path
    except ImportError:
        if source == "studio-test":
            raise BenchmarkError("StudioStore is unavailable for source='studio-test'")
        return None, False

    if db_path is not None:
        resolved = db_path.expanduser().resolve()
        return StudioStore(resolved), True
    try:
        default_path = default_studio_db_path(repo_root)
    except PrivateArtifactError:
        if source == "studio-test":
            raise
        return None, False
    if source == "studio-test" or default_path.is_file():
        return StudioStore(default_path), True
    return None, False


def _write_aggregate_safe_report(
    repo_root: Path,
    *,
    run_id: str,
    report: Mapping[str, Any],
) -> str | None:
    report_dir = repo_root / "PRIVATE_DATA" / "sms_processing" / "benchmarks" / run_id
    try:
        safe_dir = require_private_output(repo_root, report_dir)
    except PrivateArtifactError:
        if (repo_root / ".git").exists():
            raise
        return None
    ensure_private_directory(safe_dir)
    report_path = safe_dir / "report.json"
    atomic_write_json(report_path, dict(report))
    return str(report_path)


def _classify_error_type(
    *,
    gold_decision: str,
    predicted_decision: str,
    strict_exact_match: bool,
    resolved_span_exact_match: bool,
    span_offset_error: bool,
) -> str | None:
    if strict_exact_match:
        return None
    if predicted_decision == "runtime_failure":
        return "runtime_failure"
    if predicted_decision == "malformed":
        return "malformed"
    if span_offset_error and resolved_span_exact_match:
        return "span_offset_error"
    if gold_decision == "none" and predicted_decision == "posted":
        return "false_positive"
    if gold_decision == "posted" and predicted_decision != "posted":
        return "false_negative"
    if gold_decision != predicted_decision:
        return "decision_mismatch"
    if span_offset_error:
        return "span_offset_error"
    return "field_mismatch"


def _prediction_record(
    row: BenchmarkRow,
    *,
    predicted_decision: str,
    prefilter_excluded: bool,
    prefilter_reason: str | None,
    model_invoked: bool,
    strict_exact_match: bool,
    resolved_span_exact_match: bool,
    amount_currency_match: bool,
    direction_match: bool,
    account_match: bool,
    counterparty_match: bool,
    span_offset_error: bool,
    reason_code: str | None,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    predicted_payload: Mapping[str, Any] | None,
    raw_output: str | None,
) -> dict[str, Any]:
    error_type = _classify_error_type(
        gold_decision=row.gold_parsed.decision,
        predicted_decision=predicted_decision,
        strict_exact_match=strict_exact_match,
        resolved_span_exact_match=resolved_span_exact_match,
        span_offset_error=span_offset_error,
    )
    return {
        "row_id": row.source_id,
        "source_id": row.source_id,
        "source_channel": row.source_channel,
        "category": row.category,
        "macro_group": row.macro_group,
        "gold_decision": row.gold_parsed.decision,
        "predicted_decision": predicted_decision,
        "gold": dict(row.gold),
        "predicted": dict(predicted_payload) if predicted_payload is not None else None,
        "raw_output": raw_output,
        "prefilter_excluded": prefilter_excluded,
        "prefilter_reason": prefilter_reason,
        "model_invoked": model_invoked,
        "strict_exact_match": strict_exact_match,
        "resolved_span_exact_match": resolved_span_exact_match,
        "is_exact_match": strict_exact_match,
        "is_strict_coord_match": strict_exact_match,
        "amount_currency_match": amount_currency_match,
        "direction_match": direction_match,
        "account_match": account_match,
        "counterparty_match": counterparty_match,
        "span_offset_error": span_offset_error,
        "error_type": error_type,
        "reason_code": reason_code,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "details": {
            "prefilter_excluded": prefilter_excluded,
            "prefilter_reason": prefilter_reason,
            "resolved_span_exact_match": resolved_span_exact_match,
            "amount_currency_match": amount_currency_match,
            "direction_match": direction_match,
            "account_match": account_match,
            "counterparty_match": counterparty_match,
            "prompt_tokens": prompt_tokens,
        },
    }


def _evaluate_single_row(
    row: BenchmarkRow,
    *,
    fmt: GroundingFormat,
    run_id: str,
    model: Any,
    grammar: Any,
    prompt_text: str,
    max_tokens: int,
    seed: int,
    apply_prefilter: bool,
    enabled_profile_ids: tuple[str, ...],
    analyzers: dict[str, tuple[CurrencyContext, DeterministicSmsAnalyzer]],
) -> dict[str, Any]:
    started = time.perf_counter()

    if apply_prefilter:
        pf = prefilter(row.message)
        if pf.decision == "exclude":
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            pred_result = ExtractionResult("none")
            exact = _results_semantically_equal(pred_result, row.gold_parsed)
            return _prediction_record(
                row,
                predicted_decision="none",
                prefilter_excluded=True,
                prefilter_reason=pf.reason,
                model_invoked=False,
                strict_exact_match=exact,
                resolved_span_exact_match=exact,
                amount_currency_match=False,
                direction_match=False,
                account_match=False,
                counterparty_match=False,
                span_offset_error=False,
                reason_code=None,
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                predicted_payload={"decision": "none"},
                raw_output=None,
            )

    if row.primary_currency not in analyzers:
        ctx = CurrencyContext(row.primary_currency, enabled_profile_ids)
        analyzers[row.primary_currency] = (
            ctx,
            DeterministicSmsAnalyzer(ctx, analysis_contract=ANALYSIS_CONTRACT_V3),
        )
    currency_ctx, analyzer = analyzers[row.primary_currency]
    analysis = analyzer.analyze(
        row.message,
        operation_id=f"bench:{run_id}:{row.source_id}",
        operation_config_hash=currency_ctx.config_hash,
    )
    extractor_input = build_extractor_input(
        row.message,
        analysis,
        sender_family=row.sender_family,
        primary_currency=row.primary_currency,
        enabled_profile_ids=enabled_profile_ids,
        source_channel=row.source_channel,
        source_app_id=row.source_app_id,
        source_app_display_name=row.source_app_display_name,
    )
    user_payload = json.dumps(extractor_input, ensure_ascii=False, separators=(",", ":"))

    if grammar is not None and callable(getattr(grammar, "reset", None)):
        grammar.reset()

    try:
        response = model.create_chat_completion(
            messages=[
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": user_payload},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
            grammar=grammar,
            seed=seed,
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        raw_output, finish_reason, prompt_tokens, completion_tokens = _extract_chat_response(
            response
        )
    except KeyboardInterrupt:
        raise
    except Exception:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
        return _prediction_record(
            row,
            predicted_decision="runtime_failure",
            prefilter_excluded=False,
            prefilter_reason=None,
            model_invoked=True,
            strict_exact_match=False,
            resolved_span_exact_match=False,
            amount_currency_match=False,
            direction_match=False,
            account_match=False,
            counterparty_match=False,
            span_offset_error=False,
            reason_code="runtime_failure",
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            predicted_payload=None,
            raw_output=None,
        )

    if finish_reason == "length":
        return _prediction_record(
            row,
            predicted_decision="runtime_failure",
            prefilter_excluded=False,
            prefilter_reason=None,
            model_invoked=True,
            strict_exact_match=False,
            resolved_span_exact_match=False,
            amount_currency_match=False,
            direction_match=False,
            account_match=False,
            counterparty_match=False,
            span_offset_error=False,
            reason_code="runtime_output_truncated",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            predicted_payload=None,
            raw_output=raw_output,
        )

    if fmt == GroundingFormat.FORMAT_A_OFFSETS:
        ev = evaluate_format_a_extraction(
            raw_output,
            row.message,
            primary_currency=row.primary_currency,
            enabled_profile_ids=enabled_profile_ids,
        )
        effective_result = ev["result_strict"] or ev["result_relaxed"]
        if effective_result is None:
            reason = ev["reason_code"] or ev["reason_code_relaxed"] or "extractor_malformed_json"
            pred_decision = (
                "runtime_failure" if str(reason).startswith("runtime_") else "malformed"
            )
            return _prediction_record(
                row,
                predicted_decision=pred_decision,
                prefilter_excluded=False,
                prefilter_reason=None,
                model_invoked=True,
                strict_exact_match=False,
                resolved_span_exact_match=False,
                amount_currency_match=False,
                direction_match=False,
                account_match=False,
                counterparty_match=False,
                span_offset_error=bool(ev["span_offset_error"]),
                reason_code=reason,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                predicted_payload=None,
                raw_output=raw_output,
            )

        resolved_exact = _results_semantically_equal(effective_result, row.gold_parsed)
        strict_exact = bool(ev["valid_strict"]) and resolved_exact
        fields = _field_matches(effective_result, row.gold_parsed)
        try:
            parsed_raw = json.loads(raw_output)
            pred_payload = parsed_raw if isinstance(parsed_raw, Mapping) else None
        except ValueError:
            pred_payload = None
        return _prediction_record(
            row,
            predicted_decision=effective_result.decision,
            prefilter_excluded=False,
            prefilter_reason=None,
            model_invoked=True,
            strict_exact_match=strict_exact,
            resolved_span_exact_match=resolved_exact,
            amount_currency_match=fields["amount_currency_match"],
            direction_match=fields["direction_match"],
            account_match=fields["account_match"],
            counterparty_match=fields["counterparty_match"],
            span_offset_error=bool(ev["span_offset_error"]),
            reason_code=ev["reason_code"],
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            predicted_payload=pred_payload,
            raw_output=raw_output,
        )

    # Format B: verbatim text-only + deterministic host offset resolution
    try:
        parsed_b, resolved_payload = resolve_text_only_extraction(
            raw_output,
            row.message,
            primary_currency=row.primary_currency,
            enabled_profile_ids=enabled_profile_ids,
        )
    except ExtractionValidationError as exc:
        reason = exc.reason_code
        pred_decision = "runtime_failure" if reason.startswith("runtime_") else "malformed"
        return _prediction_record(
            row,
            predicted_decision=pred_decision,
            prefilter_excluded=False,
            prefilter_reason=None,
            model_invoked=True,
            strict_exact_match=False,
            resolved_span_exact_match=False,
            amount_currency_match=False,
            direction_match=False,
            account_match=False,
            counterparty_match=False,
            span_offset_error=False,
            reason_code=reason,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            predicted_payload=None,
            raw_output=raw_output,
        )

    exact = _results_semantically_equal(parsed_b, row.gold_parsed)
    fields = _field_matches(parsed_b, row.gold_parsed)
    return _prediction_record(
        row,
        predicted_decision=parsed_b.decision,
        prefilter_excluded=False,
        prefilter_reason=None,
        model_invoked=True,
        strict_exact_match=exact,
        resolved_span_exact_match=exact,
        amount_currency_match=fields["amount_currency_match"],
        direction_match=fields["direction_match"],
        account_match=fields["account_match"],
        counterparty_match=fields["counterparty_match"],
        span_offset_error=False,
        reason_code=None,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        predicted_payload=resolved_payload,
        raw_output=raw_output,
    )


def run_dual_format_benchmark(
    repo_root: Path,
    *,
    gguf: Path,
    source: str = "studio-test",
    dataset_path: Path | None = None,
    db_path: Path | None = None,
    formats: Sequence[str | GroundingFormat] = ("format_a_offsets", "format_b_text_only"),
    model_name: str | None = None,
    n_ctx: int = 4096,
    n_gpu_layers: int = -1,
    seed: int = 0,
    max_tokens: int = 512,
    grammar_enabled: bool = True,
    apply_prefilter: bool = True,
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
    model_factory: Callable[..., Any] | None = None,
    grammar_factory: Callable[[Path], Any] | None = None,
    store: Any | None = None,
) -> dict[str, Any]:
    """Load one local GGUF once and benchmark Format A and/or Format B back-to-back."""

    root = Path(repo_root).resolve()
    if source not in {"studio-test", "global-alerts", "jsonl"}:
        raise BenchmarkError(f"unsupported benchmark source: {source!r}")
    if n_ctx <= 0 or max_tokens <= 0 or not enabled_profile_ids:
        raise BenchmarkError("benchmark runtime configuration is invalid")

    canonical_formats = tuple(dict.fromkeys(normalize_grounding_format(f) for f in formats))
    if not canonical_formats:
        raise BenchmarkError("at least one grounding format is required")

    model_path = Path(gguf).expanduser().resolve()
    if not model_path.is_file():
        raise BenchmarkError("local GGUF file is unavailable")

    gguf_size_mb = round(model_path.stat().st_size / (1024.0 * 1024.0), 2)
    gguf_sha256 = file_sha256(model_path)
    resolved_model_name = (model_name or model_path.stem).strip() or model_path.stem

    active_store, owns_store = _open_optional_store(
        root, source=source, db_path=db_path, injected_store=store
    )
    try:
        if source == "studio-test":
            if active_store is None:
                raise BenchmarkError("StudioStore is required for source='studio-test'")
            rows, dataset_fingerprint = _load_studio_test_rows(
                active_store, enabled_profile_ids=enabled_profile_ids
            )
        elif source == "global-alerts":
            rows, dataset_fingerprint = _load_global_alerts_rows(
                root, dataset_path=dataset_path, enabled_profile_ids=enabled_profile_ids
            )
        else:
            rows, dataset_fingerprint = _load_jsonl_rows(
                dataset_path, enabled_profile_ids=enabled_profile_ids
            )

        llama_module = None
        if model_factory is None or (grammar_enabled and grammar_factory is None):
            try:
                llama_module = importlib.import_module("llama_cpp")
            except ImportError as exc:
                raise BenchmarkError("local llama-cpp-python runtime is unavailable") from exc

        active_model_factory = model_factory or getattr(llama_module, "Llama")
        active_grammar_factory = grammar_factory
        if grammar_enabled and active_grammar_factory is None:
            grammar_cls = getattr(llama_module, "LlamaGrammar")

            def _load_grammar(path: Path) -> Any:
                return grammar_cls.from_file(str(path))

            active_grammar_factory = _load_grammar

        try:
            model = active_model_factory(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_gpu_layers=n_gpu_layers,
                seed=seed,
                verbose=False,
            )
        except Exception as exc:
            raise BenchmarkError("local GGUF runtime initialization failed") from exc

        analyzers: dict[str, tuple[CurrencyContext, DeterministicSmsAnalyzer]] = {}
        run_summaries: dict[str, dict[str, Any]] = {}
        overall_status = "completed"

        try:
            for fmt in canonical_formats:
                prompt_path, grammar_path = _format_assets(root, fmt)
                prompt_text = prompt_path.read_text(encoding="utf-8")
                grammar = (
                    active_grammar_factory(grammar_path)
                    if (grammar_enabled and active_grammar_factory is not None)
                    else None
                )
                created_at = _utc_now_iso()
                run_seed = object_sha256(
                    {
                        "created_at": created_at,
                        "gguf_sha256": gguf_sha256,
                        "format": fmt.value,
                        "source": source,
                        "dataset_fingerprint": dataset_fingerprint,
                        "time_ns": time.time_ns(),
                    }
                )[:12]
                run_id = f"bench-{fmt.value}-{run_seed}"

                predictions: list[dict[str, Any]] = []
                run_status = "completed"
                interrupted = False
                try:
                    for row in rows:
                        pred = _evaluate_single_row(
                            row,
                            fmt=fmt,
                            run_id=run_id,
                            model=model,
                            grammar=grammar,
                            prompt_text=prompt_text,
                            max_tokens=max_tokens,
                            seed=seed,
                            apply_prefilter=apply_prefilter,
                            enabled_profile_ids=enabled_profile_ids,
                            analyzers=analyzers,
                        )
                        predictions.append(pred)
                except KeyboardInterrupt:
                    run_status = "interrupted"
                    overall_status = "interrupted"
                    interrupted = True

                metrics = compute_benchmark_metrics(predictions, gguf_size_mb=gguf_size_mb)
                config_meta = {
                    "n_ctx": n_ctx,
                    "n_gpu_layers": n_gpu_layers,
                    "seed": seed,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "grammar_enabled": grammar_enabled,
                    "apply_prefilter": apply_prefilter,
                    "prefilter_policy": PREFILTER_POLICY_ID if apply_prefilter else None,
                    "enabled_profile_ids": list(enabled_profile_ids),
                    "prompt_path": prompt_path.relative_to(root).as_posix()
                    if prompt_path.is_relative_to(root)
                    else prompt_path.name,
                    "prompt_sha256": file_sha256(prompt_path),
                    "grammar_sha256": file_sha256(grammar_path),
                }
                aggregate_report = {
                    "contract": BENCHMARK_REPORT_CONTRACT,
                    "run_id": run_id,
                    "created_at": created_at,
                    "status": run_status,
                    "model_name": resolved_model_name,
                    "gguf_sha256": gguf_sha256,
                    "gguf_size_mb": gguf_size_mb,
                    "grounding_format": fmt.value,
                    "dataset_source": source,
                    "dataset_fingerprint": dataset_fingerprint,
                    "total_rows": len(rows),
                    "completed_rows": len(predictions),
                    "config": config_meta,
                    "metrics": metrics,
                }
                report_path = _write_aggregate_safe_report(
                    root, run_id=run_id, report=aggregate_report
                )
                run_record = {
                    "run_id": run_id,
                    "created_at": created_at,
                    "created_at_iso": created_at,
                    "status": run_status,
                    "model_name": resolved_model_name,
                    "model_path": model_path.name,
                    "gguf_path": model_path.name,
                    "gguf_sha256": gguf_sha256,
                    "gguf_size_mb": gguf_size_mb,
                    "grounding_format": fmt.value,
                    "dataset_source": source,
                    "split": "test" if source == "studio-test" else None,
                    "dataset_fingerprint": dataset_fingerprint,
                    "row_count": len(predictions),
                    "total_rows": len(rows),
                    "completed_rows": len(predictions),
                    "config": config_meta,
                    "metrics": metrics,
                    "report_path": report_path,
                }
                if active_store is not None and hasattr(active_store, "save_benchmark_run"):
                    active_store.save_benchmark_run(run_record, predictions)

                run_summaries[fmt.value] = {
                    **aggregate_report,
                    "report_path": report_path,
                }
                if interrupted:
                    break
        finally:
            model = None

        result: dict[str, Any] = {
            "contract": BENCHMARK_REPORT_CONTRACT,
            "status": overall_status,
            "model_name": resolved_model_name,
            "gguf_sha256": gguf_sha256,
            "gguf_size_mb": gguf_size_mb,
            "dataset_source": source,
            "dataset_fingerprint": dataset_fingerprint,
            "total_rows": len(rows),
            "formats": [fmt.value for fmt in canonical_formats],
            "runs": run_summaries,
        }
        if (
            GroundingFormat.FORMAT_A_OFFSETS.value in run_summaries
            and GroundingFormat.FORMAT_B_TEXT_ONLY.value in run_summaries
        ):
            m_a = run_summaries[GroundingFormat.FORMAT_A_OFFSETS.value]["metrics"]
            m_b = run_summaries[GroundingFormat.FORMAT_B_TEXT_ONLY.value]["metrics"]
            result["format_b_vs_format_a_delta"] = {
                "strict_end_to_end_exact_match": round(
                    m_b["exact_match"]["strict_end_to_end_exact_match"]
                    - m_a["exact_match"]["strict_end_to_end_exact_match"],
                    6,
                ),
                "strict_posted_exact_match": round(
                    m_b["exact_match"]["strict_posted_exact_match"]
                    - m_a["exact_match"]["strict_posted_exact_match"],
                    6,
                ),
                "posted_f1": round(
                    m_b["decision"]["posted_f1"] - m_a["decision"]["posted_f1"],
                    6,
                ),
                "span_offset_error_rate": round(
                    m_b["per_field"]["span_offset_error_rate"]
                    - m_a["per_field"]["span_offset_error_rate"],
                    6,
                ),
                "ms_per_alert_mean": round(
                    m_b["efficiency"]["ms_per_alert_mean"]
                    - m_a["efficiency"]["ms_per_alert_mean"],
                    4,
                ),
                "tokens_per_sec": round(
                    m_b["efficiency"]["tokens_per_sec"] - m_a["efficiency"]["tokens_per_sec"],
                    4,
                ),
            }
        return result
    finally:
        if owns_store and active_store is not None and hasattr(active_store, "close"):
            active_store.close()


def _extract_metrics_dict(run: Mapping[str, Any]) -> dict[str, Any]:
    metrics = run.get("metrics")
    if isinstance(metrics, Mapping):
        return dict(metrics)
    metrics_json = run.get("metrics_json")
    if isinstance(metrics_json, str) and metrics_json.strip():
        parsed = json.loads(metrics_json)
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return {}


def compare_benchmark_runs(store: Any) -> list[dict[str, Any]]:
    """Build clean aggregate comparison summary rows across benchmark runs stored in SQLite."""

    runs = list(store.list_benchmark_runs())
    comparison: list[dict[str, Any]] = []
    for run in runs:
        metrics = _extract_metrics_dict(run)
        decision = metrics.get("decision") or {}
        exact = metrics.get("exact_match") or {}
        per_field = metrics.get("per_field") or {}
        eff = metrics.get("efficiency") or {}
        comparison.append(
            {
                "run_id": run.get("run_id"),
                "created_at": run.get("created_at_iso") or run.get("created_at"),
                "status": run.get("status"),
                "model_name": run.get("model_name"),
                "grounding_format": run.get("grounding_format"),
                "dataset_source": run.get("dataset_source"),
                "total_rows": (
                    run.get("total_rows")
                    if run.get("total_rows") is not None
                    else run.get("row_count")
                ),
                "completed_rows": (
                    run.get("completed_rows")
                    if run.get("completed_rows") is not None
                    else run.get("row_count")
                ),
                "decision_accuracy": decision.get("accuracy", 0.0),
                "macro_f1": decision.get("macro_f1", 0.0),
                "posted_f1": decision.get("posted_f1", 0.0),
                "none_fpr": decision.get("none_fpr", 0.0),
                "hard_negative_fpr": decision.get("hard_negative_fpr", 0.0),
                "strict_end_to_end_exact_match": exact.get("strict_end_to_end_exact_match", 0.0),
                "strict_posted_exact_match": exact.get("strict_posted_exact_match", 0.0),
                "strict_coordinate_exact_match": exact.get("strict_coordinate_exact_match", 0.0),
                "resolved_span_exact_match": exact.get("resolved_span_exact_match", 0.0),
                "coordinate_offset_penalty": exact.get("coordinate_offset_penalty", 0.0),
                "amount_currency_accuracy": per_field.get("amount_currency_accuracy", 0.0),
                "direction_accuracy": per_field.get("direction_accuracy", 0.0),
                "account_accuracy": per_field.get("account_accuracy", 0.0),
                "counterparty_accuracy": per_field.get("counterparty_accuracy", 0.0),
                "span_offset_error_rate": per_field.get("span_offset_error_rate", 0.0),
                "gguf_size_mb": eff.get("gguf_size_mb", run.get("gguf_size_mb", 0.0)),
                "tokens_per_sec": eff.get("tokens_per_sec", 0.0),
                "ms_per_alert_mean": eff.get("ms_per_alert_mean", 0.0),
                "ms_per_alert_p50": eff.get("ms_per_alert_p50", 0.0),
                "ms_per_alert_p95": eff.get("ms_per_alert_p95", 0.0),
                "metrics": metrics,
            }
        )
    return comparison
