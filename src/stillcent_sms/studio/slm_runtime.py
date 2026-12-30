"""Local hot-resident SLM runtime manager for Dataset Studio (X-Ray, Slice, and Benchmark)."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..analyzer import ANALYSIS_CONTRACT_V3, DeterministicSmsAnalyzer
from ..benchmark.formats import (
    GroundingFormat,
    evaluate_format_a_extraction,
    normalize_grounding_format,
    project_target_to_format_b,
    resolve_text_only_extraction,
)
from ..benchmark.metrics import compute_benchmark_metrics
from ..benchmark.runner import (
    BENCHMARK_REPORT_CONTRACT,
    FORMAT_A_PROMPT_PATH,
    FORMAT_B_PROMPT_PATH,
    _classify_error_type,
    _extract_chat_response,
    _field_matches,
    _format_assets,
    _parse_gold_target,
    _results_semantically_equal,
    _write_aggregate_safe_report,
)
from ..corpus.grouping import sender_family as normalize_sender_family
from ..currency import CurrencyContext
from ..extractor import ExtractionResult, ExtractionValidationError, build_extractor_input
from ..prefilter import POLICY_ID as PREFILTER_POLICY_ID
from ..prefilter import prefilter
from ..provenance import file_sha256, object_sha256
from .ingest import verify_split_isolation
from .store import StudioStore
from .tokenizer import _matching_token_indices, tokenize_for_editor


class SlmRuntimeError(RuntimeError):
    """Aggregate-safe Studio SLM runtime error (never includes raw SMS text)."""


class SlmNotLoadedError(SlmRuntimeError):
    """Raised when an inference operation is requested without a loaded GGUF model."""


class SlmBusyError(SlmRuntimeError):
    """Raised when a GPU job or model load is already in progress (maps to HTTP 409)."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_formats(fmt: str | Sequence[str] | GroundingFormat | None) -> tuple[GroundingFormat, ...]:
    if fmt is None:
        return (GroundingFormat.FORMAT_A_OFFSETS, GroundingFormat.FORMAT_B_TEXT_ONLY)
    if isinstance(fmt, GroundingFormat):
        return (fmt,)
    if isinstance(fmt, str):
        key = fmt.strip().casefold()
        if not key or key == "both":
            return (GroundingFormat.FORMAT_A_OFFSETS, GroundingFormat.FORMAT_B_TEXT_ONLY)
        return (normalize_grounding_format(key),)
    resolved = tuple(dict.fromkeys(normalize_grounding_format(item) for item in fmt))
    if not resolved:
        raise ValueError("at least one grounding format is required")
    return resolved


def _resolve_prompt_override(
    system_prompt: str | Mapping[str, Any] | None,
    fmt: GroundingFormat,
    default_text: str,
) -> tuple[str, bool]:
    if system_prompt is None:
        return default_text, False
    if isinstance(system_prompt, str):
        if system_prompt.strip():
            return system_prompt, True
        return default_text, False
    if isinstance(system_prompt, Mapping):
        candidate = system_prompt.get(fmt.value)
        if candidate is None:
            short_key = "format_a" if fmt == GroundingFormat.FORMAT_A_OFFSETS else "format_b"
            candidate = system_prompt.get(short_key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate, True
        return default_text, False
    raise ValueError("system_prompt must be a string, mapping, or null")


def _build_advisory_summary(analysis: Any) -> dict[str, Any]:
    cues_out = [
        {
            "kind": cue.kind,
            "reason_code": cue.reason_code,
            "clause_id": cue.clause_id,
            "start_scalar": cue.evidence.start_char,
            "end_scalar": cue.evidence.end_char,
            "text": cue.evidence.text,
        }
        for cue in analysis.cues
    ]
    candidates_out = [
        {
            "candidate_id": cand.candidate_id,
            "kind": cand.kind.value,
            "clause_id": cand.clause_id,
            "value": dict(cand.value),
            "start_scalar": cand.evidence.start_char,
            "end_scalar": cand.evidence.end_char,
            "text": cand.evidence.text,
        }
        for cand in analysis.candidates
        if cand.evidence is not None and not cand.explicit_absence
    ]
    return {
        "contract": ANALYSIS_CONTRACT_V3,
        "reason_codes": list(analysis.reason_codes),
        "cues": cues_out,
        "candidates": candidates_out,
    }


def _draft_tokens_from_target(source_text: str, target: Mapping[str, Any] | None) -> dict[str, list[int]] | None:
    if not isinstance(target, Mapping):
        return None
    decision = target.get("decision")
    if decision in {"none", "abstain"}:
        return {
            "amount_tokens": [],
            "direction_tokens": [],
            "account_tokens": [],
            "counterparty_tokens": [],
        }
    if decision != "posted":
        return None
    tokens = tokenize_for_editor(source_text)

    def _indices(field_obj: Any) -> list[int]:
        if not isinstance(field_obj, Mapping):
            return []
        ev = field_obj.get("evidence")
        if not isinstance(ev, Mapping):
            return []
        start = ev.get("start_scalar")
        end = ev.get("end_scalar")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(source_text):
            return _matching_token_indices(tokens, start, end)
        return []

    return {
        "amount_tokens": _indices(target.get("amount")),
        "direction_tokens": _indices(target.get("direction")),
        "account_tokens": _indices(target.get("account")),
        "counterparty_tokens": _indices(target.get("counterparty")),
    }


def _extract_gold_target(source_row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    label = source_row.get("label")
    if isinstance(label, Mapping) and isinstance(label.get("target"), Mapping):
        return label["target"]
    gold = source_row.get("gold")
    if isinstance(gold, Mapping):
        return gold
    return None


def _idle_job_payload() -> dict[str, Any]:
    return {
        "job_id": None,
        "kind": None,
        "status": "idle",
        "model_name": None,
        "formats": [],
        "grammar_enabled": True,
        "max_tokens": 512,
        "eligible_count": 0,
        "skipped_excluded_count": 0,
        "row_count": 0,
        "total": 0,
        "completed": 0,
        "exact_count": 0,
        "mismatch_count": 0,
        "malformed_count": 0,
        "unlabeled_count": 0,
        "avg_ms": 0.0,
        "tokens_per_sec": 0.0,
        "saved_run_ids": [],
        "started_at_iso": None,
        "finished_at_iso": None,
        "error": None,
        "results": [],
    }


class StudioSlmRuntime:
    """Thread-safe hot-resident local GGUF runtime manager for Dataset Studio."""

    def __init__(
        self,
        repo_root: Path,
        *,
        models_dir: Path | None = None,
        model_factory: Callable[..., Any] | None = None,
        grammar_factory: Callable[[Path], Any] | None = None,
        enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.models_dir = (
            Path(models_dir).expanduser().resolve()
            if models_dir is not None
            else (self.repo_root / "MODELS").resolve()
        )
        self._model_factory = model_factory
        self._grammar_factory = grammar_factory
        self.enabled_profile_ids = tuple(enabled_profile_ids)

        self._state_lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._state: str = "idle"
        self._error: str | None = None
        self._model: Any = None
        self._loaded_info: dict[str, Any] | None = None

        self._job_state: dict[str, Any] | None = None
        self._job_predictions_by_format: dict[str, list[dict[str, Any]]] = {}
        self._job_meta: dict[str, Any] = {}
        self._job_cancel_event: threading.Event | None = None
        self._job_thread: threading.Thread | None = None

    def discover_models(self) -> list[dict[str, Any]]:
        """Auto-discover local ``*.gguf`` files in ``<repo_root>/MODELS``."""
        if not self.models_dir.is_dir():
            return []
        discovered: list[dict[str, Any]] = []
        for candidate in sorted(self.models_dir.rglob("*")):
            if not candidate.is_file() or candidate.suffix.casefold() != ".gguf":
                continue
            try:
                resolved = candidate.resolve()
                rel_to_models = resolved.relative_to(self.models_dir).as_posix()
            except ValueError:
                continue
            if resolved.is_relative_to(self.repo_root):
                rel_path = resolved.relative_to(self.repo_root).as_posix()
            else:
                rel_path = f"MODELS/{rel_to_models}"
            size_mb = round(resolved.stat().st_size / (1024.0 * 1024.0), 2)
            discovered.append(
                {
                    "name": rel_to_models,
                    "relative_path": rel_path,
                    "size_mb": size_mb,
                }
            )
        return discovered

    def default_prompts(self) -> dict[str, str]:
        """Return default Format A and Format B system prompt strings from ``configs/``."""
        prompt_a_path = (self.repo_root / FORMAT_A_PROMPT_PATH).resolve()
        prompt_b_path = (self.repo_root / FORMAT_B_PROMPT_PATH).resolve()
        if not prompt_a_path.is_file() or not prompt_b_path.is_file():
            raise SlmRuntimeError("default extractor prompt assets are unavailable")
        return {
            GroundingFormat.FORMAT_A_OFFSETS.value: prompt_a_path.read_text(encoding="utf-8"),
            GroundingFormat.FORMAT_B_TEXT_ONLY.value: prompt_b_path.read_text(encoding="utf-8"),
        }

    def _resolve_gguf_path(self, gguf_name: str) -> tuple[Path, str, str]:
        if not isinstance(gguf_name, str) or not gguf_name.strip():
            raise ValueError("gguf filename is required")
        cleaned = gguf_name.strip().replace("\\", "/")
        if cleaned.startswith("MODELS/"):
            cleaned = cleaned[len("MODELS/") :]
        if not cleaned or cleaned.startswith("/") or ".." in Path(cleaned).parts:
            raise ValueError("gguf path must stay within MODELS directory")
        candidate = (self.models_dir / cleaned).resolve()
        if not candidate.is_relative_to(self.models_dir):
            raise ValueError("gguf path must stay within MODELS directory")
        if candidate.suffix.casefold() != ".gguf" or not candidate.is_file():
            raise ValueError(f"GGUF model not found: {cleaned}")
        rel_name = candidate.relative_to(self.models_dir).as_posix()
        rel_path = (
            candidate.relative_to(self.repo_root).as_posix()
            if candidate.is_relative_to(self.repo_root)
            else f"MODELS/{rel_name}"
        )
        return candidate, rel_name, rel_path

    def _is_job_running_locked(self) -> bool:
        return self._job_state is not None and self._job_state.get("status") == "running"

    def _release_model_locked(self) -> None:
        prior = self._model
        self._model = None
        self._loaded_info = None
        if prior is not None:
            close_fn = getattr(prior, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            del prior
            gc.collect()

    def _get_llama_factories(
        self, *, need_model: bool, need_grammar: bool
    ) -> tuple[Callable[..., Any] | None, Callable[[Path], Any] | None]:
        active_model_factory = self._model_factory if need_model else None
        active_grammar_factory = self._grammar_factory if need_grammar else None
        if (need_model and active_model_factory is None) or (
            need_grammar and active_grammar_factory is None
        ):
            try:
                llama_module = importlib.import_module("llama_cpp")
            except ImportError as exc:
                raise SlmRuntimeError("local llama-cpp-python runtime is unavailable") from exc
            if need_model and active_model_factory is None:
                active_model_factory = getattr(llama_module, "Llama")
            if need_grammar and active_grammar_factory is None:
                grammar_cls = getattr(llama_module, "LlamaGrammar")

                def _load_grammar(path: Path) -> Any:
                    return grammar_cls.from_file(str(path))

                active_grammar_factory = _load_grammar
        return active_model_factory, active_grammar_factory

    def status(self) -> dict[str, Any]:
        """Return current loaded model status."""
        with self._state_lock:
            info = dict(self._loaded_info) if self._loaded_info is not None else None
            return {
                "state": self._state,
                "loaded": self._model is not None and info is not None,
                "model_name": info["model_name"] if info else None,
                "gguf": info["gguf"] if info else None,
                "relative_path": info["relative_path"] if info else None,
                "size_mb": info["size_mb"] if info else None,
                "gguf_sha256": info["gguf_sha256"] if info else None,
                "n_ctx": info["n_ctx"] if info else None,
                "n_gpu_layers": info["n_gpu_layers"] if info else None,
                "seed": info["seed"] if info else None,
                "error": self._error,
            }

    def full_status(self) -> dict[str, Any]:
        """Return models list, loaded runtime status, default prompts, and active/last job summary."""
        return {
            "models": self.discover_models(),
            "runtime": self.status(),
            "default_prompts": self.default_prompts(),
            "job": self.get_job_summary(),
        }

    def load(
        self,
        gguf_name: str,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Load one local GGUF into RAM/VRAM, cleanly unloading any prior model first."""
        if int(n_ctx) <= 0:
            raise ValueError("n_ctx must be positive")
        model_path, rel_name, rel_path = self._resolve_gguf_path(gguf_name)

        with self._state_lock:
            if self._is_job_running_locked() or self._state in {"loading", "running"}:
                raise SlmBusyError("SLM runtime is currently busy")
            self._state = "loading"
            self._error = None

        with self._infer_lock:
            with self._state_lock:
                self._release_model_locked()
            try:
                model_factory, _ = self._get_llama_factories(need_model=True, need_grammar=False)
                assert model_factory is not None
                size_mb = round(model_path.stat().st_size / (1024.0 * 1024.0), 2)
                gguf_sha = file_sha256(model_path)
                loaded_model = model_factory(
                    model_path=str(model_path),
                    n_ctx=int(n_ctx),
                    n_gpu_layers=int(n_gpu_layers),
                    seed=int(seed),
                    verbose=False,
                )
            except SlmRuntimeError as exc:
                with self._state_lock:
                    self._state = "error"
                    self._error = str(exc)
                raise
            except Exception as exc:
                with self._state_lock:
                    self._state = "error"
                    self._error = "local GGUF runtime initialization failed"
                raise SlmRuntimeError("local GGUF runtime initialization failed") from exc

            with self._state_lock:
                self._model = loaded_model
                self._loaded_info = {
                    "model_name": model_path.stem,
                    "gguf": rel_name,
                    "model_path": str(model_path),
                    "relative_path": rel_path,
                    "size_mb": size_mb,
                    "gguf_sha256": gguf_sha,
                    "n_ctx": int(n_ctx),
                    "n_gpu_layers": int(n_gpu_layers),
                    "seed": int(seed),
                }
                self._state = "idle"
                self._error = None
        return self.status()

    def unload(self) -> dict[str, Any]:
        """Unload the currently resident GGUF model cleanly."""
        with self._state_lock:
            if self._is_job_running_locked() or self._state in {"loading", "running"}:
                raise SlmBusyError("SLM runtime is currently busy")
        with self._infer_lock:
            with self._state_lock:
                self._release_model_locked()
                self._state = "idle"
                self._error = None
        return self.status()

    def _require_loaded_model_locked(self) -> tuple[Any, dict[str, Any]]:
        if self._model is None or self._loaded_info is None:
            raise SlmNotLoadedError("no SLM model is currently loaded")
        return self._model, dict(self._loaded_info)

    def _build_grammar(self, fmt: GroundingFormat, *, grammar_enabled: bool) -> Any:
        if not grammar_enabled:
            return None
        _, grammar_path = _format_assets(self.repo_root, fmt)
        _, grammar_factory = self._get_llama_factories(need_model=False, need_grammar=True)
        assert grammar_factory is not None
        return grammar_factory(grammar_path)

    def _evaluate_row_for_format(
        self,
        source_row: Mapping[str, Any],
        *,
        fmt: GroundingFormat,
        model: Any,
        model_info: Mapping[str, Any],
        grammar: Any,
        prompt_text: str,
        max_tokens: int,
        analyzers: dict[str, tuple[CurrencyContext, DeterministicSmsAnalyzer]],
        operation_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Run advisory analyzer + model inference + strict validation for one row and format.

        Returns ``(xray_result, benchmark_prediction_or_none)``.
        """
        source_id = str(source_row["source_id"])
        message = str(source_row.get("text") or "")
        primary_currency = str(source_row.get("primary_currency") or "INR").upper()
        source_channel = str(source_row.get("source_channel") or "sms")
        is_from_me = bool(source_row.get("is_from_me", False))

        if "prefilter_decision" in source_row and "prefilter_reason" in source_row:
            pf_decision = str(source_row["prefilter_decision"])
            pf_reason = str(source_row["prefilter_reason"])
        elif is_from_me:
            pf_decision = "exclude"
            pf_reason = "outgoing"
        else:
            pf = prefilter(message)
            pf_decision = pf.decision
            pf_reason = pf.reason
        prefilter_excluded = is_from_me or pf_decision != "pass"

        raw_sender = (
            source_row.get("sender_family")
            or source_row.get("source_app_display_name")
            or source_row.get("sender")
            or "unknown"
        )
        sender_fam = normalize_sender_family(str(raw_sender))

        if primary_currency not in analyzers:
            ctx = CurrencyContext(primary_currency, self.enabled_profile_ids)
            analyzers[primary_currency] = (
                ctx,
                DeterministicSmsAnalyzer(ctx, analysis_contract=ANALYSIS_CONTRACT_V3),
            )
        currency_ctx, analyzer = analyzers[primary_currency]
        analysis = analyzer.analyze(
            message,
            operation_id=operation_id,
            operation_config_hash=currency_ctx.config_hash,
        )
        advisory_summary = _build_advisory_summary(analysis)
        extractor_input = build_extractor_input(
            message,
            analysis,
            sender_family=sender_fam,
            primary_currency=primary_currency,
            enabled_profile_ids=self.enabled_profile_ids,
            source_channel=source_channel,
            source_app_id=source_row.get("source_app_id"),
            source_app_display_name=source_row.get("source_app_display_name"),
        )
        user_payload = json.dumps(extractor_input, ensure_ascii=False, separators=(",", ":"))

        gold_dict = _extract_gold_target(source_row)
        is_labeled = gold_dict is not None
        gold_parsed: ExtractionResult | None = None
        if is_labeled and gold_dict is not None:
            gold_parsed = _parse_gold_target(
                gold_dict,
                message,
                primary_currency=primary_currency,
                enabled_profile_ids=self.enabled_profile_ids,
            )

        if grammar is not None and callable(getattr(grammar, "reset", None)):
            grammar.reset()

        started = time.perf_counter()
        raw_output: str | None = None
        finish_reason = "error"
        prompt_tokens = 0
        completion_tokens = 0
        runtime_failed = False

        try:
            response = model.create_chat_completion(
                messages=[
                    {"role": "system", "content": prompt_text},
                    {"role": "user", "content": user_payload},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                grammar=grammar,
                seed=int(model_info.get("seed", 0)),
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            raw_output, finish_reason, prompt_tokens, completion_tokens = _extract_chat_response(
                response
            )
        except Exception:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            runtime_failed = True

        tokens_per_sec = (
            round(completion_tokens / (latency_ms / 1000.0), 4)
            if latency_ms > 0.0 and completion_tokens > 0
            else 0.0
        )

        decision: str
        parsed_payload: dict[str, Any] | None = None
        draft_label: dict[str, Any] | None = None
        effective_result: ExtractionResult | None = None
        strict_valid = False
        span_offset_error = False
        reason_code: str | None = None

        if runtime_failed:
            decision = "runtime_failure"
            reason_code = "runtime_failure"
        elif finish_reason == "length":
            decision = "runtime_failure"
            reason_code = "runtime_output_truncated"
        elif fmt == GroundingFormat.FORMAT_A_OFFSETS:
            assert raw_output is not None
            ev = evaluate_format_a_extraction(
                raw_output,
                message,
                primary_currency=primary_currency,
                enabled_profile_ids=self.enabled_profile_ids,
            )
            effective_result = ev["result_strict"] or ev["result_relaxed"]
            span_offset_error = bool(ev["span_offset_error"])
            if effective_result is None:
                reason_code = ev["reason_code"] or ev["reason_code_relaxed"] or "extractor_malformed_json"
                decision = (
                    "runtime_failure" if str(reason_code).startswith("runtime_") else "malformed"
                )
            else:
                decision = effective_result.decision
                strict_valid = bool(ev["valid_strict"])
                reason_code = ev["reason_code"]
                try:
                    decoded = json.loads(raw_output)
                    if isinstance(decoded, Mapping):
                        parsed_payload = dict(decoded)
                except ValueError:
                    parsed_payload = None
                if strict_valid and parsed_payload is not None:
                    draft_label = dict(parsed_payload)
                elif parsed_payload is not None:
                    try:
                        projected = project_target_to_format_b(parsed_payload)
                        _, resolved_draft = resolve_text_only_extraction(
                            json.dumps(projected, ensure_ascii=False, separators=(",", ":")),
                            message,
                            primary_currency=primary_currency,
                            enabled_profile_ids=self.enabled_profile_ids,
                        )
                        draft_label = resolved_draft
                    except (ExtractionValidationError, ValueError):
                        draft_label = None
        else:
            assert raw_output is not None
            try:
                parsed_b, resolved_payload = resolve_text_only_extraction(
                    raw_output,
                    message,
                    primary_currency=primary_currency,
                    enabled_profile_ids=self.enabled_profile_ids,
                )
                effective_result = parsed_b
                decision = parsed_b.decision
                strict_valid = True
                parsed_payload = dict(resolved_payload)
                draft_label = dict(resolved_payload)
            except ExtractionValidationError as exc:
                reason_code = exc.reason_code
                decision = "runtime_failure" if reason_code.startswith("runtime_") else "malformed"

        field_matches: dict[str, bool] | None = None
        strict_exact_match: bool | None = None
        resolved_span_exact_match: bool | None = None
        error_type: str | None = None

        if is_labeled and gold_parsed is not None:
            if effective_result is not None:
                resolved_exact = _results_semantically_equal(effective_result, gold_parsed)
                strict_exact = strict_valid and resolved_exact
                field_matches = _field_matches(effective_result, gold_parsed)
            else:
                resolved_exact = False
                strict_exact = False
                field_matches = _field_matches(None, gold_parsed)
            strict_exact_match = strict_exact
            resolved_span_exact_match = resolved_exact
            error_type = _classify_error_type(
                gold_decision=gold_parsed.decision,
                predicted_decision=decision,
                strict_exact_match=strict_exact,
                resolved_span_exact_match=resolved_exact,
                span_offset_error=span_offset_error,
            )
        elif decision in {"malformed", "runtime_failure"}:
            error_type = decision

        draft_tokens = _draft_tokens_from_target(message, draft_label)

        xray_result = {
            "format": fmt.value,
            "decision": decision,
            "parsed_payload": parsed_payload,
            "draft_label": draft_label,
            "draft_tokens": draft_tokens,
            "field_matches": field_matches,
            "strict_exact_match": strict_exact_match,
            "resolved_span_exact_match": resolved_span_exact_match,
            "span_offset_error": span_offset_error,
            "error_type": error_type,
            "raw_output": raw_output,
            "advisory_summary": advisory_summary,
            "reason_code": reason_code,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": tokens_per_sec,
            "finish_reason": finish_reason,
            "prefilter_decision": pf_decision,
            "prefilter_reason": pf_reason,
            "prefilter_excluded": prefilter_excluded,
            "is_labeled": is_labeled,
        }

        bench_pred: dict[str, Any] | None = None
        if is_labeled and gold_parsed is not None and gold_dict is not None:
            fm = field_matches or {
                "amount_currency_match": False,
                "direction_match": False,
                "account_match": False,
                "counterparty_match": False,
            }
            bench_pred = {
                "row_id": source_id,
                "source_id": source_id,
                "source_channel": source_channel,
                "category": source_row.get("category"),
                "macro_group": source_row.get("macro_group"),
                "gold_decision": gold_parsed.decision,
                "predicted_decision": decision,
                "gold": dict(gold_dict),
                "predicted": dict(parsed_payload) if parsed_payload is not None else None,
                "raw_output": raw_output,
                "prefilter_excluded": False,
                "prefilter_reason": None,
                "model_invoked": True,
                "strict_exact_match": bool(strict_exact_match),
                "resolved_span_exact_match": bool(resolved_span_exact_match),
                "is_exact_match": bool(strict_exact_match),
                "is_strict_coord_match": bool(strict_exact_match),
                "amount_currency_match": bool(fm["amount_currency_match"]),
                "direction_match": bool(fm["direction_match"]),
                "account_match": bool(fm["account_match"]),
                "counterparty_match": bool(fm["counterparty_match"]),
                "span_offset_error": span_offset_error,
                "error_type": error_type,
                "reason_code": reason_code,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "details": {
                    "prefilter_excluded": False,
                    "prefilter_reason": None,
                    "resolved_span_exact_match": bool(resolved_span_exact_match),
                    "amount_currency_match": bool(fm["amount_currency_match"]),
                    "direction_match": bool(fm["direction_match"]),
                    "account_match": bool(fm["account_match"]),
                    "counterparty_match": bool(fm["counterparty_match"]),
                    "prompt_tokens": prompt_tokens,
                },
            }

        return xray_result, bench_pred

    def run_sample(
        self,
        source_row: Mapping[str, Any],
        *,
        fmt: str | Sequence[str] | GroundingFormat = "both",
        grammar_enabled: bool = True,
        system_prompt: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Level 1 single-sample X-Ray runner (works on labeled, unlabeled, and prefilter-excluded rows)."""
        if int(max_tokens) <= 0:
            raise ValueError("max_tokens must be positive")
        canonical_formats = _parse_formats(fmt)
        defaults = self.default_prompts()

        with self._state_lock:
            if self._is_job_running_locked() or self._state in {"loading", "running"}:
                raise SlmBusyError("SLM runtime is currently busy")
            model, model_info = self._require_loaded_model_locked()
            self._state = "running"

        try:
            with self._infer_lock:
                analyzers: dict[str, tuple[CurrencyContext, DeterministicSmsAnalyzer]] = {}
                per_format: dict[str, dict[str, Any]] = {}
                advisory_summary: dict[str, Any] | None = None
                pf_decision = "pass"
                pf_reason = "passed"
                pf_excluded = False

                for active_fmt in canonical_formats:
                    prompt_text, _ = _resolve_prompt_override(
                        system_prompt, active_fmt, defaults[active_fmt.value]
                    )
                    grammar = self._build_grammar(active_fmt, grammar_enabled=bool(grammar_enabled))
                    xray, _ = self._evaluate_row_for_format(
                        source_row,
                        fmt=active_fmt,
                        model=model,
                        model_info=model_info,
                        grammar=grammar,
                        prompt_text=prompt_text,
                        max_tokens=int(max_tokens),
                        analyzers=analyzers,
                        operation_id=f"studio-xray:{source_row['source_id']}:{active_fmt.value}",
                    )
                    per_format[active_fmt.value] = xray
                    advisory_summary = xray["advisory_summary"]
                    pf_decision = xray["prefilter_decision"]
                    pf_reason = xray["prefilter_reason"]
                    pf_excluded = xray["prefilter_excluded"]
        finally:
            with self._state_lock:
                if self._state == "running":
                    self._state = "idle"

        gold_dict = _extract_gold_target(source_row)
        return {
            "source_id": str(source_row["source_id"]),
            "model_name": model_info["model_name"],
            "grammar_enabled": bool(grammar_enabled),
            "max_tokens": int(max_tokens),
            "is_labeled": gold_dict is not None,
            "gold": dict(gold_dict) if gold_dict is not None else None,
            "prefilter_decision": pf_decision,
            "prefilter_reason": pf_reason,
            "prefilter_excluded": pf_excluded,
            "advisory_summary": advisory_summary,
            "formats": [f.value for f in canonical_formats],
            "results": per_format,
        }

    def _job_snapshot_locked(self, *, include_results: bool) -> dict[str, Any]:
        if self._job_state is None:
            payload = _idle_job_payload()
            if not include_results:
                payload.pop("results", None)
            return payload
        snap = {
            key: (list(val) if isinstance(val, list) else val)
            for key, val in self._job_state.items()
            if key != "results"
        }
        if include_results:
            snap["results"] = list(self._job_state["results"])
        return snap

    def get_job(self) -> dict[str, Any]:
        """Return full live job status, counters, and completed row results."""
        with self._state_lock:
            return self._job_snapshot_locked(include_results=True)

    def get_job_summary(self) -> dict[str, Any] | None:
        """Return lightweight job summary (without ``results``) or ``None`` if no job has run."""
        with self._state_lock:
            if self._job_state is None:
                return None
            return self._job_snapshot_locked(include_results=False)

    def stop_job(self) -> dict[str, Any]:
        """Signal the active background job to stop cleanly between alerts."""
        with self._state_lock:
            if self._job_cancel_event is not None and self._is_job_running_locked():
                self._job_cancel_event.set()
            return self._job_snapshot_locked(include_results=False)

    def wait_for_job(self, timeout: float | None = None) -> dict[str, Any]:
        """Block until the current background job thread exits (useful in tests)."""
        thread = self._job_thread
        if thread is not None:
            thread.join(timeout=timeout)
        return self.get_job()

    def _persist_job_predictions_locked(
        self,
        store: StudioStore,
        *,
        job_status: str,
        dataset_source: str,
        split_name: str | None,
    ) -> dict[str, Any]:
        meta = dict(self._job_meta)
        model_info = meta["model_info"]
        preds_by_fmt = {
            fmt_val: list(preds)
            for fmt_val, preds in self._job_predictions_by_format.items()
            if preds
        }
        if not preds_by_fmt:
            raise SlmRuntimeError("no completed labeled predictions to save")

        saved_run_ids: list[str] = []
        saved_runs: list[dict[str, Any]] = []
        persisted_status = "completed" if job_status == "completed" else "interrupted"

        for fmt_val, predictions in preds_by_fmt.items():
            created_at = _utc_now_iso()
            fingerprint = object_sha256(
                [
                    {
                        "source_id": p["source_id"],
                        "format": fmt_val,
                    }
                    for p in predictions
                ]
            )
            run_seed = object_sha256(
                {
                    "created_at": created_at,
                    "gguf_sha256": model_info["gguf_sha256"],
                    "format": fmt_val,
                    "source": dataset_source,
                    "dataset_fingerprint": fingerprint,
                    "time_ns": time.time_ns(),
                }
            )[:12]
            run_id = f"bench-{fmt_val}-{run_seed}"
            metrics = compute_benchmark_metrics(
                predictions, gguf_size_mb=float(model_info["size_mb"])
            )
            prompt_meta = meta["prompts_meta"][fmt_val]
            config_meta = {
                "n_ctx": model_info["n_ctx"],
                "n_gpu_layers": model_info["n_gpu_layers"],
                "seed": model_info["seed"],
                "max_tokens": meta["max_tokens"],
                "temperature": 0.0,
                "grammar_enabled": meta["grammar_enabled"],
                "apply_prefilter": True,
                "prefilter_policy": PREFILTER_POLICY_ID,
                "enabled_profile_ids": list(self.enabled_profile_ids),
                "prompt_path": prompt_meta["prompt_path"],
                "prompt_sha256": prompt_meta["prompt_sha256"],
                "custom_prompt_used": prompt_meta["custom_prompt_used"],
                "grammar_sha256": prompt_meta["grammar_sha256"],
            }
            aggregate_report = {
                "contract": BENCHMARK_REPORT_CONTRACT,
                "run_id": run_id,
                "created_at": created_at,
                "status": persisted_status,
                "model_name": model_info["model_name"],
                "gguf_sha256": model_info["gguf_sha256"],
                "gguf_size_mb": model_info["size_mb"],
                "grounding_format": fmt_val,
                "dataset_source": dataset_source,
                "dataset_fingerprint": fingerprint,
                "total_rows": meta["row_count"],
                "completed_rows": len(predictions),
                "config": config_meta,
                "metrics": metrics,
            }
            report_path = _write_aggregate_safe_report(
                self.repo_root, run_id=run_id, report=aggregate_report
            )
            run_record = {
                "run_id": run_id,
                "created_at": created_at,
                "created_at_iso": created_at,
                "status": persisted_status,
                "model_name": model_info["model_name"],
                "model_path": model_info["gguf"],
                "gguf_path": model_info["gguf"],
                "gguf_sha256": model_info["gguf_sha256"],
                "gguf_size_mb": model_info["size_mb"],
                "grounding_format": fmt_val,
                "dataset_source": dataset_source,
                "split": split_name,
                "dataset_fingerprint": fingerprint,
                "row_count": len(predictions),
                "total_rows": meta["row_count"],
                "completed_rows": len(predictions),
                "config": config_meta,
                "metrics": metrics,
                "report_path": report_path,
            }
            store.save_benchmark_run(run_record, predictions)
            saved_run_ids.append(run_id)
            saved_runs.append({**aggregate_report, "report_path": report_path})

        if self._job_state is not None:
            self._job_state["saved_run_ids"] = list(saved_run_ids)
        return {"saved_run_ids": saved_run_ids, "runs": saved_runs}

    def save_job_to_benchmarks(self, store: StudioStore) -> dict[str, Any]:
        """Persist completed labeled predictions from the last finished job into SQLite + report.json."""
        with self._state_lock:
            if self._job_state is None:
                raise SlmRuntimeError("no completed SLM job to save")
            if self._is_job_running_locked():
                raise SlmBusyError("cannot save while SLM job is still running")
            kind = str(self._job_state.get("kind") or "slice")
            dataset_source = "studio-test" if kind == "benchmark" else "studio-slice"
            split_name = self._job_meta.get("split_name")
            return self._persist_job_predictions_locked(
                store,
                job_status=str(self._job_state.get("status") or "completed"),
                dataset_source=dataset_source,
                split_name=split_name,
            )

    def _start_async_job(
        self,
        *,
        kind: str,
        store: StudioStore,
        rows: list[dict[str, Any]],
        eligible_count: int,
        skipped_excluded_count: int,
        canonical_formats: tuple[GroundingFormat, ...],
        grammar_enabled: bool,
        system_prompt: str | Mapping[str, Any] | None,
        max_tokens: int,
        split_name: str | None,
        auto_save: bool,
    ) -> dict[str, Any]:
        defaults = self.default_prompts()
        prompts_by_fmt: dict[GroundingFormat, str] = {}
        prompts_meta: dict[str, dict[str, Any]] = {}
        for active_fmt in canonical_formats:
            prompt_path, grammar_path = _format_assets(self.repo_root, active_fmt)
            prompt_text, custom_used = _resolve_prompt_override(
                system_prompt, active_fmt, defaults[active_fmt.value]
            )
            prompts_by_fmt[active_fmt] = prompt_text
            prompts_meta[active_fmt.value] = {
                "prompt_path": (
                    prompt_path.relative_to(self.repo_root).as_posix()
                    if prompt_path.is_relative_to(self.repo_root)
                    else prompt_path.name
                ),
                "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
                "custom_prompt_used": custom_used,
                "grammar_sha256": file_sha256(grammar_path),
            }

        with self._state_lock:
            if self._is_job_running_locked() or self._state in {"loading", "running"}:
                raise SlmBusyError("an SLM job is already running")
            model, model_info = self._require_loaded_model_locked()
            self._state = "running"

            job_id = f"job-{kind}-{uuid.uuid4().hex[:12]}"
            cancel_event = threading.Event()
            self._job_cancel_event = cancel_event
            self._job_predictions_by_format = {f.value: [] for f in canonical_formats}
            self._job_meta = {
                "model_info": model_info,
                "grammar_enabled": bool(grammar_enabled),
                "max_tokens": int(max_tokens),
                "row_count": len(rows),
                "split_name": split_name,
                "prompts_meta": prompts_meta,
            }
            self._job_state = {
                "job_id": job_id,
                "kind": kind,
                "status": "running",
                "model_name": model_info["model_name"],
                "formats": [f.value for f in canonical_formats],
                "grammar_enabled": bool(grammar_enabled),
                "max_tokens": int(max_tokens),
                "eligible_count": int(eligible_count),
                "skipped_excluded_count": int(skipped_excluded_count),
                "row_count": len(rows),
                "total": len(rows) * len(canonical_formats),
                "completed": 0,
                "exact_count": 0,
                "mismatch_count": 0,
                "malformed_count": 0,
                "unlabeled_count": 0,
                "avg_ms": 0.0,
                "tokens_per_sec": 0.0,
                "saved_run_ids": [],
                "started_at_iso": _utc_now_iso(),
                "finished_at_iso": None,
                "error": None,
                "results": [],
            }
            initial_snapshot = self._job_snapshot_locked(include_results=True)

            def _worker() -> None:
                total_latency_ms = 0.0
                total_completion_tokens = 0
                analyzers: dict[str, tuple[CurrencyContext, DeterministicSmsAnalyzer]] = {}
                final_status = "completed"
                error_msg: str | None = None

                try:
                    with self._infer_lock:
                        grammars = {
                            f: self._build_grammar(f, grammar_enabled=bool(grammar_enabled))
                            for f in canonical_formats
                        }
                        for active_fmt in canonical_formats:
                            if cancel_event.is_set():
                                final_status = "stopped"
                                break
                            prompt_text = prompts_by_fmt[active_fmt]
                            grammar = grammars[active_fmt]
                            for row in rows:
                                if cancel_event.is_set():
                                    final_status = "stopped"
                                    break
                                xray, bench_pred = self._evaluate_row_for_format(
                                    row,
                                    fmt=active_fmt,
                                    model=model,
                                    model_info=model_info,
                                    grammar=grammar,
                                    prompt_text=prompt_text,
                                    max_tokens=int(max_tokens),
                                    analyzers=analyzers,
                                    operation_id=f"studio-job:{job_id}:{row['source_id']}:{active_fmt.value}",
                                )
                                total_latency_ms += float(xray["latency_ms"])
                                total_completion_tokens += int(xray["completion_tokens"])
                                row_summary = {
                                    "source_id": str(row["source_id"]),
                                    "category": row.get("category"),
                                    "macro_group": row.get("macro_group"),
                                    "source_channel": str(row.get("source_channel") or "sms"),
                                    "gold_decision": (
                                        bench_pred["gold_decision"]
                                        if bench_pred is not None
                                        else None
                                    ),
                                    **{k: v for k, v in xray.items() if k != "advisory_summary"},
                                }
                                with self._state_lock:
                                    assert self._job_state is not None
                                    self._job_state["completed"] += 1
                                    completed_n = self._job_state["completed"]
                                    if xray["decision"] in {"malformed", "runtime_failure"}:
                                        self._job_state["malformed_count"] += 1
                                    if not xray["is_labeled"]:
                                        self._job_state["unlabeled_count"] += 1
                                    elif xray["strict_exact_match"]:
                                        self._job_state["exact_count"] += 1
                                    elif xray["decision"] not in {"malformed", "runtime_failure"}:
                                        self._job_state["mismatch_count"] += 1
                                    self._job_state["avg_ms"] = round(
                                        total_latency_ms / max(1, completed_n), 4
                                    )
                                    self._job_state["tokens_per_sec"] = (
                                        round(
                                            total_completion_tokens / (total_latency_ms / 1000.0), 4
                                        )
                                        if total_latency_ms > 0.0 and total_completion_tokens > 0
                                        else 0.0
                                    )
                                    self._job_state["results"].append(row_summary)
                                    if bench_pred is not None:
                                        self._job_predictions_by_format[active_fmt.value].append(
                                            bench_pred
                                        )
                            if final_status == "stopped":
                                break
                except Exception:
                    final_status = "failed"
                    error_msg = "SLM background job failed"
                finally:
                    with self._state_lock:
                        assert self._job_state is not None
                        self._job_state["status"] = final_status
                        self._job_state["error"] = error_msg
                        self._job_state["finished_at_iso"] = _utc_now_iso()
                        if auto_save and any(self._job_predictions_by_format.values()):
                            try:
                                self._persist_job_predictions_locked(
                                    store,
                                    job_status=final_status,
                                    dataset_source="studio-test",
                                    split_name="test",
                                )
                            except Exception:
                                if self._job_state["error"] is None:
                                    self._job_state["error"] = "failed to persist benchmark run"
                        if self._state == "running":
                            self._state = "idle"

            thread = threading.Thread(target=_worker, name=job_id, daemon=True)
            self._job_thread = thread
            thread.start()
            return initial_snapshot

    def start_slice_job(
        self,
        store: StudioStore,
        *,
        filters: Mapping[str, Any] | None = None,
        limit: int | None = None,
        fmt: str | Sequence[str] | GroundingFormat = "format_a_offsets",
        grammar_enabled: bool = True,
        system_prompt: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Level 2 async Slice runner over Explorer filters (always skipping prefilter-excluded rows)."""
        if int(max_tokens) <= 0:
            raise ValueError("max_tokens must be positive")
        if limit is not None and int(limit) <= 0:
            raise ValueError("limit must be a positive integer or null")
        canonical_formats = _parse_formats(fmt)
        flt = dict(filters or {})
        slice_data = store.query_slice_rows(
            macro_group=flt.get("macro_group") or None,
            category=flt.get("category") or None,
            split=flt.get("split") or None,
            source_channel=flt.get("source_channel") or flt.get("channel") or None,
            sender_family=flt.get("sender_family") or None,
            received_month=flt.get("received_month") or None,
            dataset_origin=flt.get("dataset_origin") or flt.get("origin") or None,
            labeled=flt.get("labeled"),
            representatives_only=bool(flt.get("representatives_only", False)),
            search=flt.get("search") or None,
            limit=int(limit) if limit is not None else None,
        )
        rows = slice_data["items"]
        if not rows:
            raise SlmRuntimeError("no SLM-eligible rows match the current slice filters")

        return self._start_async_job(
            kind="slice",
            store=store,
            rows=rows,
            eligible_count=slice_data["eligible_count"],
            skipped_excluded_count=slice_data["skipped_excluded_count"],
            canonical_formats=canonical_formats,
            grammar_enabled=bool(grammar_enabled),
            system_prompt=system_prompt,
            max_tokens=int(max_tokens),
            split_name=str(flt["split"]) if flt.get("split") else None,
            auto_save=False,
        )

    def start_benchmark_job(
        self,
        store: StudioStore,
        *,
        fmt: str | Sequence[str] | GroundingFormat = "both",
        grammar_enabled: bool = True,
        system_prompt: str | Mapping[str, Any] | None = None,
        max_tokens: int = 512,
    ) -> dict[str, Any]:
        """Level 3 async Official ``studio-test`` benchmark runner (fail-closed on split isolation)."""
        if int(max_tokens) <= 0:
            raise ValueError("max_tokens must be positive")
        canonical_formats = _parse_formats(fmt)

        isolation = verify_split_isolation(store)
        if not isolation.get("ok", False):
            raise SlmRuntimeError("studio split isolation verification failed")

        rows = list(store.iter_labeled_rows(split="test"))
        if not rows:
            raise SlmRuntimeError("studio test split has no labeled rows")

        return self._start_async_job(
            kind="benchmark",
            store=store,
            rows=rows,
            eligible_count=len(rows),
            skipped_excluded_count=0,
            canonical_formats=canonical_formats,
            grammar_enabled=bool(grammar_enabled),
            system_prompt=system_prompt,
            max_tokens=int(max_tokens),
            split_name="test",
            auto_save=True,
        )
