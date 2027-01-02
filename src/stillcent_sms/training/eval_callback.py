"""Aggregate-only greedy validation evaluation callback using extractor + benchmark metrics."""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from stillcent_sms.benchmark.formats import (
    GroundingFormat,
    evaluate_format_a_extraction,
    normalize_grounding_format,
    resolve_text_only_extraction,
)
from stillcent_sms.benchmark.metrics import compute_benchmark_metrics
from stillcent_sms.extractor import (
    ExtractionResult,
    ExtractionValidationError,
    parse_and_normalize_extraction,
)
from stillcent_sms.prefilter import prefilter

from .config import ChatTemplateConfig
from .dataset import format_chat_example
from .wandb_logger import SafeWandbLogger, flatten_benchmark_metrics

GenerateFn = Callable[[Sequence[Mapping[str, str]]], str | tuple[str, int, int]]


def _parse_gold_for_eval(
    row: Mapping[str, Any],
    *,
    source_text: str,
    primary_currency: str,
    enabled_profile_ids: tuple[str, ...],
) -> ExtractionResult:
    gold = row.get("target_format_a") or row.get("gold")
    if isinstance(gold, Mapping):
        raw_gold = json.dumps(dict(gold), ensure_ascii=False, separators=(",", ":"))
        try:
            return parse_and_normalize_extraction(
                raw_gold,
                source_text,
                primary_currency=primary_currency,
                enabled_profile_ids=enabled_profile_ids,
                strict_span_coordinates=True,
            )
        except ExtractionValidationError:
            return parse_and_normalize_extraction(
                raw_gold,
                source_text,
                primary_currency=primary_currency,
                enabled_profile_ids=enabled_profile_ids,
                strict_span_coordinates=False,
            )

    gold_b = row.get("target_format_b") or row.get("target")
    if isinstance(gold_b, Mapping):
        raw_b = json.dumps(dict(gold_b), ensure_ascii=False, separators=(",", ":"))
        parsed_b, _ = resolve_text_only_extraction(
            raw_b,
            source_text,
            primary_currency=primary_currency,
            enabled_profile_ids=enabled_profile_ids,
        )
        return parsed_b

    raise ValueError("validation row is missing a gold target mapping")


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


def _field_matches(pred: ExtractionResult | None, gold: ExtractionResult) -> dict[str, bool]:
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


def _extract_prompt_messages(
    row: Mapping[str, Any], fmt: GroundingFormat
) -> list[dict[str, str]]:
    msg_key = (
        "messages_format_a"
        if fmt == GroundingFormat.FORMAT_A_OFFSETS
        else "messages_format_b"
    )
    raw_msgs = row.get(msg_key) or row.get("messages")
    if not isinstance(raw_msgs, Sequence) or len(raw_msgs) < 2:
        raise ValueError(f"validation row is missing {msg_key!r}")
    prompt_msgs = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in raw_msgs
        if isinstance(m, Mapping) and m.get("role") != "assistant"
    ]
    if not prompt_msgs:
        raise ValueError("validation row has no prompt messages")
    return prompt_msgs


def evaluate_val_predictions(
    rows: Sequence[Mapping[str, Any]],
    generate_fn: GenerateFn,
    *,
    grounding_format: str | GroundingFormat = GroundingFormat.FORMAT_B_TEXT_ONLY,
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
    apply_prefilter: bool = False,
) -> dict[str, Any]:
    """Run greedy validation evaluation and return aggregate-only benchmark metrics.

    Never returns raw SMS text, sender IDs, or per-row predictions.
    """

    fmt = normalize_grounding_format(grounding_format)
    scored_records: list[dict[str, Any]] = []

    for row in rows:
        extractor_input = row.get("extractor_input")
        if not isinstance(extractor_input, Mapping):
            extractor_input = {}
        source_text = str(
            extractor_input.get("message") or row.get("text") or row.get("message") or ""
        )
        primary_currency = str(
            extractor_input.get("primary_currency") or row.get("primary_currency") or "INR"
        ).upper()
        source_channel = str(
            row.get("source_channel") or extractor_input.get("source_channel") or "sms"
        )
        macro_group = row.get("macro_group") if isinstance(row.get("macro_group"), str) else None

        gold_parsed = _parse_gold_for_eval(
            row,
            source_text=source_text,
            primary_currency=primary_currency,
            enabled_profile_ids=enabled_profile_ids,
        )

        started = time.perf_counter()
        if apply_prefilter:
            pf = prefilter(source_text)
            if pf.decision == "exclude":
                latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
                exact = _results_semantically_equal(ExtractionResult("none"), gold_parsed)
                scored_records.append(
                    {
                        "gold_decision": gold_parsed.decision,
                        "predicted_decision": "none",
                        "macro_group": macro_group,
                        "source_channel": source_channel,
                        "prefilter_excluded": True,
                        "model_invoked": False,
                        "strict_exact_match": exact,
                        "resolved_span_exact_match": exact,
                        "amount_currency_match": False,
                        "direction_match": False,
                        "account_match": False,
                        "counterparty_match": False,
                        "span_offset_error": False,
                        "reason_code": None,
                        "latency_ms": latency_ms,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
                )
                continue

        prompt_messages = _extract_prompt_messages(row, fmt)
        try:
            gen_out = generate_fn(prompt_messages)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            if isinstance(gen_out, tuple):
                raw_output, prompt_tokens, completion_tokens = (
                    str(gen_out[0]),
                    int(gen_out[1]),
                    int(gen_out[2]),
                )
            else:
                raw_output, prompt_tokens, completion_tokens = str(gen_out), 0, 0
        except Exception:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 4)
            scored_records.append(
                {
                    "gold_decision": gold_parsed.decision,
                    "predicted_decision": "runtime_failure",
                    "macro_group": macro_group,
                    "source_channel": source_channel,
                    "prefilter_excluded": False,
                    "model_invoked": True,
                    "strict_exact_match": False,
                    "resolved_span_exact_match": False,
                    "amount_currency_match": False,
                    "direction_match": False,
                    "account_match": False,
                    "counterparty_match": False,
                    "span_offset_error": False,
                    "reason_code": "runtime_failure",
                    "latency_ms": latency_ms,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            )
            continue

        if fmt == GroundingFormat.FORMAT_A_OFFSETS:
            ev = evaluate_format_a_extraction(
                raw_output,
                source_text,
                primary_currency=primary_currency,
                enabled_profile_ids=enabled_profile_ids,
            )
            effective_result = ev["result_strict"] or ev["result_relaxed"]
            if effective_result is None:
                reason = (
                    ev["reason_code"] or ev["reason_code_relaxed"] or "extractor_malformed_json"
                )
                pred_decision = (
                    "runtime_failure" if str(reason).startswith("runtime_") else "malformed"
                )
                scored_records.append(
                    {
                        "gold_decision": gold_parsed.decision,
                        "predicted_decision": pred_decision,
                        "macro_group": macro_group,
                        "source_channel": source_channel,
                        "prefilter_excluded": False,
                        "model_invoked": True,
                        "strict_exact_match": False,
                        "resolved_span_exact_match": False,
                        "amount_currency_match": False,
                        "direction_match": False,
                        "account_match": False,
                        "counterparty_match": False,
                        "span_offset_error": bool(ev["span_offset_error"]),
                        "reason_code": reason,
                        "latency_ms": latency_ms,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                )
            else:
                resolved_exact = _results_semantically_equal(effective_result, gold_parsed)
                strict_exact = bool(ev["valid_strict"]) and resolved_exact
                fields = _field_matches(effective_result, gold_parsed)
                scored_records.append(
                    {
                        "gold_decision": gold_parsed.decision,
                        "predicted_decision": effective_result.decision,
                        "macro_group": macro_group,
                        "source_channel": source_channel,
                        "prefilter_excluded": False,
                        "model_invoked": True,
                        "strict_exact_match": strict_exact,
                        "resolved_span_exact_match": resolved_exact,
                        "amount_currency_match": fields["amount_currency_match"],
                        "direction_match": fields["direction_match"],
                        "account_match": fields["account_match"],
                        "counterparty_match": fields["counterparty_match"],
                        "span_offset_error": bool(ev["span_offset_error"]),
                        "reason_code": ev["reason_code"],
                        "latency_ms": latency_ms,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                )
            continue

        try:
            parsed_b, _ = resolve_text_only_extraction(
                raw_output,
                source_text,
                primary_currency=primary_currency,
                enabled_profile_ids=enabled_profile_ids,
            )
        except ExtractionValidationError as exc:
            reason = exc.reason_code
            pred_decision = "runtime_failure" if reason.startswith("runtime_") else "malformed"
            scored_records.append(
                {
                    "gold_decision": gold_parsed.decision,
                    "predicted_decision": pred_decision,
                    "macro_group": macro_group,
                    "source_channel": source_channel,
                    "prefilter_excluded": False,
                    "model_invoked": True,
                    "strict_exact_match": False,
                    "resolved_span_exact_match": False,
                    "amount_currency_match": False,
                    "direction_match": False,
                    "account_match": False,
                    "counterparty_match": False,
                    "span_offset_error": False,
                    "reason_code": reason,
                    "latency_ms": latency_ms,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
            )
            continue

        exact = _results_semantically_equal(parsed_b, gold_parsed)
        fields = _field_matches(parsed_b, gold_parsed)
        scored_records.append(
            {
                "gold_decision": gold_parsed.decision,
                "predicted_decision": parsed_b.decision,
                "macro_group": macro_group,
                "source_channel": source_channel,
                "prefilter_excluded": False,
                "model_invoked": True,
                "strict_exact_match": exact,
                "resolved_span_exact_match": exact,
                "amount_currency_match": fields["amount_currency_match"],
                "direction_match": fields["direction_match"],
                "account_match": fields["account_match"],
                "counterparty_match": fields["counterparty_match"],
                "span_offset_error": False,
                "reason_code": None,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        )

    return compute_benchmark_metrics(scored_records, gguf_size_mb=0.0)


class GreedyValEvalCallback:
    """Pure-Python aggregate-only greedy validation runner with optional W&B logging."""

    def __init__(
        self,
        val_rows: Sequence[Mapping[str, Any]],
        *,
        grounding_format: str | GroundingFormat = GroundingFormat.FORMAT_B_TEXT_ONLY,
        enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
        apply_prefilter: bool = False,
        wandb_logger: SafeWandbLogger | None = None,
        metric_prefix: str = "val",
    ) -> None:
        self.val_rows = list(val_rows)
        self.grounding_format = normalize_grounding_format(grounding_format)
        self.enabled_profile_ids = tuple(enabled_profile_ids)
        self.apply_prefilter = bool(apply_prefilter)
        self.wandb_logger = wandb_logger
        self.metric_prefix = metric_prefix
        self.history: list[dict[str, Any]] = []

    def run_eval(
        self,
        generate_fn: GenerateFn,
        *,
        step: int | None = None,
    ) -> dict[str, Any]:
        """Execute greedy validation and emit aggregate-only metrics."""

        metrics = evaluate_val_predictions(
            self.val_rows,
            generate_fn,
            grounding_format=self.grounding_format,
            enabled_profile_ids=self.enabled_profile_ids,
            apply_prefilter=self.apply_prefilter,
        )
        flat = flatten_benchmark_metrics(metrics, prefix=self.metric_prefix)
        if self.wandb_logger is not None:
            self.wandb_logger.log_metrics(flat, step=step)
        record = {"step": step, "metrics": metrics, "flat": flat}
        self.history.append(record)
        return record


def build_hf_eval_callback(
    evaluator: GreedyValEvalCallback,
    *,
    tokenizer: Any,
    chat_config: ChatTemplateConfig,
    max_new_tokens: int = 512,
) -> Any:
    """Wrap `GreedyValEvalCallback` in a `transformers.TrainerCallback` (lazy import)."""

    transformers = importlib.import_module("transformers")
    torch = importlib.import_module("torch")

    class _HFGreedyValCallback(transformers.TrainerCallback):
        def on_evaluate(self, args: Any, state: Any, control: Any, model: Any = None, metrics: Any = None, **kwargs: Any) -> Any:
            if model is None:
                return control
            was_training = model.training
            prev_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
            model.eval()
            if prev_use_cache is not None:
                model.config.use_cache = True
            device = next(model.parameters()).device

            def _generate(prompt_messages: Sequence[Mapping[str, str]]) -> tuple[str, int, int]:
                synthetic_msgs = [*prompt_messages, {"role": "assistant", "content": ""}]
                prompt_text, _ = format_chat_example(synthetic_msgs, tokenizer, chat_config)
                encoded = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                prompt_len = int(input_ids.shape[-1])
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                completion_ids = generated[0][prompt_len:]
                text = tokenizer.decode(completion_ids, skip_special_tokens=True)
                return text, prompt_len, int(completion_ids.shape[-1])

            try:
                result = evaluator.run_eval(_generate, step=int(state.global_step))
                if isinstance(metrics, dict):
                    for key, value in result["flat"].items():
                        metrics[key] = value
                        if not key.startswith("eval_"):
                            metrics[f"eval_{key}"] = value
            finally:
                if prev_use_cache is not None:
                    model.config.use_cache = prev_use_cache
                if was_training:
                    model.train()
            return control

    return _HFGreedyValCallback()
