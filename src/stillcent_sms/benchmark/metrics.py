"""Pure benchmark scoring module computing all 4 core metric groups."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


GOLD_DECISIONS = ("posted", "none", "abstain")
PREDICTED_DECISIONS = ("posted", "none", "abstain", "malformed", "runtime_failure")


def _safe_rate(numerator: int | float, denominator: int | float) -> float:
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 6)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 4)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 4)


def _class_prf(records: Sequence[Mapping[str, Any]], label: str) -> dict[str, float | int]:
    tp = sum(
        1
        for row in records
        if row.get("gold_decision") == label and row.get("predicted_decision") == label
    )
    fp = sum(
        1
        for row in records
        if row.get("gold_decision") != label and row.get("predicted_decision") == label
    )
    fn = sum(
        1
        for row in records
        if row.get("gold_decision") == label and row.get("predicted_decision") != label
    )
    precision = _safe_rate(tp, tp + fp)
    recall = _safe_rate(tp, tp + fn)
    f1 = (
        round((2.0 * precision * recall) / (precision + recall), 6)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "predicted": tp + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _compute_channel_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(records)
    posted_gold = [row for row in records if row.get("gold_decision") == "posted"]
    posted_prf = _class_prf(records, "posted")
    correct_decisions = sum(
        1 for row in records if row.get("predicted_decision") == row.get("gold_decision")
    )
    strict_exact = sum(1 for row in records if bool(row.get("strict_exact_match")))
    resolved_exact = sum(1 for row in records if bool(row.get("resolved_span_exact_match")))
    span_errors = sum(1 for row in records if bool(row.get("span_offset_error")))
    span_denom = _span_error_denominator(records)
    return {
        "count": total,
        "posted_gold_count": len(posted_gold),
        "decision_accuracy": _safe_rate(correct_decisions, total),
        "posted_f1": posted_prf["f1"],
        "strict_end_to_end_exact_match": _safe_rate(strict_exact, total),
        "resolved_span_exact_match": _safe_rate(resolved_exact, total),
        "amount_currency_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("amount_currency_match"))),
            len(posted_gold),
        ),
        "direction_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("direction_match"))),
            len(posted_gold),
        ),
        "account_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("account_match"))),
            len(posted_gold),
        ),
        "counterparty_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("counterparty_match"))),
            len(posted_gold),
        ),
        "span_offset_error_rate": _safe_rate(span_errors, span_denom),
    }


def _span_error_denominator(records: Sequence[Mapping[str, Any]]) -> int:
    attempted_posted = sum(
        1
        for row in records
        if bool(row.get("span_offset_error"))
        or (bool(row.get("model_invoked", True)) and row.get("predicted_decision") == "posted")
    )
    if attempted_posted > 0:
        return attempted_posted
    return sum(1 for row in records if row.get("gold_decision") == "posted")


def compute_benchmark_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    gguf_size_mb: float = 0.0,
) -> dict[str, Any]:
    """Compute all 4 core benchmark metric groups from scored per-row records.

    Expected per-row keys (missing optional booleans default safely to False/0):
    - ``gold_decision``: ``"posted" | "none" | "abstain"``
    - ``predicted_decision``: ``"posted" | "none" | "abstain" | "malformed" | "runtime_failure"``
    - ``macro_group``: e.g. ``"posted_candidate" | "hard_negative" | "noise" | None``
    - ``source_channel``: e.g. ``"sms" | "app_notification" | "email_notification"``
    - ``prefilter_excluded``: ``bool``
    - ``model_invoked``: ``bool``
    - ``strict_exact_match``: ``bool`` (strict coordinate + all semantic fields match)
    - ``resolved_span_exact_match``: ``bool`` (resolved/relaxed span + all semantic fields match)
    - ``amount_currency_match``: ``bool``
    - ``direction_match``: ``bool``
    - ``account_match``: ``bool`` (including null == null)
    - ``counterparty_match``: ``bool`` (including null == null)
    - ``span_offset_error``: ``bool``
    - ``reason_code``: ``str | None``
    - ``latency_ms``: ``float``
    - ``completion_tokens``: ``int``
    - ``prompt_tokens``: ``int``
    """

    total = len(records)

    # 1. Decision quality metrics
    correct_decisions = sum(
        1 for row in records if row.get("predicted_decision") == row.get("gold_decision")
    )
    prf_by_class = {label: _class_prf(records, label) for label in GOLD_DECISIONS}
    active_f1s = [
        float(stats["f1"])
        for stats in prf_by_class.values()
        if int(stats["support"]) > 0 or int(stats["predicted"]) > 0
    ]
    macro_f1 = round(sum(active_f1s) / len(active_f1s), 6) if active_f1s else 0.0

    none_rows = [row for row in records if row.get("gold_decision") == "none"]
    none_fp = sum(1 for row in none_rows if row.get("predicted_decision") == "posted")
    hard_neg_rows = [row for row in none_rows if row.get("macro_group") == "hard_negative"]
    hard_neg_fp = sum(1 for row in hard_neg_rows if row.get("predicted_decision") == "posted")

    prefilter_excluded_count = sum(1 for row in records if bool(row.get("prefilter_excluded")))
    prefilter_false_exclusions = sum(
        1
        for row in records
        if bool(row.get("prefilter_excluded")) and row.get("gold_decision") == "posted"
    )
    malformed_count = sum(1 for row in records if row.get("predicted_decision") == "malformed")
    runtime_failure_count = sum(
        1 for row in records if row.get("predicted_decision") == "runtime_failure"
    )

    confusion_matrix: dict[str, dict[str, int]] = {
        gold_cls: {pred_cls: 0 for pred_cls in PREDICTED_DECISIONS} for gold_cls in GOLD_DECISIONS
    }
    reason_counter: Counter[str] = Counter()
    for row in records:
        gold_cls = str(row.get("gold_decision") or "")
        pred_cls = str(row.get("predicted_decision") or "")
        if gold_cls in confusion_matrix and pred_cls in confusion_matrix[gold_cls]:
            confusion_matrix[gold_cls][pred_cls] += 1
        reason = row.get("reason_code")
        if isinstance(reason, str) and reason:
            reason_counter[reason] += 1

    decision_metrics = {
        "total_rows": total,
        "accuracy": _safe_rate(correct_decisions, total),
        "macro_f1": macro_f1,
        "posted_precision": prf_by_class["posted"]["precision"],
        "posted_recall": prf_by_class["posted"]["recall"],
        "posted_f1": prf_by_class["posted"]["f1"],
        "none_fpr": _safe_rate(none_fp, len(none_rows)),
        "none_total": len(none_rows),
        "none_false_positives": none_fp,
        "hard_negative_fpr": _safe_rate(hard_neg_fp, len(hard_neg_rows)),
        "hard_negative_total": len(hard_neg_rows),
        "hard_negative_false_positives": hard_neg_fp,
        "abstain_recall": prf_by_class["abstain"]["recall"],
        "abstain_support": prf_by_class["abstain"]["support"],
        "prefilter_excluded_count": prefilter_excluded_count,
        "prefilter_false_exclusions": prefilter_false_exclusions,
        "malformed_count": malformed_count,
        "runtime_failure_count": runtime_failure_count,
        "confusion_matrix": confusion_matrix,
        "reason_code_counts": dict(sorted(reason_counter.items())),
    }

    # 2. Exact match metrics
    posted_gold = [row for row in records if row.get("gold_decision") == "posted"]
    strict_exact_count = sum(1 for row in records if bool(row.get("strict_exact_match")))
    strict_posted_exact_count = sum(
        1 for row in posted_gold if bool(row.get("strict_exact_match"))
    )
    resolved_exact_count = sum(
        1 for row in records if bool(row.get("resolved_span_exact_match"))
    )
    strict_coord_rate = _safe_rate(strict_exact_count, total)
    resolved_span_rate = _safe_rate(resolved_exact_count, total)

    exact_match_metrics = {
        "strict_end_to_end_exact_match": strict_coord_rate,
        "strict_posted_exact_match": _safe_rate(strict_posted_exact_count, len(posted_gold)),
        "strict_coordinate_exact_match": strict_coord_rate,
        "resolved_span_exact_match": resolved_span_rate,
        "coordinate_offset_penalty": round(resolved_span_rate - strict_coord_rate, 6),
        "strict_exact_match_count": strict_exact_count,
        "strict_posted_exact_match_count": strict_posted_exact_count,
        "resolved_span_exact_match_count": resolved_exact_count,
        "posted_gold_count": len(posted_gold),
    }

    # 3. Per-field & per-channel metrics
    span_error_count = sum(1 for row in records if bool(row.get("span_offset_error")))
    span_error_denom = _span_error_denominator(records)
    channels_seen: dict[str, list[Mapping[str, Any]]] = {}
    for row in records:
        channel = str(row.get("source_channel") or "sms")
        channels_seen.setdefault(channel, []).append(row)
    by_channel = {
        channel: _compute_channel_metrics(channel_rows)
        for channel, channel_rows in sorted(channels_seen.items())
    }

    per_field_metrics = {
        "amount_currency_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("amount_currency_match"))),
            len(posted_gold),
        ),
        "direction_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("direction_match"))),
            len(posted_gold),
        ),
        "account_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("account_match"))),
            len(posted_gold),
        ),
        "counterparty_accuracy": _safe_rate(
            sum(1 for row in posted_gold if bool(row.get("counterparty_match"))),
            len(posted_gold),
        ),
        "span_offset_error_rate": _safe_rate(span_error_count, span_error_denom),
        "span_offset_error_count": span_error_count,
        "span_offset_error_denominator": span_error_denom,
        "by_channel": by_channel,
    }

    # 4. Efficiency metrics
    all_latencies = [float(row.get("latency_ms", 0.0)) for row in records]
    invoked_rows = [row for row in records if bool(row.get("model_invoked", False))]
    invoked_latencies = [float(row.get("latency_ms", 0.0)) for row in invoked_rows]
    total_completion_tokens = sum(int(row.get("completion_tokens", 0)) for row in invoked_rows)
    total_prompt_tokens = sum(int(row.get("prompt_tokens", 0)) for row in invoked_rows)
    total_gen_sec = sum(invoked_latencies) / 1000.0
    tokens_per_sec = (
        round(total_completion_tokens / total_gen_sec, 4) if total_gen_sec > 0.0 else 0.0
    )

    efficiency_metrics = {
        "gguf_size_mb": round(float(gguf_size_mb), 2),
        "tokens_per_sec": tokens_per_sec,
        "ms_per_alert_mean": (
            round(sum(all_latencies) / len(all_latencies), 4) if all_latencies else 0.0
        ),
        "ms_per_alert_p50": _percentile(all_latencies, 50.0),
        "ms_per_alert_p95": _percentile(all_latencies, 95.0),
        "ms_per_alert_max": round(max(all_latencies), 4) if all_latencies else 0.0,
        "model_ms_per_alert_mean": (
            round(sum(invoked_latencies) / len(invoked_latencies), 4)
            if invoked_latencies
            else 0.0
        ),
        "model_ms_per_alert_p50": _percentile(invoked_latencies, 50.0),
        "model_ms_per_alert_p95": _percentile(invoked_latencies, 95.0),
        "total_completion_tokens": total_completion_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_generation_sec": round(total_gen_sec, 4),
        "model_invoked_rows": len(invoked_rows),
    }

    return {
        "decision": decision_metrics,
        "exact_match": exact_match_metrics,
        "per_field": per_field_metrics,
        "efficiency": efficiency_metrics,
    }
