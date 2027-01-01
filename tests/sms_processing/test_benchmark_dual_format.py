"""Tests for the dual-format SLM benchmark harness (Format A Offsets vs Format B Text-Only)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from stillcent_sms.benchmark import (
    BENCHMARK_REPORT_CONTRACT,
    FORMAT_A_GRAMMAR_PATH,
    FORMAT_A_PROMPT_PATH,
    FORMAT_B_GRAMMAR_PATH,
    FORMAT_B_PROMPT_PATH,
    GroundingFormat,
    compare_benchmark_runs,
    compute_benchmark_metrics,
    evaluate_format_a_extraction,
    normalize_grounding_format,
    project_target_to_format_b,
    resolve_text_only_extraction,
    run_dual_format_benchmark,
)
from stillcent_sms.extractor import ExtractionValidationError


REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeGrammar:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeStore:
    """In-memory StudioStore double for offline runner & comparison tests."""

    def __init__(self, test_rows: list[dict[str, Any]] | None = None, *, isolated: bool = True) -> None:
        self._test_rows = list(test_rows or [])
        self._isolated = isolated
        self.saved_runs: list[dict[str, Any]] = []
        self.saved_predictions: dict[str, list[dict[str, Any]]] = {}

    def verify_split_isolation(self) -> dict[str, Any]:
        return {
            "ok": self._isolated,
            "template_overlaps": 0 if self._isolated else 1,
            "exact_body_overlaps": 0,
            "counts": {"test": len(self._test_rows)},
        }

    def iter_labeled_rows(self, *, split: str | None = None, include_prefilter_excluded: bool = False) -> list[dict[str, Any]]:
        if split is None or split == "test":
            return list(self._test_rows)
        return []

    def save_benchmark_run(self, run: dict[str, Any], predictions: list[dict[str, Any]]) -> str:
        self.saved_runs.append(dict(run))
        self.saved_predictions[run["run_id"]] = list(predictions)
        return str(run["run_id"])

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        return list(self.saved_runs)


def _init_private_git_repo(tmp_path: Path) -> Path:
    """Create a tiny git repo with PRIVATE_DATA ignored and prompt/grammar assets linked."""

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("PRIVATE_DATA/\n", encoding="utf-8")
    for rel in (
        FORMAT_A_PROMPT_PATH,
        FORMAT_A_GRAMMAR_PATH,
        FORMAT_B_PROMPT_PATH,
        FORMAT_B_GRAMMAR_PATH,
    ):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO_ROOT / rel).read_bytes())
    return tmp_path


def _sample_vectors() -> list[dict[str, Any]]:
    return [
        {
            "id": "v-sms-posted",
            "region": "IN",
            "source_channel": "sms",
            "source_app_id": None,
            "source_app_display_name": None,
            "primary_currency": "INR",
            "message": "INR 1,250.00 debited from account XX1234 at Synth Coffee.",
            "gold": {
                "decision": "posted",
                "amount": {
                    "value": "1250.00",
                    "currency": "INR",
                    "evidence": {"start_scalar": 0, "end_scalar": 12, "text": "INR 1,250.00"},
                },
                "direction": {
                    "value": "debit",
                    "evidence": {"start_scalar": 13, "end_scalar": 20, "text": "debited"},
                },
                "account": {
                    "reference": "XX1234",
                    "evidence": {"start_scalar": 34, "end_scalar": 40, "text": "XX1234"},
                },
                "counterparty": {
                    "value": "Synth Coffee",
                    "evidence": {"start_scalar": 44, "end_scalar": 56, "text": "Synth Coffee"},
                },
            },
        },
        {
            "id": "v-notif-null-acct",
            "region": "IN",
            "source_channel": "app_notification",
            "source_app_id": "com.google.android.apps.nbu.paisa.user",
            "source_app_display_name": "Google Pay",
            "primary_currency": "INR",
            "message": "[Google Pay]\nPaid ₹40 to Sharma Tea",
            "gold": {
                "decision": "posted",
                "amount": {
                    "value": "40",
                    "currency": "INR",
                    "evidence": {"start_scalar": 18, "end_scalar": 21, "text": "₹40"},
                },
                "direction": {
                    "value": "debit",
                    "evidence": {"start_scalar": 13, "end_scalar": 17, "text": "Paid"},
                },
                "account": None,
                "counterparty": {
                    "value": "Sharma Tea",
                    "evidence": {"start_scalar": 25, "end_scalar": 35, "text": "Sharma Tea"},
                },
            },
        },
        {
            "id": "v-email-none-otp",
            "region": "IN",
            "source_channel": "email_notification",
            "source_app_id": "com.google.android.gm",
            "source_app_display_name": "Gmail",
            "primary_currency": "INR",
            "message": "[Gmail]\nYour OTP is 482910 for txn of INR 500.00 at Synth Store.",
            "gold": {"decision": "none"},
        },
        {
            "id": "v-sms-hard-neg",
            "region": "IN",
            "source_channel": "sms",
            "source_app_id": None,
            "source_app_display_name": None,
            "primary_currency": "INR",
            "message": "Your credit card bill of INR 4,200.00 is due by 25-May.",
            "gold": {"decision": "none"},
        },
    ]


# ---------------------------------------------------------------------------
# 1. Prompt & Grammar contract checks
# ---------------------------------------------------------------------------


def test_format_b_prompt_and_grammar_assets() -> None:
    prompt_bytes = (REPO_ROOT / FORMAT_B_PROMPT_PATH).read_bytes()
    grammar_bytes = (REPO_ROOT / FORMAT_B_GRAMMAR_PATH).read_bytes()
    assert b"\r" not in prompt_bytes
    assert b"\r" not in grammar_bytes

    prompt = prompt_bytes.decode("utf-8")
    assert prompt.startswith("stillcent.extractor-prompt-text-only/1\n")
    assert '"evidence":"INR 1,250.00"' in prompt
    assert '"evidence":"₹40"' in prompt
    assert '"evidence":"[Google Wallet]"' in prompt

    grammar = grammar_bytes.decode("utf-8")
    assert "root ::= ws (none | abstain | posted)\n" in grammar
    assert "root ::= ws (none | abstain | posted) ws" not in grammar
    assert '"\\"evidence\\"" ws ":" ws json-string' in grammar
    assert "start_scalar" not in grammar
    assert "end_scalar" not in grammar


def test_normalize_grounding_format_aliases() -> None:
    assert normalize_grounding_format("format_a") == GroundingFormat.FORMAT_A_OFFSETS
    assert normalize_grounding_format("format_a_offsets") == GroundingFormat.FORMAT_A_OFFSETS
    assert normalize_grounding_format("a") == GroundingFormat.FORMAT_A_OFFSETS
    assert normalize_grounding_format("format_b") == GroundingFormat.FORMAT_B_TEXT_ONLY
    assert normalize_grounding_format("format_b_text_only") == GroundingFormat.FORMAT_B_TEXT_ONLY
    assert normalize_grounding_format("b") == GroundingFormat.FORMAT_B_TEXT_ONLY
    with pytest.raises(ValueError):
        normalize_grounding_format("format_c")


# ---------------------------------------------------------------------------
# 2. Format B verbatim text-only projection & deterministic offset resolution
# ---------------------------------------------------------------------------


def test_project_target_to_format_b_all_decisions() -> None:
    assert project_target_to_format_b({"decision": "none"}) == {"decision": "none"}
    assert project_target_to_format_b({"decision": "abstain"}) == {"decision": "abstain"}

    sms_gold = _sample_vectors()[0]["gold"]
    projected = project_target_to_format_b(sms_gold)
    assert projected == {
        "decision": "posted",
        "amount": {"value": "1250.00", "currency": "INR", "evidence": "INR 1,250.00"},
        "direction": {"value": "debit", "evidence": "debited"},
        "account": {"reference": "XX1234", "evidence": "XX1234"},
        "counterparty": {"value": "Synth Coffee", "evidence": "Synth Coffee"},
    }

    notif_gold = _sample_vectors()[1]["gold"]
    projected_null = project_target_to_format_b(notif_gold)
    assert projected_null["account"] is None
    assert projected_null["counterparty"] == {"value": "Sharma Tea", "evidence": "Sharma Tea"}


def test_resolve_text_only_exact_and_non_posted() -> None:
    res_none, dict_none = resolve_text_only_extraction(
        '{"decision":"none"}', "Hello world", primary_currency="INR"
    )
    assert res_none.decision == "none"
    assert dict_none == {"decision": "none"}

    res_abstain, dict_abstain = resolve_text_only_extraction(
        '{"decision":"abstain"}', "Ambiguous text", primary_currency="INR"
    )
    assert res_abstain.decision == "abstain"
    assert dict_abstain == {"decision": "abstain"}

    source = "INR 1,250.00 debited from account XX1234."
    raw = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "1250.00", "currency": "INR", "evidence": "INR 1,250.00"},
            "direction": {"value": "debit", "evidence": "debited"},
            "account": {"reference": "XX1234", "evidence": "XX1234"},
            "counterparty": None,
        }
    )
    parsed, resolved = resolve_text_only_extraction(raw, source, primary_currency="INR")
    assert parsed.decision == "posted"
    assert parsed.transaction is not None
    assert parsed.transaction.minor_units == 125000
    assert parsed.transaction.amount_span.start_scalar == 0
    assert parsed.transaction.amount_span.end_scalar == 12
    assert parsed.transaction.direction_span.start_scalar == 13
    assert parsed.transaction.direction_span.end_scalar == 20
    assert parsed.transaction.account_span is not None
    assert parsed.transaction.account_span.start_scalar == 34
    assert parsed.transaction.account_span.end_scalar == 40
    assert resolved["counterparty"] is None


def test_resolve_text_only_multi_occurrence_anchor_disambiguation() -> None:
    # "paid" occurs twice; unique anchors ("Rs. 250" and "NewCafe") are next to the 2nd "paid"
    source = "Earlier paid Rs. 100 at OldShop. Just now paid Rs. 250 at NewCafe."
    first_paid = source.index("paid")
    second_paid = source.index("paid", first_paid + 1)

    raw = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "250", "currency": "INR", "evidence": "Rs. 250"},
            "direction": {"value": "debit", "evidence": "paid"},
            "account": None,
            "counterparty": {"value": "NewCafe", "evidence": "NewCafe"},
        }
    )
    parsed, resolved = resolve_text_only_extraction(raw, source, primary_currency="INR")
    assert parsed.transaction is not None
    assert parsed.transaction.direction_span.start_scalar == second_paid
    assert parsed.transaction.direction_span.end_scalar == second_paid + 4
    assert resolved["direction"]["evidence"]["start_scalar"] == second_paid

    # Tie-break when NO sibling field is unique -> earliest start_scalar
    repeated_source = "Rs. 50 debited; Rs. 50 debited."
    raw_repeated = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "50", "currency": "INR", "evidence": "Rs. 50"},
            "direction": {"value": "debit", "evidence": "debited"},
            "account": None,
            "counterparty": None,
        }
    )
    parsed_rep, _ = resolve_text_only_extraction(
        raw_repeated, repeated_source, primary_currency="INR"
    )
    assert parsed_rep.transaction is not None
    assert parsed_rep.transaction.amount_span.start_scalar == 0
    assert parsed_rep.transaction.direction_span.start_scalar == 7


def test_resolve_text_only_flexible_fallback_and_emoji_unicode_scalars() -> None:
    # Flexible casefold + collapsed whitespace fallback
    source_ws = "[Google Pay]\nPaid   ₹40 to Sharma\nTea"
    raw_ws = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "40", "currency": "INR", "evidence": "₹40"},
            "direction": {"value": "debit", "evidence": "paid"},
            "account": None,
            "counterparty": {"value": "Sharma Tea", "evidence": "sharma tea"},
        }
    )
    parsed_ws, resolved_ws = resolve_text_only_extraction(
        raw_ws, source_ws, primary_currency="INR"
    )
    assert parsed_ws.transaction is not None
    assert parsed_ws.transaction.direction_span.text == "Paid"
    assert parsed_ws.transaction.counterparty_span is not None
    assert parsed_ws.transaction.counterparty_span.text == "Sharma\nTea"
    assert resolved_ws["counterparty"]["evidence"]["text"] == "Sharma\nTea"

    # Non-BMP emoji Unicode scalar indexing (Python str indices == Unicode scalars)
    source_emoji = "🎉💳 Paid ₹500 to ☕ Cafe Bliss via XX9876"
    raw_emoji = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "500", "currency": "INR", "evidence": "₹500"},
            "direction": {"value": "debit", "evidence": "Paid"},
            "account": {"reference": "XX9876", "evidence": "XX9876"},
            "counterparty": {"value": "Cafe Bliss", "evidence": "Cafe Bliss"},
        }
    )
    parsed_emoji, _ = resolve_text_only_extraction(
        raw_emoji, source_emoji, primary_currency="INR"
    )
    assert parsed_emoji.transaction is not None
    # "🎉" (0), "💳" (1), " " (2), "Paid" (3..7)
    assert parsed_emoji.transaction.direction_span.start_scalar == 3
    assert parsed_emoji.transaction.direction_span.end_scalar == 7
    assert source_emoji[3:7] == "Paid"
    assert parsed_emoji.transaction.amount_span.start_scalar == 8
    assert source_emoji[8:12] == "₹500"


def test_resolve_text_only_rejections() -> None:
    source = "INR 1,250.00 debited from account XX1234."

    # Missing evidence substring in source
    bad_ev = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "1250.00", "currency": "INR", "evidence": "INR 9,999.00"},
            "direction": {"value": "debit", "evidence": "debited"},
            "account": None,
            "counterparty": None,
        }
    )
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction(bad_ev, source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_evidence_mismatch"

    # Duplicate JSON keys
    dup_json = '{"decision":"none","decision":"none"}'
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction(dup_json, source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_duplicate_json_key"

    # NaN constant rejected
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction('{"decision":NaN}', source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_malformed_json"

    # Trailing content rejected
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction('{"decision":"none"} trailing', source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_extra_content"

    # Oversized >16KB UTF-8 rejected
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction('{"decision":"none"}' + (" " * 17000), source, primary_currency="INR")
    assert exc_info.value.reason_code == "runtime_output_truncated"

    # Unknown extra field on posted rejected
    extra_field = json.dumps(
        {
            "decision": "posted",
            "amount": {"value": "1250.00", "currency": "INR", "evidence": "INR 1,250.00"},
            "direction": {"value": "debit", "evidence": "debited"},
            "account": None,
            "counterparty": None,
            "confidence": 0.99,
        }
    )
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction(extra_field, source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_posted_field_set_invalid"

    # Passing Format A span dict instead of string evidence rejected
    wrong_shape = json.dumps(
        {
            "decision": "posted",
            "amount": {
                "value": "1250.00",
                "currency": "INR",
                "evidence": {"start_scalar": 0, "end_scalar": 12, "text": "INR 1,250.00"},
            },
            "direction": {"value": "debit", "evidence": "debited"},
            "account": None,
            "counterparty": None,
        }
    )
    with pytest.raises(ExtractionValidationError) as exc_info:
        resolve_text_only_extraction(wrong_shape, source, primary_currency="INR")
    assert exc_info.value.reason_code == "extractor_evidence_invalid"


# ---------------------------------------------------------------------------
# 3. Format A strict vs relaxed offset error detection
# ---------------------------------------------------------------------------


def test_evaluate_format_a_strict_vs_relaxed_offset_detection() -> None:
    source = "INR 1,250.00 debited from account XX1234."

    # 1. Exact coordinates pass strictly
    exact_payload = {
        "decision": "posted",
        "amount": {
            "value": "1250.00",
            "currency": "INR",
            "evidence": {"start_scalar": 0, "end_scalar": 12, "text": "INR 1,250.00"},
        },
        "direction": {
            "value": "debit",
            "evidence": {"start_scalar": 13, "end_scalar": 20, "text": "debited"},
        },
        "account": {
            "reference": "XX1234",
            "evidence": {"start_scalar": 34, "end_scalar": 40, "text": "XX1234"},
        },
        "counterparty": None,
    }
    ev_exact = evaluate_format_a_extraction(
        json.dumps(exact_payload), source, primary_currency="INR"
    )
    assert ev_exact["valid_strict"] is True
    assert ev_exact["valid_relaxed"] is True
    assert ev_exact["span_offset_error"] is False
    assert ev_exact["reason_code"] is None
    assert ev_exact["result_strict"] is not None

    # 2. Off-by-one coordinates with valid verbatim text: strict fails, relaxed passes
    shifted_payload = json.loads(json.dumps(exact_payload))
    shifted_payload["amount"]["evidence"]["start_scalar"] = 1
    shifted_payload["amount"]["evidence"]["end_scalar"] = 13
    ev_shifted = evaluate_format_a_extraction(
        json.dumps(shifted_payload), source, primary_currency="INR"
    )
    assert ev_shifted["valid_strict"] is False
    assert ev_shifted["valid_relaxed"] is True
    assert ev_shifted["span_offset_error"] is True
    assert ev_shifted["result_strict"] is None
    assert ev_shifted["result_relaxed"] is not None
    assert ev_shifted["reason_code"] == "extractor_evidence_mismatch"

    # 3. Wrong coordinates AND semantic error (bad currency): both fail, yet span_offset_error=True
    both_bad = json.loads(json.dumps(shifted_payload))
    both_bad["amount"]["currency"] = "USD"
    ev_both_bad = evaluate_format_a_extraction(
        json.dumps(both_bad), source, primary_currency="INR"
    )
    assert ev_both_bad["valid_strict"] is False
    assert ev_both_bad["valid_relaxed"] is False
    assert ev_both_bad["span_offset_error"] is True

    # 4. Hallucinated substring not in source: both fail, span_offset_error=False
    hallucinated = json.loads(json.dumps(exact_payload))
    hallucinated["amount"]["evidence"] = {
        "start_scalar": 0,
        "end_scalar": 12,
        "text": "INR 9,999.00",
    }
    hallucinated["amount"]["value"] = "9999.00"
    ev_halluc = evaluate_format_a_extraction(
        json.dumps(hallucinated), source, primary_currency="INR"
    )
    assert ev_halluc["valid_strict"] is False
    assert ev_halluc["valid_relaxed"] is False
    assert ev_halluc["span_offset_error"] is False


# ---------------------------------------------------------------------------
# 4. All 4 core metric groups
# ---------------------------------------------------------------------------


def test_compute_benchmark_metrics_all_four_groups() -> None:
    records = [
        # Row 1: posted SMS, strict exact match (null counterparty matched)
        {
            "source_id": "r1",
            "source_channel": "sms",
            "macro_group": "posted_candidate",
            "gold_decision": "posted",
            "predicted_decision": "posted",
            "prefilter_excluded": False,
            "model_invoked": True,
            "strict_exact_match": True,
            "resolved_span_exact_match": True,
            "amount_currency_match": True,
            "direction_match": True,
            "account_match": True,
            "counterparty_match": True,
            "span_offset_error": False,
            "reason_code": None,
            "latency_ms": 100.0,
            "completion_tokens": 50,
            "prompt_tokens": 200,
        },
        # Row 2: posted app_notification, offset error (relaxed match, strict fail, account mismatch)
        {
            "source_id": "r2",
            "source_channel": "app_notification",
            "macro_group": "posted_candidate",
            "gold_decision": "posted",
            "predicted_decision": "posted",
            "prefilter_excluded": False,
            "model_invoked": True,
            "strict_exact_match": False,
            "resolved_span_exact_match": True,
            "amount_currency_match": True,
            "direction_match": True,
            "account_match": False,
            "counterparty_match": True,
            "span_offset_error": True,
            "reason_code": "extractor_evidence_mismatch",
            "latency_ms": 200.0,
            "completion_tokens": 100,
            "prompt_tokens": 220,
        },
        # Row 3: hard_negative falsely predicted as posted -> hard_negative_fpr
        {
            "source_id": "r3",
            "source_channel": "sms",
            "macro_group": "hard_negative",
            "gold_decision": "none",
            "predicted_decision": "posted",
            "prefilter_excluded": False,
            "model_invoked": True,
            "strict_exact_match": False,
            "resolved_span_exact_match": False,
            "amount_currency_match": False,
            "direction_match": False,
            "account_match": False,
            "counterparty_match": False,
            "span_offset_error": False,
            "reason_code": None,
            "latency_ms": 150.0,
            "completion_tokens": 60,
            "prompt_tokens": 210,
        },
        # Row 4: hard_negative correctly excluded by prefilter
        {
            "source_id": "r4",
            "source_channel": "email_notification",
            "macro_group": "hard_negative",
            "gold_decision": "none",
            "predicted_decision": "none",
            "prefilter_excluded": True,
            "model_invoked": False,
            "strict_exact_match": True,
            "resolved_span_exact_match": True,
            "amount_currency_match": False,
            "direction_match": False,
            "account_match": False,
            "counterparty_match": False,
            "span_offset_error": False,
            "reason_code": None,
            "latency_ms": 1.0,
            "completion_tokens": 0,
            "prompt_tokens": 0,
        },
        # Row 5: noise none correctly predicted none
        {
            "source_id": "r5",
            "source_channel": "sms",
            "macro_group": "noise",
            "gold_decision": "none",
            "predicted_decision": "none",
            "prefilter_excluded": False,
            "model_invoked": True,
            "strict_exact_match": True,
            "resolved_span_exact_match": True,
            "amount_currency_match": False,
            "direction_match": False,
            "account_match": False,
            "counterparty_match": False,
            "span_offset_error": False,
            "reason_code": None,
            "latency_ms": 50.0,
            "completion_tokens": 10,
            "prompt_tokens": 190,
        },
        # Row 6: abstain gold correctly predicted abstain
        {
            "source_id": "r6",
            "source_channel": "app_notification",
            "macro_group": "posted_candidate",
            "gold_decision": "abstain",
            "predicted_decision": "abstain",
            "prefilter_excluded": False,
            "model_invoked": True,
            "strict_exact_match": True,
            "resolved_span_exact_match": True,
            "amount_currency_match": False,
            "direction_match": False,
            "account_match": False,
            "counterparty_match": False,
            "span_offset_error": False,
            "reason_code": None,
            "latency_ms": 50.0,
            "completion_tokens": 10,
            "prompt_tokens": 190,
        },
    ]

    metrics = compute_benchmark_metrics(records, gguf_size_mb=950.5)
    dec = metrics["decision"]
    exact = metrics["exact_match"]
    pf = metrics["per_field"]
    eff = metrics["efficiency"]

    assert dec["accuracy"] == pytest.approx(5 / 6, rel=1e-4)
    assert dec["posted_precision"] == pytest.approx(2 / 3, rel=1e-4)
    assert dec["posted_recall"] == pytest.approx(1.0)
    assert dec["none_fpr"] == pytest.approx(1 / 3, rel=1e-4)
    assert dec["hard_negative_fpr"] == pytest.approx(1 / 2, rel=1e-4)
    assert dec["abstain_recall"] == pytest.approx(1.0)
    assert dec["prefilter_excluded_count"] == 1
    assert dec["prefilter_false_exclusions"] == 0
    assert dec["malformed_count"] == 0
    assert dec["runtime_failure_count"] == 0
    assert dec["confusion_matrix"]["none"]["posted"] == 1
    assert dec["reason_code_counts"] == {"extractor_evidence_mismatch": 1}

    assert exact["strict_end_to_end_exact_match"] == pytest.approx(4 / 6, rel=1e-4)
    assert exact["strict_posted_exact_match"] == pytest.approx(1 / 2, rel=1e-4)
    assert exact["strict_coordinate_exact_match"] == pytest.approx(4 / 6, rel=1e-4)
    assert exact["resolved_span_exact_match"] == pytest.approx(5 / 6, rel=1e-4)
    assert exact["coordinate_offset_penalty"] == pytest.approx(1 / 6, rel=1e-4)

    assert pf["amount_currency_accuracy"] == pytest.approx(1.0)
    assert pf["direction_accuracy"] == pytest.approx(1.0)
    assert pf["account_accuracy"] == pytest.approx(0.5)
    assert pf["counterparty_accuracy"] == pytest.approx(1.0)
    assert pf["span_offset_error_rate"] == pytest.approx(1 / 3, rel=1e-4)
    assert set(pf["by_channel"]) == {"sms", "app_notification", "email_notification"}

    assert eff["gguf_size_mb"] == 950.5
    # Model-invoked rows: latencies 100 + 200 + 150 + 50 + 50 = 550ms = 0.55s; tokens = 50+100+60+10+10 = 230
    assert eff["tokens_per_sec"] == pytest.approx(230 / 0.55, rel=1e-3)
    assert eff["ms_per_alert_max"] == 200.0
    assert eff["ms_per_alert_p50"] == pytest.approx(75.0)
    assert eff["ms_per_alert_p95"] > eff["ms_per_alert_p50"]


# ---------------------------------------------------------------------------
# 5. Dual-format runner tests (global-alerts, jsonl, studio-test, interrupt, privacy)
# ---------------------------------------------------------------------------


def test_dual_format_runner_loads_model_once_and_compares_formats(tmp_path: Path) -> None:
    repo = _init_private_git_repo(tmp_path)
    gguf_file = tmp_path / "synthetic-test-model.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * (1024 * 1024))  # 1 MiB dummy

    vectors = _sample_vectors()
    subset_path = tmp_path / "subset_global_alerts.json"
    subset_path.write_text(json.dumps({"vectors": vectors}), encoding="utf-8")

    load_count = 0
    seen_grammars: list[Path] = []
    seen_inputs: list[dict[str, Any]] = []

    gold_by_message = {v["message"]: v["gold"] for v in vectors}

    class FakeModel:
        def create_chat_completion(
            self,
            *,
            messages: list[dict[str, str]],
            temperature: float,
            max_tokens: int,
            grammar: Any,
            seed: int,
        ) -> dict[str, Any]:
            assert temperature == 0.0
            assert seed == 0
            assert max_tokens == 512
            system_prompt = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            seen_inputs.append(payload)
            assert payload["contract"] == "stillcent.alert-extractor-input/2"
            assert isinstance(payload["advisory_evidence"], list)

            gold = gold_by_message[payload["message"]]
            is_format_b = system_prompt.startswith("stillcent.extractor-prompt-text-only/1")
            if is_format_b:
                content = json.dumps(project_target_to_format_b(gold), ensure_ascii=False)
                completion_tokens = 24
            else:
                # Introduce a deliberate off-by-1 offset error on Format A for posted rows
                out = json.loads(json.dumps(gold))
                if out["decision"] == "posted":
                    out["amount"]["evidence"]["start_scalar"] += 1
                    out["amount"]["evidence"]["end_scalar"] += 1
                content = json.dumps(out, ensure_ascii=False)
                completion_tokens = 42
            return {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 180, "completion_tokens": completion_tokens},
            }

    def fake_model_factory(**kwargs: Any) -> FakeModel:
        nonlocal load_count
        load_count += 1
        return FakeModel()

    def fake_grammar_factory(path: Path) -> _FakeGrammar:
        seen_grammars.append(path)
        return _FakeGrammar(path)

    store = _FakeStore()
    result = run_dual_format_benchmark(
        repo,
        gguf=gguf_file,
        source="global-alerts",
        dataset_path=subset_path,
        formats=("format_a_offsets", "format_b_text_only"),
        model_name="Synthetic-SLM-1B",
        model_factory=fake_model_factory,
        grammar_factory=fake_grammar_factory,
        store=store,
    )

    assert result["contract"] == BENCHMARK_REPORT_CONTRACT
    assert result["status"] == "completed"
    # Model loaded ONCE for both formats!
    assert load_count == 1
    assert [p.name for p in seen_grammars] == [
        "sms-extractor.gbnf",
        "sms-extractor-text-only.gbnf",
    ]

    run_a = result["runs"]["format_a_offsets"]
    run_b = result["runs"]["format_b_text_only"]

    # OTP email was prefilter-excluded in both formats
    assert run_a["metrics"]["decision"]["prefilter_excluded_count"] == 1
    assert run_b["metrics"]["decision"]["prefilter_excluded_count"] == 1

    # Format A suffered offset penalty on the 2 posted alerts, whereas Format B achieved 1.0 strict EM!
    assert run_a["metrics"]["exact_match"]["strict_end_to_end_exact_match"] == pytest.approx(0.5)
    assert run_a["metrics"]["exact_match"]["resolved_span_exact_match"] == pytest.approx(1.0)
    assert run_a["metrics"]["exact_match"]["coordinate_offset_penalty"] == pytest.approx(0.5)
    assert run_a["metrics"]["per_field"]["span_offset_error_rate"] == pytest.approx(1.0)

    assert run_b["metrics"]["exact_match"]["strict_end_to_end_exact_match"] == pytest.approx(1.0)
    assert run_b["metrics"]["exact_match"]["strict_posted_exact_match"] == pytest.approx(1.0)
    assert run_b["metrics"]["per_field"]["span_offset_error_rate"] == pytest.approx(0.0)
    assert result["format_b_vs_format_a_delta"]["strict_end_to_end_exact_match"] == pytest.approx(0.5)

    # Verify aggregate-safe report.json was written under PRIVATE_DATA and contains ZERO raw SMS text!
    for run in (run_a, run_b):
        report_path = Path(run["report_path"])
        assert report_path.is_file()
        assert "PRIVATE_DATA/sms_processing/benchmarks/" in report_path.as_posix()
        raw_report = report_path.read_text(encoding="utf-8")
        for forbidden in ("Synth Coffee", "Sharma Tea", "XX1234", "482910", "INR 1,250.00"):
            assert forbidden not in raw_report

    # Verify compare_benchmark_runs reads both saved runs cleanly
    assert len(store.saved_runs) == 2
    comparison = compare_benchmark_runs(store)
    assert len(comparison) == 2
    assert {row["grounding_format"] for row in comparison} == {
        "format_a_offsets",
        "format_b_text_only",
    }
    row_b = next(r for r in comparison if r["grounding_format"] == "format_b_text_only")
    assert row_b["strict_end_to_end_exact_match"] == pytest.approx(1.0)
    assert row_b["model_name"] == "Synthetic-SLM-1B"


def test_runner_jsonl_source_and_keyboard_interrupt_handling(tmp_path: Path) -> None:
    repo = _init_private_git_repo(tmp_path)
    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 1024)

    vectors = _sample_vectors()
    # Write Colab-style JSONL rows (extractor_input + target_format_a)
    jsonl_path = tmp_path / "test_export.jsonl"
    lines = [
        json.dumps(
            {
                "source_id": v["id"],
                "source_channel": v["source_channel"],
                "primary_currency": v["primary_currency"],
                "extractor_input": {
                    "message": v["message"],
                    "primary_currency": v["primary_currency"],
                    "source_channel": v["source_channel"],
                    "source_app_id": v["source_app_id"],
                    "source_app_display_name": v["source_app_display_name"],
                },
                "target_format_a": v["gold"],
            }
        )
        for v in vectors
    ]
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    calls = 0
    gold_by_message = {v["message"]: v["gold"] for v in vectors}

    class InterruptingModel:
        def create_chat_completion(self, *, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt("user cancelled")
            payload = json.loads(messages[1]["content"])
            gold = gold_by_message[payload["message"]]
            return {
                "choices": [
                    {
                        "message": {"content": json.dumps(project_target_to_format_b(gold))},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }

    store = _FakeStore()
    result = run_dual_format_benchmark(
        repo,
        gguf=gguf_file,
        source="jsonl",
        dataset_path=jsonl_path,
        formats=("format_b_text_only", "format_a_offsets"),
        apply_prefilter=False,
        model_factory=lambda **kwargs: InterruptingModel(),
        grammar_factory=lambda path: _FakeGrammar(path),
        store=store,
    )

    assert result["status"] == "interrupted"
    assert list(result["runs"].keys()) == ["format_b_text_only"]
    interrupted_run = result["runs"]["format_b_text_only"]
    assert interrupted_run["status"] == "interrupted"
    assert interrupted_run["completed_rows"] == 1
    assert interrupted_run["total_rows"] == 4
    assert len(store.saved_runs) == 1
    assert store.saved_runs[0]["status"] == "interrupted"
    assert len(store.saved_predictions[interrupted_run["run_id"]]) == 1


def test_runner_studio_test_source_enforces_split_isolation(tmp_path: Path) -> None:
    repo = _init_private_git_repo(tmp_path)
    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 1024)

    vectors = _sample_vectors()
    studio_rows = [
        {
            "source_id": v["id"],
            "body": v["message"],
            "gold": v["gold"],
            "primary_currency": v["primary_currency"],
            "source_channel": v["source_channel"],
            "sender_family": "synthetic",
            "source_app_id": v["source_app_id"],
            "source_app_display_name": v["source_app_display_name"],
            "category": "card_spend" if v["gold"]["decision"] == "posted" else "bill_due_reminder",
            "macro_group": "posted_candidate" if v["gold"]["decision"] == "posted" else "hard_negative",
        }
        for v in vectors
    ]

    # Leaky split must be rejected fail-closed!
    leaky_store = _FakeStore(studio_rows, isolated=False)
    with pytest.raises(Exception, match="isolation"):
        run_dual_format_benchmark(
            repo,
            gguf=gguf_file,
            source="studio-test",
            formats=("format_b_text_only",),
            model_factory=lambda **kwargs: None,
            grammar_factory=lambda path: _FakeGrammar(path),
            store=leaky_store,
        )

    # Clean isolated split runs cleanly!
    clean_store = _FakeStore(studio_rows, isolated=True)
    gold_by_message = {v["message"]: v["gold"] for v in vectors}

    class ExactFormatBModel:
        def create_chat_completion(self, *, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            payload = json.loads(messages[1]["content"])
            gold = gold_by_message[payload["message"]]
            return {
                "choices": [
                    {
                        "message": {"content": json.dumps(project_target_to_format_b(gold))},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25},
            }

    res = run_dual_format_benchmark(
        repo,
        gguf=gguf_file,
        source="studio-test",
        formats=("format_b_text_only",),
        model_factory=lambda **kwargs: ExactFormatBModel(),
        grammar_factory=lambda path: _FakeGrammar(path),
        store=clean_store,
    )
    assert res["status"] == "completed"
    run_b = res["runs"]["format_b_text_only"]
    assert run_b["metrics"]["exact_match"]["strict_end_to_end_exact_match"] == pytest.approx(1.0)
    assert run_b["metrics"]["decision"]["hard_negative_fpr"] == pytest.approx(0.0)


def test_resolve_text_only_roundtrips_all_global_alerts_v1() -> None:
    payload = json.loads(
        (REPO_ROOT / "configs/sms_processing/evaluations/global-alerts-v1.json").read_text(
            encoding="utf-8"
        )
    )
    vectors = payload["vectors"]
    assert len(vectors) >= 300
    for vec in vectors:
        gold = vec["gold"]
        format_b_raw = json.dumps(project_target_to_format_b(gold), ensure_ascii=False)
        parsed, resolved = resolve_text_only_extraction(
            format_b_raw,
            vec["message"],
            primary_currency=vec["primary_currency"],
            enabled_profile_ids=("core-en", "india"),
        )
        assert parsed.decision == gold["decision"], f"mismatch on {vec['id']}"
        assert resolved["decision"] == gold["decision"]


def test_live_studio_store_integration_end_to_end(tmp_path: Path) -> None:
    from stillcent_sms.studio.ingest import assign_stratified_splits, ingest_global_alerts_v1
    from stillcent_sms.studio.store import StudioStore

    repo = _init_private_git_repo(tmp_path)
    # Copy global-alerts-v1.json into temp repo so ingest_global_alerts_v1 works cleanly
    ga_rel = Path("configs/sms_processing/evaluations/global-alerts-v1.json")
    ga_dest = repo / ga_rel
    ga_dest.parent.mkdir(parents=True, exist_ok=True)
    subset_vectors = _sample_vectors()
    # Add extra distinct templates (distinct merchant words) so train/val/test all get populated
    merchants = [
        "AlphaCafe",
        "BetaMart",
        "GammaBooks",
        "DeltaFoods",
        "EpsilonGear",
        "ZetaPharmacy",
        "EtaBakery",
        "ThetaCinema",
    ]
    extra = [
        {
            "id": f"v-extra-posted-{idx}",
            "region": "IN",
            "source_channel": "sms",
            "source_app_id": None,
            "source_app_display_name": None,
            "primary_currency": "INR",
            "message": f"Paid INR {100 + idx}.00 at {merchant} via Card XX{4000 + idx}.",
            "gold": {
                "decision": "posted",
                "amount": {
                    "value": f"{100 + idx}.00",
                    "currency": "INR",
                    "evidence": {
                        "start_scalar": 5,
                        "end_scalar": 5 + len(f"INR {100 + idx}.00"),
                        "text": f"INR {100 + idx}.00",
                    },
                },
                "direction": {
                    "value": "debit",
                    "evidence": {"start_scalar": 0, "end_scalar": 4, "text": "Paid"},
                },
                "account": {
                    "reference": f"XX{4000 + idx}",
                    "evidence": {
                        "start_scalar": len(f"Paid INR {100 + idx}.00 at {merchant} via Card "),
                        "end_scalar": len(f"Paid INR {100 + idx}.00 at {merchant} via Card ") + 6,
                        "text": f"XX{4000 + idx}",
                    },
                },
                "counterparty": {
                    "value": merchant,
                    "evidence": {
                        "start_scalar": len(f"Paid INR {100 + idx}.00 at "),
                        "end_scalar": len(f"Paid INR {100 + idx}.00 at ") + len(merchant),
                        "text": merchant,
                    },
                },
            },
        }
        for idx, merchant in enumerate(merchants, start=1)
    ]
    all_vecs = subset_vectors + extra
    ga_dest.write_text(json.dumps({"vectors": all_vecs}), encoding="utf-8")

    db_path = repo / "PRIVATE_DATA" / "sms_processing" / "studio" / "test_studio.sqlite3"
    gguf_file = tmp_path / "live-store-test.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 4096)

    gold_by_message = {v["message"]: v["gold"] for v in all_vecs}

    class LiveStoreFakeModel:
        def create_chat_completion(
            self, *, messages: list[dict[str, str]], **kwargs: Any
        ) -> dict[str, Any]:
            system_prompt = messages[0]["content"]
            payload = json.loads(messages[1]["content"])
            gold = gold_by_message[payload["message"]]
            if system_prompt.startswith("stillcent.extractor-prompt-text-only/1"):
                content = json.dumps(project_target_to_format_b(gold), ensure_ascii=False)
            else:
                # Shift offset on Format A posted rows to test StudioStore.get_benchmark_errors
                shifted = json.loads(json.dumps(gold))
                if shifted["decision"] == "posted":
                    shifted["amount"]["evidence"]["start_scalar"] += 1
                    shifted["amount"]["evidence"]["end_scalar"] += 1
                content = json.dumps(shifted, ensure_ascii=False)
            return {
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 150, "completion_tokens": 30},
            }

    with StudioStore(db_path) as store:
        ingest_global_alerts_v1(store, repo)
        assign_stratified_splits(store, train_ratio=0.5, val_ratio=0.1, test_ratio=0.4, seed=7)
        test_rows = store.iter_labeled_rows(split="test")
        assert len(test_rows) >= 2

        result = run_dual_format_benchmark(
            repo,
            gguf=gguf_file,
            source="studio-test",
            db_path=db_path,
            formats=("format_a_offsets", "format_b_text_only"),
            model_name="LiveStore-SLM",
            model_factory=lambda **kwargs: LiveStoreFakeModel(),
            grammar_factory=lambda path: _FakeGrammar(path),
        )

        assert result["status"] == "completed"
        run_a_id = result["runs"]["format_a_offsets"]["run_id"]
        run_b_id = result["runs"]["format_b_text_only"]["run_id"]

        comparison = compare_benchmark_runs(store)
        assert len(comparison) == 2
        by_fmt = {row["grounding_format"]: row for row in comparison}
        assert by_fmt["format_b_text_only"]["strict_end_to_end_exact_match"] == pytest.approx(1.0)
        assert by_fmt["format_b_text_only"]["span_offset_error_rate"] == pytest.approx(0.0)

        # Format B has 0 errors in get_benchmark_errors; Format A captures span_offset_error rows!
        errors_b = store.get_benchmark_errors(run_b_id)
        assert errors_b["total"] == 0
        errors_a = store.get_benchmark_errors(run_a_id)
        assert errors_a["total"] >= 1
        assert "span_offset_error" in errors_a["error_type_counts"]
