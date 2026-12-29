"""Comprehensive unit tests for Dataset Studio core (categorizer, tokenizer, store, ingest)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from stillcent_sms.corpus.grouping import normalized_template
from stillcent_sms.currency import ISO_MINOR_UNITS
from stillcent_sms.extractor import ExtractionValidationError
from stillcent_sms.provenance import PrivateArtifactError
from stillcent_sms.studio import (
    CATEGORY_SPECS,
    MACRO_GROUPS,
    StudioStore,
    assign_stratified_splits,
    build_and_validate_target,
    categorize_template,
    compute_analyzer_prefill,
    default_studio_db_path,
    export_colab_jsonl,
    infer_currency_from_span,
    ingest_global_alerts_v1,
    ingest_sms_json,
    ingest_synthetic_records,
    normalize_amount_decimal,
    tokenize_for_editor,
    verify_split_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _init_temp_private_repo(tmp_path: Path) -> Path:
    """Create a minimal git repo with PRIVATE_DATA ignored plus required prompt assets."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text("PRIVATE_DATA/\n", encoding="utf-8")
    prompts_dir = tmp_path / "configs" / "sms_processing" / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    src_prompt = REPO_ROOT / "configs" / "sms_processing" / "prompts" / "sms-extractor.txt"
    (prompts_dir / "sms-extractor.txt").write_text(
        src_prompt.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# 1. Categorizer tests (all 27 categories + notifications & wallet banners)
# ---------------------------------------------------------------------------


def test_category_specs_exact_27_and_macro_counts() -> None:
    assert len(CATEGORY_SPECS) == 27
    assert set(MACRO_GROUPS) == {"posted_candidate", "hard_negative", "noise"}

    by_macro: dict[str, list[str]] = {k: [] for k in MACRO_GROUPS}
    for cat, spec in CATEGORY_SPECS.items():
        assert set(spec) == {"macro_group", "label", "color"}
        assert spec["color"].startswith("#")
        by_macro[spec["macro_group"]].append(cat)

    assert len(by_macro["posted_candidate"]) == 8
    assert len(by_macro["hard_negative"]) == 11
    assert len(by_macro["noise"]) == 8


@pytest.mark.parametrize(
    ("raw_text", "expected_cat", "expected_macro"),
    [
        # posted_candidate (8)
        (
            "Spent INR 840.00 on Credit Card XX4102 at Synth Roasters.",
            "card_spend",
            "posted_candidate",
        ),
        (
            "Rs. 250.00 debited from A/c XX1234 via UPI to chai@okaxis.",
            "upi_debit",
            "posted_candidate",
        ),
        (
            "Rs. 500.00 credited to your A/c XX1234 via UPI from friend@oksbi.",
            "upi_credit",
            "posted_candidate",
        ),
        (
            "INR 1,250.00 debited from A/c XX4821 at Metro Grocers.",
            "bank_account_debit",
            "posted_candidate",
        ),
        (
            "INR 55,000.00 credited to your A/c XX4821 as salary.",
            "bank_account_credit",
            "posted_candidate",
        ),
        (
            "Refund of Rs. 399.00 credited back to your card XX4102.",
            "refund_reversal",
            "posted_candidate",
        ),
        (
            "Payment of Rs. 12,400.00 received towards your Credit Card XX4102.",
            "cc_bill_payment",
            "posted_candidate",
        ),
        (
            "Cash withdrawn at ATM for Rs. 2,000.00 from A/c XX4821.",
            "atm_cash",
            "posted_candidate",
        ),
        # hard_negative (11)
        (
            "Your OTP is 482910 for purchase of Rs. 1,500.00 at Synth Store.",
            "otp_with_amount",
            "hard_negative",
        ),
        (
            "482910 is your verification code to log in. Do not share this code.",
            "otp_plain",
            "hard_negative",
        ),
        (
            "Your AutoPay mandate for Rs. 499.00 will be debited on 15-May.",
            "autopay_mandate_upcoming",
            "hard_negative",
        ),
        (
            "Statement generated for Card XX4102. Total Due Rs. 8,200.00. Due date 20-May.",
            "bill_due_reminder",
            "hard_negative",
        ),
        (
            "Transaction of Rs. 999.00 on Card XX4102 was declined due to insufficient funds.",
            "failed_or_declined",
            "hard_negative",
        ),
        (
            "Alex has requested Rs. 300.00 via UPI collect request.",
            "collect_or_payment_request",
            "hard_negative",
        ),
        (
            "CDSL e-statement: your demat equity folio NAV summary is ready.",
            "brokerage_demat_investment",
            "hard_negative",
        ),
        (
            "Pre-approved personal loan offer up to 5L with instant loan approval. Apply now!",
            "loan_emi_insurance_offer",
            "hard_negative",
        ),
        (
            "Enjoy flat 20% discount and exclusive offer cashback vouchers. Grab now!",
            "cashback_reward_promo",
            "hard_negative",
        ),
        (
            "Your available balance in A/c XX4821 is Rs. 14,500.00.",
            "balance_or_summary",
            "hard_negative",
        ),
        (
            "HDFC Bank alert: your credit card KYC update and nominee details were registered.",
            "bank_service_security_notice",
            "hard_negative",
        ),
        # noise (8)
        (
            "Alert: 90% of your daily data quota exhausted on Airtel 5G data pack.",
            "telecom_recharge_data",
            "noise",
        ),
        (
            "Your Amazon package with AWB tracking 998123 is out for delivery today.",
            "delivery_ecommerce_order",
            "noise",
        ),
        (
            "IndiGo flight booking confirmed. PNR AB12CD check-in opens soon.",
            "travel_booking_ticket",
            "noise",
        ),
        (
            "Your BESCOM electricity gas bill and FASTag toll receipt is available.",
            "govt_utility_service",
            "noise",
        ),
        (
            "Summer sale at https://example.com/deal save big today! Click here. T&C apply.",
            "general_promo_link",
            "noise",
        ),
        (
            "MoveInSync cab assigned for your office shift pickup at 08:30.",
            "office_commute_cab",
            "noise",
        ),
        (
            "Missed call alert: +919000011111 tried to reach you.",
            "missed_call_voicemail",
            "noise",
        ),
        (
            "Hey, see you at lunch around noon tomorrow!",
            "uncategorized_or_personal",
            "noise",
        ),
    ],
)
def test_categorize_all_27_categories(
    raw_text: str, expected_cat: str, expected_macro: str
) -> None:
    tmpl = normalized_template(raw_text)
    cat, macro = categorize_template(tmpl, source_channel="sms", raw_text=raw_text)
    assert (cat, macro) == (expected_cat, expected_macro)


def test_categorize_notification_headers_and_wallet_tap_banners() -> None:
    # Verb-free wallet tap banners across Google, Samsung, Apple Wallet
    for app in ("Google Wallet", "Samsung Wallet", "Apple Wallet"):
        raw = f"[{app}]\nStarbucks\n$5.75 · Visa ••1234"
        cat, macro = categorize_template(
            normalized_template(raw), source_channel="app_notification", raw_text=raw
        )
        assert (cat, macro) == ("card_spend", "posted_candidate")

    # Even with a merchant name that resembles a noise rule (e.g. Uber), wallet tap stays card_spend
    raw_uber = "[Google Wallet]\nUber\n$14.20 · Visa ••1234"
    assert categorize_template(
        normalized_template(raw_uber), source_channel="app_notification", raw_text=raw_uber
    ) == ("card_spend", "posted_candidate")

    # Declined wallet tap must stay failed_or_declined
    raw_declined = "[Google Wallet]\nPayment declined\n$5.75 · Visa ••1234"
    assert categorize_template(
        normalized_template(raw_declined),
        source_channel="app_notification",
        raw_text=raw_declined,
    ) == ("failed_or_declined", "hard_negative")

    # Refunded wallet tap must stay refund_reversal
    raw_refund = "[Apple Wallet]\nRefunded $5.75 at Coffee Bean"
    assert categorize_template(
        normalized_template(raw_refund), source_channel="app_notification", raw_text=raw_refund
    ) == ("refund_reversal", "posted_candidate")

    # European notification with postfix euro symbol
    raw_eu = "[N26]\nPaid 12,50 € at Boulangerie Nord"
    assert categorize_template(
        normalized_template(raw_eu), source_channel="app_notification", raw_text=raw_eu
    ) == ("bank_account_debit", "posted_candidate")


# ---------------------------------------------------------------------------
# 2. Tokenizer, currency inference, amount normalization, prefill, target builder
# ---------------------------------------------------------------------------


def test_tokenize_for_editor_offsets_lines_emojis_and_punctuation() -> None:
    msg = "[Google Wallet]\n☕️ Starbucks\nSpent ₹1,250.00 (approx $15.00), Card XX1234 & ••4512, Rs.450."
    tokens = tokenize_for_editor(msg)

    # Every token's start/end Unicode-scalar slice matches exact substring
    for idx, tok in enumerate(tokens):
        assert tok["index"] == idx
        assert msg[tok["start_scalar"] : tok["end_scalar"]] == tok["text"]

    texts = [t["text"] for t in tokens]
    assert texts[0] == "[Google Wallet]"
    assert tokens[0]["line"] == 0
    assert "☕️" in texts
    starbucks_tok = next(t for t in tokens if t["text"] == "Starbucks")
    assert starbucks_tok["line"] == 1
    assert "₹1,250.00" in texts
    assert "(" in texts and ")" in texts
    assert "$15.00" in texts
    assert "XX1234" in texts
    assert "••4512" in texts
    assert "Rs.450" in texts
    assert texts[-1] == "."

    # Preserves abbreviations like Rs. and Fr., plus decimals & VPAs
    msg2 = "Paid Fr. 18.50 and 12,50 € to user@okaxis; A$34.50."
    toks2 = tokenize_for_editor(msg2)
    texts2 = [t["text"] for t in toks2]
    assert "Fr." in texts2
    assert "18.50" in texts2
    assert "12,50" in texts2
    assert "user@okaxis" in texts2
    assert "A$34.50" in texts2
    assert texts2[-1] == "."
    for tok in toks2:
        assert msg2[tok["start_scalar"] : tok["end_scalar"]] == tok["text"]


def test_infer_currency_from_span_all_33_and_regional_prefixes() -> None:
    # All 33 ISO-4217 codes in currency.json
    for code in ISO_MINOR_UNITS:
        assert infer_currency_from_span(f"{code} 100", primary_currency="INR") == code
        assert infer_currency_from_span(f"100 {code}", primary_currency="USD") == code

    # Regional prefixes & symbols
    cases = [
        ("S$24.00", "INR", "SGD"),
        ("A$34.50", "INR", "AUD"),
        ("C$62.40", "INR", "CAD"),
        ("HK$88.00", "INR", "HKD"),
        ("NZ$19.95", "INR", "NZD"),
        ("R$49,90", "INR", "BRL"),
        ("Fr. 18.50", "INR", "CHF"),
        ("₹1,250.00", "USD", "INR"),
        ("Rs.450", "USD", "INR"),
        ("12,50 €", "INR", "EUR"),
        ("£8.40", "INR", "GBP"),
        ("120,00 zł", "INR", "PLN"),
        ("¥1500", "INR", "JPY"),
        ("¥1500", "CNY", "CNY"),
        ("$5.75", "INR", "USD"),
        ("$5.75", "CAD", "CAD"),
        ("450.00", "INR", "INR"),
    ]
    for span, primary, expected in cases:
        assert infer_currency_from_span(span, primary_currency=primary) == expected


def test_normalize_amount_decimal() -> None:
    assert normalize_amount_decimal("₹1,250.00", "INR") == "1250.00"
    assert normalize_amount_decimal("Rs. 1,25,000.50", "INR") == "125000.50"
    assert normalize_amount_decimal("₹40", "INR") == "40"
    assert normalize_amount_decimal("12,50 €", "EUR") == "12.50"
    assert normalize_amount_decimal("1.250,50 €", "EUR") == "1250.50"
    assert normalize_amount_decimal("1 250,50 €", "EUR") == "1250.50"
    assert normalize_amount_decimal("JPY 1,500", "JPY") == "1500"
    assert normalize_amount_decimal("KRW 12,000", "KRW") == "12000"
    assert normalize_amount_decimal("VND 50,000", "VND") == "50000"
    # Invalid: zero, two numbers, non-numeric, fractional on 0-decimal currency
    assert normalize_amount_decimal("$0.00", "USD") is None
    assert normalize_amount_decimal("$20.00 (₹1,710.40)", "USD") is None
    assert normalize_amount_decimal("no money here", "INR") is None
    assert normalize_amount_decimal("JPY 10.50", "JPY") is None


def test_compute_analyzer_prefill_and_build_and_validate_target() -> None:
    # 1. Standard posted SMS
    sms = "INR 1,250.00 debited from A/c XX4821 at Synth Cafe."
    prefill = compute_analyzer_prefill(sms, primary_currency="INR")
    assert prefill["suggested_decision"] == "posted"
    assert prefill["currency"] == "INR"
    assert prefill["amount_value"] == "1250.00"
    assert prefill["direction"] == "debit"
    assert prefill["amount_tokens"]
    assert prefill["direction_tokens"]
    assert prefill["account_tokens"]

    built = build_and_validate_target(
        sms,
        decision="posted",
        amount_tokens=prefill["amount_tokens"],
        direction_tokens=prefill["direction_tokens"],
        account_tokens=prefill["account_tokens"],
        counterparty_tokens=prefill["counterparty_tokens"],
        primary_currency="INR",
    )
    assert built["valid"] is True
    assert built["target"]["decision"] == "posted"
    assert built["target"]["amount"]["value"] == "1250.00"
    assert built["target"]["amount"]["currency"] == "INR"
    assert "XX4821" in built["target"]["account"]["reference"]
    assert built["target"]["counterparty"]["value"] == "Synth Cafe"

    # Tapping only the XX4821 token yields exact reference "XX4821"
    sms_toks = tokenize_for_editor(sms)
    idx_acct = next(t["index"] for t in sms_toks if t["text"] == "XX4821")
    built_exact = build_and_validate_target(
        sms,
        decision="posted",
        amount_tokens=prefill["amount_tokens"],
        direction_tokens=prefill["direction_tokens"],
        account_tokens=[idx_acct],
        counterparty_tokens=prefill["counterparty_tokens"],
        primary_currency="INR",
    )
    assert built_exact["valid"] is True
    assert built_exact["target"]["account"]["reference"] == "XX4821"

    # 2. Digit-less notification with account=None
    notif = "[Google Pay]\nPaid ₹40 to Sharma Tea"
    toks = tokenize_for_editor(notif)
    idx_paid = next(t["index"] for t in toks if t["text"] == "Paid")
    idx_amt = next(t["index"] for t in toks if t["text"] == "₹40")
    idx_cp = [t["index"] for t in toks if t["text"] in {"Sharma", "Tea"}]
    built_notif = build_and_validate_target(
        notif,
        decision="posted",
        amount_tokens=[idx_amt],
        direction_tokens=[idx_paid],
        account_tokens=[],
        counterparty_tokens=idx_cp,
        primary_currency="INR",
    )
    assert built_notif["valid"] is True
    assert built_notif["target"]["account"] is None
    assert built_notif["target"]["counterparty"]["value"] == "Sharma Tea"

    # 3. [App Name] header account unwrapping
    built_app_acct = build_and_validate_target(
        notif,
        decision="posted",
        amount_tokens=[idx_amt],
        direction_tokens=[idx_paid],
        account_tokens=[0],  # [Google Pay]
        counterparty_tokens=idx_cp,
        primary_currency="INR",
    )
    assert built_app_acct["valid"] is True
    assert built_app_acct["target"]["account"]["reference"] == "Google Pay"
    assert built_app_acct["target"]["account"]["evidence"]["text"] == "[Google Pay]"

    # 4. Verb-free [Google Wallet] tap banner
    wallet = "[Google Wallet]\nStarbucks\n$5.75 · Visa ••1234"
    wallet_prefill = compute_analyzer_prefill(wallet, primary_currency="USD")
    assert wallet_prefill["suggested_decision"] == "posted"
    assert wallet_prefill["direction"] == "debit"
    assert wallet_prefill["direction_tokens"] == [0]

    w_toks = tokenize_for_editor(wallet)
    w_amt = [t["index"] for t in w_toks if t["text"] == "$5.75"]
    w_acct = [t["index"] for t in w_toks if t["text"] in {"Visa", "••1234"}]
    w_cp = [t["index"] for t in w_toks if t["text"] == "Starbucks"]
    built_wallet = build_and_validate_target(
        wallet,
        decision="posted",
        amount_tokens=w_amt,
        direction_tokens=[0],
        account_tokens=w_acct,
        counterparty_tokens=w_cp,
        primary_currency="USD",
    )
    assert built_wallet["valid"] is True
    assert built_wallet["target"]["direction"]["evidence"]["text"] == "[Google Wallet]"
    assert built_wallet["target"]["amount"]["currency"] == "USD"

    # 5. None / Abstain / Invalid rejection
    assert build_and_validate_target(sms, decision="none")["valid"] is True
    assert build_and_validate_target(sms, decision="abstain")["valid"] is True
    bad = build_and_validate_target(
        sms, decision="posted", amount_tokens=[], direction_tokens=prefill["direction_tokens"]
    )
    assert bad["valid"] is False
    assert bad["reason_code"] == "extractor_missing_amount"


# ---------------------------------------------------------------------------
# 3. StudioStore tests (SQLite WAL/FK/perms, CRUD, overview, queries, benchmarks)
# ---------------------------------------------------------------------------


def test_default_studio_db_path_enforces_private_root(tmp_path: Path) -> None:
    repo = _init_temp_private_repo(tmp_path / "repo")
    db_path = default_studio_db_path(repo)
    assert db_path == (repo / "PRIVATE_DATA/sms_processing/studio/dataset_studio.sqlite3").resolve()

    # Sibling git repo without PRIVATE_DATA in .gitignore must fail closed
    unignored = tmp_path / "unignored"
    unignored.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=unignored, check=True)
    with pytest.raises(PrivateArtifactError):
        default_studio_db_path(unignored)


def test_studio_store_pragmas_permissions_upsert_labels_and_queries(tmp_path: Path) -> None:
    db_dir = tmp_path / "private_studio"
    db_path = db_dir / "dataset_studio.sqlite3"

    with StudioStore(db_path) as store:
        # Check WAL mode, foreign keys ON, and 0700/0600 permissions
        journal_mode = store._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk_enabled = store._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert int(fk_enabled) == 1
        assert stat.S_IMODE(os.stat(db_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(db_path).st_mode) == 0o600

        records = [
            {
                "source_id": "s1",
                "dataset_origin": "real_sms",
                "source_channel": "sms",
                "sender": "AD-HDFCBK",
                "primary_currency": "INR",
                "received_at_iso": "2025-07-01T10:00:00Z",
                "text": "INR 1,250.00 debited from A/c XX4821 at Synth Cafe.",
            },
            {
                "source_id": "s2",
                "dataset_origin": "real_sms",
                "source_channel": "sms",
                "sender": "AD-HDFCBK",
                "primary_currency": "INR",
                "received_at_iso": "2025-07-02T11:00:00Z",
                "text": "INR 650.00 debited from A/c XX4821 at Synth Cafe.",
            },
            {
                "source_id": "s3",
                "dataset_origin": "real_sms",
                "source_channel": "sms",
                "sender": "VM-OTPBK",
                "primary_currency": "INR",
                "received_at_iso": "2025-08-05T12:00:00Z",
                "text": "Your OTP is 482910 for purchase of Rs. 999.00 at Synth Shop.",
            },
            {
                "source_id": "s_out",
                "dataset_origin": "real_sms",
                "source_channel": "sms",
                "sender": "ME",
                "is_from_me": True,
                "primary_currency": "INR",
                "received_at_iso": "2025-08-06T12:00:00Z",
                "text": "Paid you Rs. 500 back!",
            },
        ]
        res1 = store.upsert_sources(records)
        assert res1 == {"inserted": 4, "updated": 0, "total": 4}

        # Save valid label on s1
        valid_target = {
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
                "reference": "XX4821",
                "evidence": {"start_scalar": 30, "end_scalar": 36, "text": "XX4821"},
            },
            "counterparty": {
                "value": "Synth Cafe",
                "evidence": {"start_scalar": 40, "end_scalar": 50, "text": "Synth Cafe"},
            },
        }
        saved = store.save_label(
            "s1",
            valid_target,
            label_origin="human",
            notes="verified",
            used_analyzer_prefill=True,
        )
        assert saved["decision"] == "posted"
        assert saved["used_analyzer_prefill"] is True

        # Reject invalid offset strictly
        bad_target = json.loads(json.dumps(valid_target))
        bad_target["amount"]["evidence"]["start_scalar"] = 1
        with pytest.raises((ValueError, ExtractionValidationError)):
            store.save_label("s1", bad_target)

        # Reject extra fields on none
        with pytest.raises((ValueError, ExtractionValidationError)):
            store.save_label("s3", {"decision": "none", "extra": 1})

        # Reject unknown source_id
        with pytest.raises(KeyError):
            store.save_label("missing_id", {"decision": "none"})

        # Re-upserting must NOT wipe existing labels!
        res2 = store.upsert_sources(records)
        assert res2 == {"inserted": 0, "updated": 4, "total": 4}
        s1 = store.get_source("s1")
        assert s1 is not None
        assert s1["labeled"] is True
        assert s1["label"]["target"]["amount"]["value"] == "1250.00"
        assert s1["template_row_count"] == 2
        assert s1["template_slm_count"] == 2

        # Save none label on prefilter-excluded OTP s3
        store.save_label("s3", {"decision": "none"}, label_origin="human")

        # iter_labeled_rows filters prefilter-excluded by default
        slm_labeled = store.iter_labeled_rows()
        assert [r["source_id"] for r in slm_labeled] == ["s1"]
        all_labeled = store.iter_labeled_rows(include_prefilter_excluded=True)
        assert [r["source_id"] for r in all_labeled] == ["s1", "s3"]

        # query_sources filters & representatives_only
        reps = store.query_sources(representatives_only=True)
        assert reps["total"] == 2  # 2 unique incoming templates (s1/s2 share one, s3 is another)
        only_labeled = store.query_sources(labeled=True)
        assert only_labeled["total"] == 2
        search_res = store.query_sources(search="Synth Cafe")
        assert search_res["total"] == 2
        month_res = store.query_sources(received_month="2025-07")
        assert month_res["total"] == 2

        # overview_stats completeness
        stats = store.overview_stats()
        assert stats["total_rows"] == 4
        assert stats["incoming_rows"] == 3
        assert stats["outgoing_rows"] == 1
        assert stats["unique_templates"] == 2
        assert stats["reaches_slm_rows"] == 2
        assert stats["reaches_slm_templates"] == 1
        assert stats["labeled_rows"] == 2
        assert stats["labeled_slm_rows"] == 1
        assert stats["labeled_templates"] == 2
        assert len(stats["macro_composition"]) == 3
        assert len(stats["category_composition"]) == 2
        assert len(stats["funnel"]) >= 7
        assert stats["template_pareto"]["points"]
        assert stats["channels"][0]["source_channel"] == "sms"
        assert len(stats["top_senders"]) >= 1
        assert [t["received_month"] for t in stats["timeline"]] == ["2025-07", "2025-08"]
        assert stats["split_isolation"]["ok"] is True

        # delete_label + audit history
        assert store.delete_label("s3") is True
        assert store.delete_label("s3") is False
        history_count = store._conn.execute(
            "SELECT COUNT(*) FROM label_history WHERE source_id = 's3'"
        ).fetchone()[0]
        assert history_count == 2  # 1 save + 1 delete


def test_studio_store_benchmark_runs_and_error_inspector(tmp_path: Path) -> None:
    db_path = tmp_path / "bench.sqlite3"
    with StudioStore(db_path) as store:
        store.upsert_sources(
            [
                {
                    "source_id": "row-1",
                    "text": "INR 500.00 debited from A/c XX1234 at Cafe Zero.",
                    "sender": "AD-BANK",
                },
                {
                    "source_id": "row-2",
                    "text": "Your OTP is 123456 for Rs. 500.00.",
                    "sender": "AD-BANK",
                },
            ]
        )
        run_id = store.save_benchmark_run(
            {
                "run_id": "run-alpha",
                "model_name": "LFM2.5-1.2B-Instruct-Q4_K_M",
                "gguf_size_mb": 731.4,
                "grounding_format": "format_a_offsets",
                "dataset_source": "studio-test",
                "split": "test",
                "status": "completed",
                "row_count": 2,
                "metrics": {
                    "decision": {"accuracy": 0.5},
                    "exact_match": {"strict_end_to_end_exact_match": 0.5},
                    "per_field": {"span_offset_error_rate": 0.5},
                    "efficiency": {"tokens_per_sec": 85.2, "gguf_size_mb": 731.4},
                },
            },
            [
                {
                    "row_id": "row-1",
                    "source_id": "row-1",
                    "source_channel": "sms",
                    "gold_decision": "posted",
                    "predicted_decision": "posted",
                    "gold": {"decision": "posted"},
                    "predicted": {"decision": "posted"},
                    "is_exact_match": True,
                    "is_strict_coord_match": True,
                    "span_offset_error": False,
                    "latency_ms": 110.0,
                    "completion_tokens": 64,
                },
                {
                    "row_id": "row-2",
                    "source_id": "row-2",
                    "source_channel": "sms",
                    "gold_decision": "none",
                    "predicted_decision": "posted",
                    "gold": {"decision": "none"},
                    "predicted": {"decision": "posted"},
                    "raw_output": '{"decision":"posted"}',
                    "is_exact_match": False,
                    "is_strict_coord_match": False,
                    "span_offset_error": True,
                    "error_type": "false_positive_posted",
                    "reason_code": "extractor_evidence_mismatch",
                    "latency_ms": 125.0,
                    "completion_tokens": 70,
                },
            ],
        )
        assert run_id == "run-alpha"
        runs = store.list_benchmark_runs()
        assert len(runs) == 1
        assert runs[0]["metrics"]["efficiency"]["tokens_per_sec"] == 85.2

        fetched = store.get_benchmark_run("run-alpha")
        assert fetched is not None
        assert fetched["model_name"] == "LFM2.5-1.2B-Instruct-Q4_K_M"
        assert store.get_benchmark_run("nonexistent") is None

        errs = store.get_benchmark_errors("run-alpha")
        assert errs["total"] == 1
        assert errs["error_type_counts"] == {"false_positive_posted": 1}
        assert errs["items"][0]["row_id"] == "row-2"
        assert errs["items"][0]["text"] == "Your OTP is 123456 for Rs. 500.00."
        assert (
            store.get_benchmark_errors("run-alpha", error_type="other_error")["total"] == 0
        )


# ---------------------------------------------------------------------------
# 4. Ingest, Union-Find Splits, Global Alerts V1, and Colab Export
# ---------------------------------------------------------------------------


def test_ingest_sms_json_synthetic_global_alerts_splits_and_export(tmp_path: Path) -> None:
    repo = _init_temp_private_repo(tmp_path)
    db_path = default_studio_db_path(repo)

    # Create a synthetic SMS export JSON (100% invented!)
    sms_json = tmp_path / "synthetic_sms_export.json"
    sms_rows = [
        {
            "id": 101,
            "date": "2025-07-01T09:00:00Z",
            "sender": "AD-HDFCBK",
            "is_from_me": False,
            "text": "INR 500.00 debited from A/c XX1111 at Cafe Alpha.",
        },
        {
            "id": 102,
            "date": "2025-07-02T09:00:00Z",
            "sender": "AD-HDFCBK",
            "is_from_me": False,
            "text": "INR 750.00 debited from A/c XX1111 at Cafe Alpha.",
        },
        {
            "id": 103,
            "date": "2025-07-03T09:00:00Z",
            "sender": "ME",
            "is_from_me": True,
            "text": "Sent Rs. 200 to you just now.",
        },
    ]
    sms_json.write_text(json.dumps(sms_rows), encoding="utf-8")

    # Invented synthetic multi-channel records
    synth_records = [
        {
            "source_id": "synth:1",
            "external_id": "1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "app_notification",
            "source_app_id": "com.google.android.apps.walletnfcrel",
            "source_app_display_name": "Google Wallet",
            "sender": "Google Wallet",
            "primary_currency": "USD",
            "received_at_iso": "2025-07-10T10:00:00Z",
            "text": "[Google Wallet]\nStarbucks\n$5.75 · Visa ••1234",
            "archetype": "wallet_tap",
            "gold": {
                "decision": "posted",
                "amount": {
                    "value": "5.75",
                    "currency": "USD",
                    "evidence": {"start_scalar": 26, "end_scalar": 31, "text": "$5.75"},
                },
                "direction": {
                    "value": "debit",
                    "evidence": {"start_scalar": 0, "end_scalar": 15, "text": "[Google Wallet]"},
                },
                "account": {
                    "reference": "Visa ••1234",
                    "evidence": {"start_scalar": 34, "end_scalar": 45, "text": "Visa ••1234"},
                },
                "counterparty": {
                    "value": "Starbucks",
                    "evidence": {"start_scalar": 16, "end_scalar": 25, "text": "Starbucks"},
                },
            },
        },
        {
            "source_id": "synth:2",
            "external_id": "2",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "email_notification",
            "source_app_id": "com.google.android.gm",
            "source_app_display_name": "Gmail",
            "sender": "Gmail",
            "primary_currency": "EUR",
            "received_at_iso": "2025-07-11T10:00:00Z",
            "text": "[Gmail]\nYour card statement is ready. Amount due 120,00 € by 25-Jul.",
            "archetype": "hard_negative",
            "gold": {"decision": "none"},
        },
    ]

    with StudioStore(db_path) as store:
        sms_summary = ingest_sms_json(store, sms_json, primary_currency="INR")
        assert sms_summary["total_read"] == 3
        assert sms_summary["incoming"] == 2
        assert sms_summary["outgoing"] == 1
        assert sms_summary["unique_templates"] == 1  # id 101 and 102 share the same template!

        # Verify outgoing marked excluded_outgoing
        out_row = store.get_source("sms:103")
        assert out_row is not None
        assert out_row["split"] == "excluded_outgoing"
        assert out_row["is_from_me"] is True

        # Ingest synthetic records + programmatic labels
        synth_summary = ingest_synthetic_records(store, synth_records)
        assert synth_summary["inserted"] == 2
        assert synth_summary["labeled"] == 2

        # Ingest real global-alerts-v1.json (326 synthetic vectors!)
        ga_summary = ingest_global_alerts_v1(store, REPO_ROOT)
        assert ga_summary["total_read"] == 326
        assert ga_summary["labeled"] == 326

        # Assign template- and exact-body-disjoint stratified splits
        split_res = assign_stratified_splits(store, seed=42)
        assert split_res["isolation"]["ok"] is True
        assert split_res["isolation"]["template_overlaps"] == 0
        assert split_res["isolation"]["exact_body_overlaps"] == 0
        assert split_res["counts"]["train"] > 0
        assert split_res["counts"]["val"] > 0
        assert split_res["counts"]["test"] > 0
        assert split_res["counts"]["excluded_outgoing"] == 1

        # sms:101 and sms:102 share the same template -> MUST be in the same split
        assert store.get_source("sms:101")["split"] == store.get_source("sms:102")["split"]

        # Running assign_stratified_splits with reset=False preserves existing splits
        before_splits = {
            r["source_id"]: r["split"]
            for r in store.query_sources(limit=500)["items"]
        }
        assign_stratified_splits(store, seed=99, reset=False)
        after_splits = {
            r["source_id"]: r["split"]
            for r in store.query_sources(limit=500)["items"]
        }
        assert before_splits == after_splits

        # Export outside PRIVATE_DATA/sms_processing/ MUST be rejected
        with pytest.raises(PrivateArtifactError):
            export_colab_jsonl(store, repo, tmp_path / "public_leak")

        # Export to private dir succeeds
        export_dir = repo / "PRIVATE_DATA" / "sms_processing" / "exports" / "run1"
        manifest = export_colab_jsonl(store, repo, export_dir)
        assert manifest["contract"] == "stillcent.studio-colab-export/1"
        assert manifest["split_isolation"]["ok"] is True
        assert manifest["total_exported_rows"] > 0

        # Verify manifest contains ZERO raw message text
        manifest_text = (export_dir / "export_manifest.json").read_text(encoding="utf-8")
        assert "Starbucks" not in manifest_text
        assert "Cafe Alpha" not in manifest_text

        # Inspect exported JSONL rows for Format A + Format B + real advisory_evidence
        all_exported: list[dict] = []
        for split_name in ("train", "val", "test"):
            p = export_dir / f"{split_name}.jsonl"
            assert p.exists()
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    all_exported.append(json.loads(line))

        assert len(all_exported) == manifest["total_exported_rows"]
        posted_rows = [r for r in all_exported if r["target_format_a"]["decision"] == "posted"]
        assert posted_rows
        sample = posted_rows[0]
        assert sample["extractor_input"]["contract"] == "stillcent.alert-extractor-input/2"
        assert isinstance(sample["extractor_input"]["advisory_evidence"], list)
        assert isinstance(sample["target_format_a"]["amount"]["evidence"], dict)
        assert isinstance(sample["target_format_b"]["amount"]["evidence"], str)
        assert (
            sample["target_format_b"]["amount"]["evidence"]
            == sample["target_format_a"]["amount"]["evidence"]["text"]
        )
        assert [m["role"] for m in sample["messages_format_a"]] == [
            "system",
            "user",
            "assistant",
        ]
        assert [m["role"] for m in sample["messages_format_b"]] == [
            "system",
            "user",
            "assistant",
        ]

        # Inject deliberate leakage -> verify_split_isolation detects it and export refuses!
        store._conn.execute("UPDATE sources SET split = 'train' WHERE source_id = 'sms:101'")
        store._conn.execute("UPDATE sources SET split = 'test' WHERE source_id = 'sms:102'")
        store._conn.commit()
        leaked = verify_split_isolation(store)
        assert leaked["ok"] is False
        assert leaked["template_overlaps"] == 1
        with pytest.raises(ValueError, match="split isolation"):
            export_colab_jsonl(store, repo, export_dir)
