"""Tests for the research-backed synthetic multi-channel dataset generator."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import pytest

from stillcent_sms.corpus.grouping import normalized_template
from stillcent_sms.extractor import (
    EXTRACTOR_CONTRACT,
    EXTRACTOR_INPUT_CONTRACT,
    parse_and_normalize_extraction,
)
from stillcent_sms.prefilter import prefilter
from stillcent_sms.studio.synthetic import (
    DATASET_ORIGIN,
    DEFAULT_ENABLED_PROFILES,
    TEMPLATE_COUNT,
    TEMPLATE_SPECS,
    RenderedAlert,
    generate_synthetic_dataset,
    write_synthetic_jsonl,
)


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "sms_processing"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_rendered_alert_tracks_exact_unicode_scalar_spans_with_non_bmp_emoji() -> None:
    rendered = (
        RenderedAlert()
        .header("Monzo")
        .nl()
        .literal("💳 Cedar Roast Coffee")
        .nl()
        .literal("You ")
        .tag("direction", "spent")
        .literal(" ")
        .tag("amount", "£4.50")
        .literal(" at ")
        .tag("counterparty", "Cedar Roast Coffee")
    )
    text = rendered.text
    for role, expected_text in (
        ("direction", "spent"),
        ("amount", "£4.50"),
        ("counterparty", "Cedar Roast Coffee"),
    ):
        span = rendered.require_span(role)
        assert text[span.start_scalar : span.end_scalar] == expected_text
        assert span.text == expected_text

    # Non-BMP emoji ("💳") counts as 1 Unicode scalar, not 4 UTF-8 bytes or 2 UTF-16 units.
    emoji_idx = text.index("💳")
    dir_span = rendered.require_span("direction")
    assert dir_span.start_scalar > emoji_idx
    assert text[dir_span.start_scalar : dir_span.end_scalar] == "spent"

    with pytest.raises(ValueError, match="duplicate"):
        rendered.tag("amount", "£1.00")
    with pytest.raises(ValueError, match="non-empty"):
        RenderedAlert().tag("amount", "")


def test_template_catalog_exceeds_100_variations_and_covers_all_archetypes() -> None:
    assert TEMPLATE_COUNT >= 100
    assert len(TEMPLATE_SPECS) == TEMPLATE_COUNT
    archetypes = {spec.archetype for spec in TEMPLATE_SPECS}
    assert archetypes == {
        "in_upi_push",
        "global_bank_push",
        "wallet_tap",
        "p2p_push",
        "email_alert",
        "global_sms",
        "hard_negative",
        "abstain",
    }


def test_deterministic_reproducibility_and_seed_variation() -> None:
    batch_a = generate_synthetic_dataset(ROOT, count=80, seed=1337, include_advisory=True)
    batch_b = generate_synthetic_dataset(ROOT, count=80, seed=1337, include_advisory=True)
    batch_c = generate_synthetic_dataset(ROOT, count=80, seed=2026, include_advisory=True)

    assert len(batch_a) == 80
    assert batch_a == batch_b
    assert [r["text"] for r in batch_a] != [r["text"] for r in batch_c]

    no_adv = generate_synthetic_dataset(ROOT, count=20, seed=7, include_advisory=False)
    assert len(no_adv) == 20
    assert all("extractor_input" not in r for r in no_adv)

    assert generate_synthetic_dataset(ROOT, count=0, seed=42) == []
    with pytest.raises(ValueError, match="non-negative"):
        generate_synthetic_dataset(ROOT, count=-1)


def test_full_batch_strict_schema_spans_prefilter_and_diversity() -> None:
    records = generate_synthetic_dataset(ROOT, count=300, seed=42, include_advisory=True)
    assert len(records) == 300

    gold_validator = jsonschema.Draft202012Validator(
        _load_json(CONFIGS / "schemas" / "sms-extractor.schema.json")
    )
    input_validator = jsonschema.Draft202012Validator(
        _load_json(CONFIGS / "schemas" / "sms-extractor-input.schema.json")
    )
    app_catalog = _load_json(CONFIGS / "profiles" / "app-catalog.json")
    valid_packages = {
        pkg for app in app_catalog["apps"] for pkg in app.get("android_packages", [])
    }
    valid_display_names = {app["display_name"] for app in app_catalog["apps"]}

    required_keys = {
        "source_id",
        "external_id",
        "dataset_origin",
        "source_channel",
        "source_app_id",
        "source_app_display_name",
        "sender",
        "sender_family",
        "primary_currency",
        "received_at_iso",
        "text",
        "archetype",
        "gold",
        "extractor_input",
    }

    seen_source_ids: set[str] = set()
    normalized_templates: set[str] = set()
    channels: set[str] = set()
    archetypes: set[str] = set()
    decisions: set[str] = set()
    currencies: set[str] = set()

    for rec in records:
        assert required_keys.issubset(rec.keys())
        assert rec["dataset_origin"] == DATASET_ORIGIN
        assert rec["source_id"] not in seen_source_ids
        seen_source_ids.add(rec["source_id"])

        channel = rec["source_channel"]
        channels.add(channel)
        archetypes.add(rec["archetype"])
        currencies.add(rec["primary_currency"])
        text = rec["text"]
        normalized_templates.add(normalized_template(text))

        if channel == "sms":
            assert rec["source_app_id"] is None
            assert rec["source_app_display_name"] is None
            assert not text.startswith("[")
        else:
            assert channel in {"app_notification", "email_notification"}
            assert rec["source_app_id"] in valid_packages
            assert rec["source_app_display_name"] in valid_display_names
            assert text.startswith(f"[{rec['source_app_display_name']}]\n")

        gold = rec["gold"]
        decisions.add(gold["decision"])
        gold_validator.validate(gold)

        parsed = parse_and_normalize_extraction(
            json.dumps(gold, ensure_ascii=False),
            text,
            primary_currency=rec["primary_currency"],
            enabled_profile_ids=DEFAULT_ENABLED_PROFILES,
            strict_span_coordinates=True,
        )
        assert parsed.decision == gold["decision"]

        if gold["decision"] == "posted":
            # Verify every single posted alert passes the deterministic prefilter.
            assert prefilter(text).decision == "pass"
            # Verify exact Unicode-scalar substring grounding for every present field.
            for field in ("amount", "direction", "account", "counterparty"):
                item = gold[field]
                if item is not None:
                    ev = item["evidence"]
                    assert text[ev["start_scalar"] : ev["end_scalar"]] == ev["text"]

        ext_in = rec["extractor_input"]
        input_validator.validate(ext_in)
        assert ext_in["contract"] == EXTRACTOR_INPUT_CONTRACT
        assert ext_in["output_contract"] == EXTRACTOR_CONTRACT
        assert ext_in["message"] == text
        assert ext_in["source_channel"] == channel

    assert channels == {"sms", "app_notification", "email_notification"}
    assert archetypes == {
        "in_upi_push",
        "global_bank_push",
        "wallet_tap",
        "p2p_push",
        "email_alert",
        "global_sms",
        "hard_negative",
        "abstain",
    }
    assert decisions == {"posted", "none", "abstain"}
    assert len(normalized_templates) >= 100
    assert {"INR", "USD", "GBP", "EUR", "JPY", "KRW", "VND", "AUD", "SGD", "CAD", "AED"}.issubset(
        currencies
    )


def test_coverage_of_all_research_backed_feature_families() -> None:
    records = generate_synthetic_dataset(ROOT, count=300, seed=42, include_advisory=False)
    posted = [r for r in records if r["gold"]["decision"] == "posted"]
    hard_neg = [r for r in records if r["archetype"] == "hard_negative"]
    abstain = [r for r in records if r["archetype"] == "abstain"]

    # 1. Digit-less account=None alerts (especially Indian UPI & P2P) + masked/VPA alerts
    in_upi = [r for r in posted if r["archetype"] == "in_upi_push"]
    assert any(r["gold"]["account"] is None for r in in_upi)
    assert any(
        r["gold"]["account"] is not None and "@" in r["gold"]["account"]["reference"]
        for r in in_upi
    )
    assert any(
        r["gold"]["account"] is not None and "@" not in r["gold"]["account"]["reference"]
        for r in in_upi
    )

    # 2. Verb-free wallet tap banners (Google Wallet & Samsung Wallet) with direction on [App Name]
    wallet_taps = [r for r in posted if r["archetype"] == "wallet_tap"]
    assert any(r["gold"]["direction"]["evidence"]["text"] == "[Google Wallet]" for r in wallet_taps)
    assert any(
        r["gold"]["direction"]["evidence"]["text"] == "[Samsung Wallet]" for r in wallet_taps
    )
    assert any(r["gold"]["account"] is None for r in wallet_taps)

    # 3. European comma-decimals (12,50 €), dot+comma (1.250,50 €), and space-grouped (1 250,50 €)
    amt_ev_texts = [r["gold"]["amount"]["evidence"]["text"] for r in posted]
    assert any(re.search(r"^\d+,\d{2}\s*€$", t) for t in amt_ev_texts)
    assert any(re.search(r"\d+\.\d{3},\d{2}\s*€", t) for t in amt_ev_texts)
    assert any(re.search(r"\d+[ \u00a0]\d{3},\d{2}\s*(?:€|kr)", t) for t in amt_ev_texts)

    # 4. Dual-currency FX alerts
    texts = [r["text"] for r in posted]
    assert any("(approx ₹" in t for t in texts)
    assert any(re.search(r"£[\d,.]+\s*\(€[\d,.]+\)", t) for t in texts)

    # 5. Regional currency prefixes (A$, S$, C$, HK$, NZ$, R$, Fr.)
    for prefix in ("A$", "S$", "C$", "HK$", "NZ$", "R$", "Fr."):
        assert any(t.startswith(prefix) for t in amt_ev_texts), f"missing prefix {prefix}"

    # 6. 0-decimal currencies (JPY, KRW, VND) with integer-only canonical values
    for zero_cur in ("JPY", "KRW", "VND"):
        matches = [r for r in posted if r["gold"]["amount"]["currency"] == zero_cur]
        assert matches, f"missing 0-decimal currency {zero_cur}"
        assert all("." not in r["gold"]["amount"]["value"] for r in matches)

    # 7. Email alerts via Gmail and Outlook including credit card bill payment received
    emails = [r for r in posted if r["archetype"] == "email_alert"]
    assert {r["source_app_display_name"] for r in emails} == {"Gmail", "Outlook"}
    assert any(
        r["gold"]["direction"]["value"] == "credit" and r["gold"]["counterparty"] is None
        for r in emails
    )

    # 8. Hard negatives cover collect requests, declined Google Wallet, pre-auth holds,
    #    statement/bill-due emails, OTPs with amounts, cashback promos, OS-redacted, group summary.
    hn_texts = [r["text"] for r in hard_neg]
    assert all(r["gold"] == {"decision": "none"} for r in hard_neg)
    assert any("requested" in t.lower() for t in hn_texts)
    assert any(t.startswith("[Google Wallet]\nPayment declined\n") for t in hn_texts)
    assert any("hold" in t.lower() for t in hn_texts)
    assert any(
        r["source_channel"] == "email_notification" and "statement" in r["text"].lower()
        for r in hard_neg
    )
    assert any(
        r["source_channel"] == "email_notification" and "due" in r["text"].lower()
        for r in hard_neg
    )
    assert any("otp" in t.lower() or "security code" in t.lower() for t in hn_texts)
    assert any("cashback" in t.lower() for t in hn_texts)
    assert any("Sensitive notification content hidden" in t for t in hn_texts)
    assert any(re.search(r"\d+ new notifications", t) for t in hn_texts)

    # 9. Deliberate abstain cases
    assert len(abstain) >= 6
    assert all(r["gold"] == {"decision": "abstain"} for r in abstain)


def test_write_synthetic_jsonl_roundtrip_and_aggregate_safe_summary(tmp_path: Path) -> None:
    records = generate_synthetic_dataset(ROOT, count=60, seed=99, include_advisory=True)
    out_file = tmp_path / "nested" / "synthetic_multi_channel.jsonl"
    summary = write_synthetic_jsonl(records, out_file)

    assert out_file.exists()
    raw_bytes = out_file.read_bytes()
    assert b"\r\n" not in raw_bytes  # Unix LF line endings enforced.

    loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines()]
    assert loaded == records

    assert summary["count"] == 60
    assert summary["output_path"] == str(out_file)
    assert sum(summary["by_channel"].values()) == 60
    assert sum(summary["by_archetype"].values()) == 60
    assert sum(summary["by_decision"].values()) == 60
    assert summary["unique_templates"] > 0

    # Summary must remain aggregate-safe (no raw alert text embedded).
    summary_json = json.dumps(summary)
    assert "[Google Wallet]" not in summary_json
    assert "Cedar Roast Coffee" not in summary_json
