"""Research-backed synthetic multi-channel alert dataset generator.

Generates deterministic, 100% invented multi-channel alerts (SMS, app push
notifications, and banking email notifications) across India and global markets
with exact Unicode-scalar ground-truth spans recorded by construction via
``RenderedAlert``. Every generated record is programmatically verified against
``sms-extractor.schema.json``, ``parse_and_normalize_extraction(...,
strict_span_coordinates=True)``, ``prefilter(...)``, and (when advisory evidence
is attached) ``sms-extractor-input.schema.json``.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import jsonschema

from ..analyzer import ANALYSIS_CONTRACT_V3, DeterministicSmsAnalyzer
from ..corpus.grouping import normalized_template, sender_family as normalize_sender_family
from ..currency import ISO_MINOR_UNITS, CurrencyContext
from ..extractor import (
    EXTRACTOR_CONTRACT,
    EXTRACTOR_INPUT_CONTRACT,
    build_extractor_input,
    parse_and_normalize_extraction,
)
from ..prefilter import prefilter
from ..types import TimestampProvenance


DATASET_ORIGIN = "synthetic_multi_channel"
DEFAULT_ENABLED_PROFILES: tuple[str, ...] = ("core-en", "india")

ARCHETYPE_WEIGHTS: dict[str, float] = {
    "in_upi_push": 0.18,
    "global_bank_push": 0.22,
    "wallet_tap": 0.10,
    "p2p_push": 0.10,
    "email_alert": 0.12,
    "global_sms": 0.13,
    "hard_negative": 0.11,
    "abstain": 0.04,
}


# ---------------------------------------------------------------------------
# 100% invented synthetic entity pools (zero real personal data)
# ---------------------------------------------------------------------------

_IN_MERCHANTS: tuple[str, ...] = (
    "Nectar Mart",
    "Tamarind Kitchen",
    "Saffron Grocers",
    "Deccan Roasters",
    "Lotus Pharmacy",
    "Banyan Books",
    "Monsoon Cabs",
    "Chai Junction",
    "Indigo Fresh",
    "Marigold Bakery",
    "Kaveri Supermart",
    "Vindhya Electronics",
    "Pebble Foods",
    "Grove Organics",
    "Nilgiri Tea House",
    "Coral Express",
    "Banyan Opticals",
    "Malabar Spice Co",
    "Solace Diagnostics",
    "Veranda Cafe",
)

_GLOBAL_MERCHANTS: tuple[str, ...] = (
    "Cedar Roast Coffee",
    "Northgate Grocers",
    "Brightleaf Pharmacy",
    "Harbor Books",
    "Metro Transit Pass",
    "Cobalt Bakery",
    "Pinecone Market",
    "Solstice Cinema",
    "Riverbend Bistro",
    "Lumen Electronics",
    "Alder Hardware",
    "Crestview Fuel",
    "Velvet Noodle Bar",
    "Orchard Fresh",
    "Summit Outdoors",
    "Skyline Diner",
    "Bayside Optics",
    "Kestrel Florist",
    "Juniper Pantry",
    "Copper Kettle Cafe",
    "Atelier Boulangerie",
    "Harborview Deli",
    "Maple Roasters",
    "Pacific Mart",
)

_IN_PEOPLE: tuple[str, ...] = (
    "Aarav Kulkarni",
    "Meera Nair",
    "Rohan Deshmukh",
    "Kavya Menon",
    "Vikram Joshi",
    "Neha Subramanian",
    "Siddharth Rao",
    "Ananya Chatterjee",
    "Devika Iyer",
    "Pranav Verma",
    "Ishaan Bhatia",
    "Tanvi Gokhale",
)

_GLOBAL_PEOPLE: tuple[str, ...] = (
    "Hannah Mercer",
    "Liam Carter",
    "Clara Lindqvist",
    "Noah Takahashi",
    "Maya Okafor",
    "Lucas Morales",
    "Elena Novak",
    "Daniel Park",
    "Chloe Beaumont",
    "Owen Gallagher",
    "Sofia Almeida",
    "Marcus Reid",
)

_IN_EMPLOYERS: tuple[str, ...] = (
    "Veridian Labs Pvt Ltd",
    "Kestrel Cloud Systems",
    "Northstar Analytics IN",
    "Solstice Tech Services",
    "Banyan Softworks Ltd",
)

_GLOBAL_EMPLOYERS: tuple[str, ...] = (
    "Northstar Dynamics Inc",
    "Cobalt Systems Ltd",
    "Alder Creek Studio",
    "Helios Logistics Corp",
    "Meridian Research Group",
)

_IN_VPAS: tuple[str, ...] = (
    "synth.arun@okaxis",
    "demo.meera@okhdfcbank",
    "test.rohan@ybl",
    "sample.kavya@okicici",
    "user.vikram@ibl",
    "acct.neha@axl",
)

_IN_BANK_CARDS: tuple[str, ...] = (
    "HDFC Regalia",
    "ICICI Coral",
    "Axis Magnus",
    "SBI Prime",
    "Kotak Zen",
)

_P2P_MEMOS: tuple[str, ...] = (
    "dinner split",
    "concert tickets",
    "coffee run",
    "groceries",
    "cab fare",
    "lunch",
    "movie night",
    "weekend trip",
)

_SHORT_MONTHS: tuple[str, ...] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


# ---------------------------------------------------------------------------
# Span-Tracking Template Builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecordedSpan:
    """Exact 0-based half-open Unicode-scalar span recorded during rendering."""

    start_scalar: int
    end_scalar: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_scalar": self.start_scalar,
            "end_scalar": self.end_scalar,
            "text": self.text,
        }


class RenderedAlert:
    """Deterministic span-tracking alert builder.

    Constructs canonical UTF-8 alert text from typed literal and tagged segments
    so every evidence span is recorded by construction with exact 0-based
    Unicode-scalar coordinates (never post-hoc substring searching).
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._cursor: int = 0
        self._spans: dict[str, RecordedSpan] = {}

    def literal(self, text: str) -> RenderedAlert:
        if text:
            self._parts.append(text)
            self._cursor += len(text)
        return self

    def nl(self) -> RenderedAlert:
        return self.literal("\n")

    def tag(self, role: str, text: str) -> RenderedAlert:
        if not text:
            raise ValueError(f"tagged span {role!r} must be non-empty")
        if role in self._spans:
            raise ValueError(f"duplicate tagged span role: {role!r}")
        start = self._cursor
        self._parts.append(text)
        self._cursor += len(text)
        self._spans[role] = RecordedSpan(start, self._cursor, text)
        return self

    def header(self, app_display_name: str, *, tag_as: str | None = None) -> RenderedAlert:
        header_text = f"[{app_display_name}]"
        if tag_as is not None:
            return self.tag(tag_as, header_text)
        return self.literal(header_text)

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def span(self, role: str) -> RecordedSpan | None:
        return self._spans.get(role)

    def require_span(self, role: str) -> RecordedSpan:
        span = self._spans.get(role)
        if span is None:
            raise ValueError(f"missing required span role: {role!r}")
        return span


def _build_posted_gold(
    rendered: RenderedAlert,
    *,
    amount_value: str,
    currency: str,
    direction: str,
    account_reference: str | None = None,
    counterparty_value: str | None = None,
) -> dict[str, Any]:
    amount_span = rendered.require_span("amount")
    direction_span = rendered.require_span("direction")
    account_span = rendered.span("account")
    counterparty_span = rendered.span("counterparty")
    return {
        "decision": "posted",
        "amount": {
            "value": amount_value,
            "currency": currency,
            "evidence": amount_span.to_dict(),
        },
        "direction": {
            "value": direction,
            "evidence": direction_span.to_dict(),
        },
        "account": (
            None
            if account_span is None
            else {
                "reference": (
                    account_reference if account_reference is not None else account_span.text
                ),
                "evidence": account_span.to_dict(),
            }
        ),
        "counterparty": (
            None
            if counterparty_span is None
            else {
                "value": (
                    counterparty_value if counterparty_value is not None else counterparty_span.text
                ),
                "evidence": counterparty_span.to_dict(),
            }
        ),
    }


# ---------------------------------------------------------------------------
# Deterministic Money & Placeholder Generators
# ---------------------------------------------------------------------------


def _format_lakh(major: int, cents: int) -> str:
    digits = str(major)
    if len(digits) <= 3:
        grouped = digits
    else:
        tail = digits[-3:]
        head = digits[:-3]
        chunks: list[str] = []
        while len(head) > 2:
            chunks.append(head[-2:])
            head = head[:-2]
        if head:
            chunks.append(head)
        grouped = ",".join(reversed(chunks)) + "," + tail
    return f"{grouped}.{cents:02d}"


def _pick_money(
    rng: random.Random,
    currency: str,
    *,
    style: str = "western",
    min_major: int = 8,
    max_major: int = 650,
) -> tuple[str, str]:
    """Return ``(display_number, canonical_decimal_value)`` for a currency."""
    scale = ISO_MINOR_UNITS[currency]
    if scale == 0:
        if currency == "VND":
            major = rng.randint(45, 2400) * 1000
        elif currency == "KRW":
            major = rng.randint(5, 280) * 1000
        else:
            major = rng.randint(350, 48000)
        display = f"{major:,}" if style != "plain" else str(major)
        return display, str(major)

    cents_pool = (0, 0, 25, 40, 50, 75, 80, 90, 95, 99)
    if style == "lakh":
        major = rng.randint(max(105_000, min_major), max(485_000, max_major))
        cents = rng.choice(cents_pool)
        return _format_lakh(major, cents), f"{major}.{cents:02d}"
    if style == "eu_comma":
        major = rng.randint(max(4, min_major), min(980, max_major))
        cents = rng.choice(cents_pool)
        return f"{major},{cents:02d}", f"{major}.{cents:02d}"
    if style == "eu_dot_comma":
        major = rng.randint(max(1050, min_major), max(8950, max_major))
        cents = rng.choice(cents_pool)
        grouped = f"{major:,}".replace(",", ".")
        return f"{grouped},{cents:02d}", f"{major}.{cents:02d}"
    if style == "eu_space_comma":
        major = rng.randint(max(1050, min_major), max(8950, max_major))
        cents = rng.choice(cents_pool)
        sep = rng.choice((" ", "\u00a0"))
        grouped = f"{major:,}".replace(",", sep)
        return f"{grouped},{cents:02d}", f"{major}.{cents:02d}"
    major = rng.randint(min_major, max_major)
    cents = rng.choice(cents_pool)
    if style == "compact_int" and cents == 0:
        return f"{major:,}", f"{major}.00"
    return f"{major:,}.{cents:02d}", f"{major}.{cents:02d}"


def _pick_last4(rng: random.Random) -> str:
    return f"{rng.randint(1000, 9999)}"


def _pick_utr(rng: random.Random) -> str:
    return f"{rng.randint(400000000000, 499999999999)}"


def _pick_otp(rng: random.Random) -> str:
    return f"{rng.randint(100000, 999999)}"


def _pick_date_str(rng: random.Random, *, style: str = "dmy") -> str:
    day = rng.randint(1, 28)
    month_idx = rng.randint(0, 11)
    month_name = _SHORT_MONTHS[month_idx]
    year = 2026
    if style == "dd_mon":
        return f"{day:02d}-{month_name}-{year % 100:02d}"
    if style == "mon_dd":
        return f"{month_name} {day:02d}, {year}"
    return f"{day:02d}/{month_idx + 1:02d}/{year}"


# ---------------------------------------------------------------------------
# Template Specification & Registry (138 diverse templates across 6 families)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RenderedTemplateResult:
    text: str
    gold: dict[str, Any]
    source_channel: str
    source_app_id: str | None
    source_app_display_name: str | None
    sender: str
    primary_currency: str


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    name: str
    archetype: str
    source_channel: str
    app_id: str | None
    primary_currency: str
    render: Callable[[random.Random, dict[str, dict[str, Any]]], RenderedTemplateResult]


def _app_meta(
    catalog: dict[str, dict[str, Any]], app_id: str
) -> tuple[str, str]:
    entry = catalog[app_id]
    packages = entry.get("android_packages") or []
    if not packages:
        raise ValueError(f"app {app_id!r} has no android_packages in app-catalog.json")
    return str(packages[0]), str(entry["display_name"])


def _push_result(
    rendered: RenderedAlert,
    gold: dict[str, Any],
    *,
    catalog: dict[str, dict[str, Any]],
    app_id: str,
    primary_currency: str,
    source_channel: str = "app_notification",
    sender: str | None = None,
) -> RenderedTemplateResult:
    pkg, display_name = _app_meta(catalog, app_id)
    return RenderedTemplateResult(
        text=rendered.text,
        gold=gold,
        source_channel=source_channel,
        source_app_id=pkg,
        source_app_display_name=display_name,
        sender=sender if sender is not None else display_name,
        primary_currency=primary_currency,
    )


def _sms_result(
    rendered: RenderedAlert,
    gold: dict[str, Any],
    *,
    sender: str,
    primary_currency: str,
) -> RenderedTemplateResult:
    return RenderedTemplateResult(
        text=rendered.text,
        gold=gold,
        source_channel="sms",
        source_app_id=None,
        source_app_display_name=None,
        sender=sender,
        primary_currency=primary_currency,
    )


def _build_in_upi_push_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        app_id: str,
        fn: Callable[[random.Random, str], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered, gold = fn(rng, display)
            return _push_result(
                rendered,
                gold,
                catalog=catalog,
                app_id=app_id,
                primary_currency="INR",
            )

        specs.append(TemplateSpec(name, "in_upi_push", "app_notification", app_id, "INR", _render))

    # 1. Google Pay digit-less debit
    def _gpay_paid_digitless(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=45, max_major=4500)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(f"Paid {merch}")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_gpay_paid_digitless", "google_pay", _gpay_paid_digitless)

    # 2. Google Pay masked account debit
    def _gpay_paid_masked(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=120, max_major=9500)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment successful")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" from Bank A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_gpay_paid_masked", "google_pay", _gpay_paid_masked)

    # 3. Google Pay digit-less credit
    def _gpay_recv_digitless(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=150, max_major=15000)
        person = rng.choice(_IN_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(f"{person} paid you")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_gpay_received_digitless", "google_pay", _gpay_recv_digitless)

    # 4. Google Pay VPA credit
    def _gpay_recv_vpa(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=200, max_major=12000)
        person = rng.choice(_IN_PEOPLE)
        vpa = rng.choice(_IN_VPAS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money received")
            .nl()
            .tag("amount", f"₹{amt_s}")
            .literal(" ")
            .tag("direction", "received")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(" via ")
            .tag("account", vpa)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_gpay_received_vpa", "google_pay", _gpay_recv_vpa)

    # 5. Google Pay digit-less refund
    def _gpay_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=99, max_major=3999)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Refund processed")
            .nl()
            .literal("Refund of ")
            .tag("amount", f"₹{amt_s}")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" has been ")
            .tag("direction", "credited")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_gpay_refund_digitless", "google_pay", _gpay_refund)

    # 6. PhonePe digit-less single body debit
    def _phonepe_paid_digitless(
        rng: random.Random, app: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=30, max_major=3200)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .tag("direction", "Payment")
            .literal(" of ")
            .tag("amount", f"₹{amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" successful")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_phonepe_paid_digitless", "phonepe", _phonepe_paid_digitless)

    # 7. PhonePe masked account debit with UTR
    def _phonepe_paid_bank(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=250, max_major=25000)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XXXX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money sent")
            .nl()
            .tag("direction", "Debited")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(" for ")
            .tag("counterparty", merch)
            .literal(f". UTR {_pick_utr(rng)}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_phonepe_paid_bank", "phonepe", _phonepe_paid_bank)

    # 8. PhonePe digit-less credit
    def _phonepe_recv(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=100, max_major=18000)
        person = rng.choice(_IN_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money Received!")
            .nl()
            .literal("You have ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_phonepe_received_digitless", "phonepe", _phonepe_recv)

    # 9. PhonePe refund to masked account
    def _phonepe_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=150, max_major=6500)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Refund Received")
            .nl()
            .tag("amount", f"₹{amt_s}")
            .literal(" ")
            .tag("direction", "refunded")
            .literal(" by ")
            .tag("counterparty", merch)
            .literal(" to A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_phonepe_refund_masked", "phonepe", _phonepe_refund)

    # 10. Paytm digit-less debit with Rs.
    def _paytm_paid_digitless(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=25, max_major=2800)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"Rs. {amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" via UPI")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_paytm_paid_digitless", "paytm", _paytm_paid_digitless)

    # 11. Paytm VPA debit
    def _paytm_paid_vpa(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=90, max_major=7500)
        merch = rng.choice(_IN_MERCHANTS)
        vpa = rng.choice(_IN_VPAS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment Successful")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" using ")
            .tag("account", vpa)
            .literal(f". Ref {_pick_utr(rng)}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_paytm_paid_vpa", "paytm", _paytm_paid_vpa)

    # 12. Paytm digit-less credit
    def _paytm_recv(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=75, max_major=9000)
        person = rng.choice(_IN_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .tag("direction", "Received")
            .literal(" ")
            .tag("amount", f"Rs.{amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(" in your Paytm UPI")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_paytm_received_digitless", "paytm", _paytm_recv)

    # 13. Paytm cashback credit
    def _paytm_cashback(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=10, max_major=250)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Cashback Credited")
            .nl()
            .tag("amount", f"₹{amt_s}")
            .literal(" cashback ")
            .tag("direction", "credited")
            .literal(" from ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_paytm_cashback_credit", "paytm", _paytm_cashback)

    # 14. BHIM VPA debit with INR
    def _bhim_debit_vpa(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=200, max_major=14000)
        merch = rng.choice(_IN_MERCHANTS)
        vpa = rng.choice(_IN_VPAS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("UPI Transaction")
            .nl()
            .tag("direction", "Debited")
            .literal(" ")
            .tag("amount", f"INR {amt_s}")
            .literal(" from ")
            .tag("account", vpa)
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(f". Ref No {_pick_utr(rng)}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_bhim_debit_vpa", "bhim", _bhim_debit_vpa)

    # 15. BHIM masked account credit
    def _bhim_credit_acct(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=500, max_major=30000)
        person = rng.choice(_IN_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("UPI Credit Alert")
            .nl()
            .tag("direction", "Credited")
            .literal(" ")
            .tag("amount", f"INR {amt_s}")
            .literal(" to A/c ")
            .tag("account", acct)
            .literal(" from ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_bhim_credit_masked", "bhim", _bhim_credit_acct)

    # 16. Amazon Pay digit-less debit
    def _apay_paid(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=65, max_major=5500)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Amazon Pay UPI")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" successfully")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_amazonpay_paid_digitless", "amazon_pay", _apay_paid)

    # 17. Amazon Pay refund
    def _apay_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=149, max_major=4999)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Refund Issued")
            .nl()
            .literal("Your refund of ")
            .tag("amount", f"Rs. {amt_s}")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" has been ")
            .tag("direction", "credited")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_amazonpay_refund_digitless", "amazon_pay", _apay_refund)

    # 18. CRED credit card bill payment
    def _cred_cc_bill(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=2500, max_major=65000)
        card_name = rng.choice(_IN_BANK_CARDS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card bill settled")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" towards ")
            .tag("counterparty", card_name)
            .literal(" card ending ")
            .tag("account", last4)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_cred_cc_bill_payment", "cred", _cred_cc_bill)

    # 19. CRED UPI scan digit-less
    def _cred_upi(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=80, max_major=4200)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("CRED Pay")
            .nl()
            .tag("direction", "Spent")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" via UPI")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_cred_upi_digitless", "cred", _cred_upi)

    # 20. Jupiter card spend masked
    def _jupiter_card(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=110, max_major=8400)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend alert")
            .nl()
            .tag("direction", "Spent")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on Jupiter card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_jupiter_card_debit", "jupiter", _jupiter_card)

    # 21. Jupiter UPI credit masked
    def _jupiter_credit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=300, max_major=22000)
        person = rng.choice(_IN_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money in!")
            .nl()
            .tag("direction", "Received")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(" into A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_jupiter_credit_masked", "jupiter", _jupiter_credit)

    # 22. Fi Money digit-less debit
    def _fimoney_debit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=95, max_major=6200)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Expense tracked")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_fimoney_debit_digitless", "fi_money", _fimoney_debit)

    # 23. Fi Money refund masked
    def _fimoney_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=180, max_major=5200)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Refund credited")
            .nl()
            .tag("amount", f"₹{amt_s}")
            .literal(" ")
            .tag("direction", "reversed")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" to A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("in_fimoney_refund_masked", "fi_money", _fimoney_refund)

    # 24. slice digit-less UPI debit
    def _slice_debit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=60, max_major=4800)
        merch = rng.choice(_IN_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment completed")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₹{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" via slice UPI")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("in_slice_debit_digitless", "slice", _slice_debit)

    return specs


def _build_global_bank_push_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        app_id: str,
        primary_currency: str,
        fn: Callable[[random.Random, str], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered, gold = fn(rng, display)
            return _push_result(
                rendered,
                gold,
                catalog=catalog,
                app_id=app_id,
                primary_currency=primary_currency,
            )

        specs.append(
            TemplateSpec(
                name, "global_bank_push", "app_notification", app_id, primary_currency, _render
            )
        )

    # 1. Chase card debit (USD)
    def _chase_card(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=6, max_major=480)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Transaction alert")
            .nl()
            .literal("You made a ")
            .tag("amount", f"${amt_s}")
            .literal(" ")
            .tag("direction", "transaction")
            .literal(" with ")
            .tag("counterparty", merch)
            .literal(" on card ending in ")
            .tag("account", last4)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("gb_chase_card_debit", "chase", "USD", _chase_card)

    # 2. Chase direct deposit (USD credit)
    def _chase_deposit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=1200, max_major=4800)
        emp = rng.choice(_GLOBAL_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Direct deposit")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" a direct deposit of ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", emp)
            .literal(" in account ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("gb_chase_direct_deposit", "chase", "USD", _chase_deposit)

    # 3. Capital One purchase (USD)
    def _capone_purchase(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=9, max_major=620)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Purchase alert")
            .nl()
            .literal("A purchase of ")
            .tag("amount", f"${amt_s}")
            .literal(" was ")
            .tag("direction", "charged")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("gb_capone_purchase", "capital_one", "USD", _capone_purchase)

    # 4. Bank of America debit card (USD)
    def _bofa_debit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=11, max_major=390)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Debit Card Alert")
            .nl()
            .tag("amount", f"${amt_s}")
            .literal(" was ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using debit card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("gb_bofa_debit", "bank_of_america", "USD", _bofa_debit)

    # 5. Amex card charge (USD)
    def _amex_charge(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=15, max_major=950)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card Activity")
            .nl()
            .literal("A ")
            .tag("direction", "charge")
            .literal(" of ")
            .tag("amount", f"${amt_s}")
            .literal(" was made at ")
            .tag("counterparty", merch)
            .literal(" on Amex ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("gb_amex_charge", "american_express", "USD", _amex_charge)

    # 6. Citi refund (USD credit)
    def _citi_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=12, max_major=320)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Credit Posted")
            .nl()
            .literal("A refund of ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" was ")
            .tag("direction", "credited")
            .literal(" to card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("gb_citi_refund", "citi", "USD", _citi_refund)

    # 7. Monzo UK spend digit-less with emoji (tests non-BMP Unicode scalar indexing!)
    def _monzo_spend(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=3, max_major=185)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(f"💳 {merch}")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"£{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("gb_monzo_spend_digitless", "monzo", "GBP", _monzo_spend)

    # 8. Monzo dual-currency FX spend £14.90 (€17.45)
    def _monzo_fx(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=10, max_major=220)
        eur_major = max(12, int(float(amt_v) * 1.17))
        eur_s = f"{eur_major}.{rng.choice((15, 45, 70, 90)):02d}"
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(merch)
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"£{amt_s}")
            .literal(f" (€{eur_s}) at ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("gb_monzo_fx_gbp_eur", "monzo", "GBP", _monzo_fx)

    # 9. Starling Bank card spend (GBP)
    def _starling_spend(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=5, max_major=260)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card payment")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"£{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("gb_starling_spend", "starling", "GBP", _starling_spend)

    # 10. Starling Bank credit digit-less (GBP)
    def _starling_credit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=20, max_major=950)
        person = rng.choice(_GLOBAL_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money received")
            .nl()
            .tag("counterparty", person)
            .literal(" sent you ")
            .tag("amount", f"£{amt_s}")
            .literal(". ")
            .tag("direction", "Credited")
            .literal(" to your Starling account")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="credit")

    add("gb_starling_credit_digitless", "starling", "GBP", _starling_credit)

    # 11. Revolut European comma-decimal 12,50 € (EUR)
    def _revolut_eu_comma(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_comma", min_major=6, max_major=380)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card payment")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"{amt_s} €")
            .literal(" at ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("gb_revolut_eu_comma", "revolut", "EUR", _revolut_eu_comma)

    # 12. Revolut European dot-thousands + comma-decimal 1.250,50 € (EUR)
    def _revolut_eu_dot_comma(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_dot_comma", min_major=1050, max_major=5800)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Transfer sent")
            .nl()
            .literal("You ")
            .tag("direction", "transferred")
            .literal(" ")
            .tag("amount", f"{amt_s} €")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" from card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("gb_revolut_eu_dot_comma", "revolut", "EUR", _revolut_eu_dot_comma)

    # 13. Revolut dual-currency FX: $20.00 (approx ₹1,710.40) with INR primary
    def _revolut_fx_usd_inr(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        usd_s, usd_v = _pick_money(rng, "USD", min_major=12, max_major=180)
        inr_major = int(float(usd_v) * 85.5)
        inr_s = f"{inr_major:,}.{rng.choice((20, 40, 60, 80)):02d}"
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Foreign spend")
            .nl()
            .tag("direction", "Charged")
            .literal(" ")
            .tag("amount", f"${usd_s}")
            .literal(f" (approx ₹{inr_s}) at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=usd_v, currency="USD", direction="debit")

    add("gb_revolut_fx_usd_inr", "revolut", "INR", _revolut_fx_usd_inr)

    # 14. Wise dual-currency FX £14.90 (€17.45) with card account
    def _wise_fx_gbp_eur(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        gbp_s, gbp_v = _pick_money(rng, "GBP", min_major=9, max_major=310)
        eur_major = max(10, int(float(gbp_v) * 1.17))
        eur_s = f"{eur_major}.{rng.choice((10, 35, 65, 85)):02d}"
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"£{gbp_s}")
            .literal(f" (€{eur_s}) at ")
            .tag("counterparty", merch)
            .literal(" using Wise card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=gbp_v, currency="GBP", direction="debit")

    add("gb_wise_fx_gbp_eur", "wise", "GBP", _wise_fx_gbp_eur)

    # 15. Wise CHF Fr. prefix
    def _wise_chf(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "CHF", min_major=10, max_major=420)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card transaction")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"Fr. {amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" with card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="CHF", direction="debit")

    add("gb_wise_chf_prefix", "wise", "CHF", _wise_chf)

    # 16. N26 space-grouped European number 1 250,50 € (EUR)
    def _n26_space_grouped(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(
            rng, "EUR", style="eu_space_comma", min_major=1100, max_major=6400
        )
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment sent")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"{amt_s} €")
            .literal(" to ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("gb_n26_eu_space_grouped", "n26", "EUR", _n26_space_grouped)

    # 17. N26 incoming EUR credit (comma decimal)
    def _n26_credit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_comma", min_major=80, max_major=950)
        emp = rng.choice(_GLOBAL_EMPLOYERS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Incoming transfer")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"{amt_s} €")
            .literal(" from ")
            .tag("counterparty", emp)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="credit")

    add("gb_n26_eu_credit", "n26", "EUR", _n26_credit)

    # 18. ING European dot+comma account debit (EUR)
    def _ing_debit(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(
            rng, "EUR", style="eu_dot_comma", min_major=1200, max_major=4900
        )
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Account alert")
            .nl()
            .tag("amount", f"{amt_s} €")
            .literal(" ")
            .tag("direction", "debited")
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(" for ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("gb_ing_eu_debit", "ing", "EUR", _ing_debit)

    # 19. CommBank AUD A$ prefix
    def _commbank_aud(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AUD", min_major=8, max_major=410)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card purchase")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"A${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AUD", direction="debit")

    add("gb_commbank_aud", "commbank", "AUD", _commbank_aud)

    # 20. DBS SGD S$ prefix
    def _dbs_sgd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "SGD", min_major=7, max_major=380)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card Transaction Alert")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"S${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using DBS Card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SGD", direction="debit")

    add("gb_dbs_sgd", "dbs", "SGD", _dbs_sgd)

    # 21. TD CAD C$ prefix
    def _td_cad(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "CAD", min_major=9, max_major=360)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("TD MySpend")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"C${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on Visa ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="CAD", direction="debit")

    add("gb_td_cad", "td_bank", "CAD", _td_cad)

    # 22. RBC Mobile CAD deposit credit
    def _rbc_cad(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "CAD", min_major=350, max_major=3200)
        emp = rng.choice(_GLOBAL_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Deposit Received")
            .nl()
            .tag("amount", f"C${amt_s}")
            .literal(" ")
            .tag("direction", "deposited")
            .literal(" from ")
            .tag("counterparty", emp)
            .literal(" into account ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="CAD", direction="credit")

    add("gb_rbc_cad_credit", "rbc", "CAD", _rbc_cad)

    # 23. HSBC HKD HK$ prefix
    def _hsbc_hkd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "HKD", min_major=45, max_major=1850)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Spending Alert")
            .nl()
            .tag("amount", f"HK${amt_s}")
            .literal(" ")
            .tag("direction", "charged")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ending ")
            .tag("account", last4)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="HKD", direction="debit")

    add("gb_hsbc_hkd", "hsbc", "HKD", _hsbc_hkd)

    # 24. ANZ NZD NZ$ prefix
    def _anz_nzd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "NZD", min_major=12, max_major=410)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Purchase Alert")
            .nl()
            .tag("amount", f"NZ${amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" from account ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="NZD", direction="debit")

    add("gb_anz_nzd", "anz", "NZD", _anz_nzd)

    # 25. Nubank BRL R$ prefix with comma decimal
    def _nubank_brl(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "BRL", style="eu_comma", min_major=15, max_major=650)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card Activity")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"R${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on Nubank card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="BRL", direction="debit")

    add("gb_nubank_brl", "nubank", "BRL", _nubank_brl)

    # 26. Emirates NBD AED
    def _enbd_aed(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AED", min_major=25, max_major=1200)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Transaction Alert")
            .nl()
            .tag("amount", f"AED {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" on Card ")
            .tag("account", acct)
            .literal(" at ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AED", direction="debit")

    add("gb_enbd_aed", "emirates_nbd", "AED", _enbd_aed)

    # 27. Revolut JPY 0-decimal currency
    def _revolut_jpy(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "JPY")
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"¥{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="JPY", direction="debit")

    add("gb_revolut_jpy_zero_dec", "revolut", "JPY", _revolut_jpy)

    # 28. Wise KRW 0-decimal currency
    def _wise_krw(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "KRW")
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"₩{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" with card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="KRW", direction="debit")

    add("gb_wise_krw_zero_dec", "wise", "KRW", _wise_krw)

    # 29. Wise VND 0-decimal currency
    def _wise_vnd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "VND")
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment completed")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"{amt_s} ₫")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="VND", direction="debit")

    add("gb_wise_vnd_zero_dec", "wise", "VND", _wise_vnd)

    # 30. Revolut PLN zł postfix
    def _revolut_pln(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "PLN", style="eu_comma", min_major=15, max_major=520)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"{amt_s} zł")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="PLN", direction="debit")

    add("gb_revolut_pln", "revolut", "PLN", _revolut_pln)

    # 31. Wise SEK kr postfix + space grouping
    def _wise_sek(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(
            rng, "SEK", style="eu_space_comma", min_major=1100, max_major=6200
        )
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Card spend")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"{amt_s} kr")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" with card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SEK", direction="debit")

    add("gb_wise_sek_kr", "wise", "SEK", _wise_sek)

    # 32. Grab MYR RM prefix digit-less
    def _grab_myr(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "MYR", min_major=10, max_major=290)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("GrabPay")
            .nl()
            .tag("direction", "Paid")
            .literal(" ")
            .tag("amount", f"RM {amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="MYR", direction="debit")

    add("gb_grab_myr_digitless", "grab", "MYR", _grab_myr)

    return specs


def _build_wallet_tap_templates() -> list[TemplateSpec]:
    """Verb-free tap-to-pay wallet banners with direction.evidence on [App Name]."""
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        app_id: str,
        currency: str,
        fn: Callable[[random.Random, str], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered, gold = fn(rng, display)
            return _push_result(
                rendered,
                gold,
                catalog=catalog,
                app_id=app_id,
                primary_currency=currency,
            )

        specs.append(
            TemplateSpec(name, "wallet_tap", "app_notification", app_id, currency, _render)
        )

    # 1. Google Wallet USD Visa
    def _gw_usd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=3, max_major=195)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"${amt_s}")
            .literal(" · Visa ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("wt_gwallet_usd_visa", "google_wallet", "USD", _gw_usd)

    # 2. Google Wallet GBP Mastercard
    def _gw_gbp(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=2, max_major=145)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"£{amt_s}")
            .literal(" · Mastercard ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("wt_gwallet_gbp_mc", "google_wallet", "GBP", _gw_gbp)

    # 3. Google Wallet EUR comma-decimal
    def _gw_eur(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_comma", min_major=4, max_major=165)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"{amt_s} €")
            .literal(" · Visa ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("wt_gwallet_eur_comma", "google_wallet", "EUR", _gw_eur)

    # 4. Google Wallet AUD digit-less (account: null)
    def _gw_aud(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AUD", min_major=5, max_major=140)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"A${amt_s}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AUD", direction="debit")

    add("wt_gwallet_aud_digitless", "google_wallet", "AUD", _gw_aud)

    # 5. Google Wallet INR RuPay
    def _gw_inr(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=80, max_major=4500)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"₹{amt_s}")
            .literal(" · RuPay ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("wt_gwallet_inr_rupay", "google_wallet", "INR", _gw_inr)

    # 6. Google Wallet CAD Amex
    def _gw_cad(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "CAD", min_major=6, max_major=210)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"C${amt_s}")
            .literal(" · Amex ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="CAD", direction="debit")

    add("wt_gwallet_cad_amex", "google_wallet", "CAD", _gw_cad)

    # 7. Samsung Wallet USD Visa
    def _sw_usd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=4, max_major=240)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"${amt_s}")
            .literal(" • Visa ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("wt_swallet_usd_visa", "samsung_wallet", "USD", _sw_usd)

    # 8. Samsung Wallet KRW 0-decimal
    def _sw_krw(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "KRW")
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"₩{amt_s}")
            .literal(" · Card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="KRW", direction="debit")

    add("wt_swallet_krw_zero_dec", "samsung_wallet", "KRW", _sw_krw)

    # 9. Samsung Wallet GBP digit-less contactless
    def _sw_gbp(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=3, max_major=120)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"£{amt_s}")
            .literal(" · Contactless")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("wt_swallet_gbp_digitless", "samsung_wallet", "GBP", _sw_gbp)

    # 10. Samsung Wallet SGD Mastercard
    def _sw_sgd(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "SGD", min_major=5, max_major=190)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app, tag_as="direction")
            .nl()
            .tag("counterparty", merch)
            .nl()
            .tag("amount", f"S${amt_s}")
            .literal(" • Mastercard ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SGD", direction="debit")

    add("wt_swallet_sgd_mc", "samsung_wallet", "SGD", _sw_sgd)

    return specs


def _build_p2p_push_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        app_id: str,
        currency: str,
        fn: Callable[[random.Random, str], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered, gold = fn(rng, display)
            return _push_result(
                rendered,
                gold,
                catalog=catalog,
                app_id=app_id,
                primary_currency=currency,
            )

        specs.append(TemplateSpec(name, "p2p_push", "app_notification", app_id, currency, _render))

    # 1. Venmo paid digit-less
    def _venmo_paid(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=10, max_major=280)
        person = rng.choice(_GLOBAL_PEOPLE)
        memo = rng.choice(_P2P_MEMOS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(f"You paid {person}")
            .nl()
            .literal("You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("counterparty", person)
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(f" for {memo}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("p2p_venmo_paid_digitless", "venmo", "USD", _venmo_paid)

    # 2. Venmo received digit-less
    def _venmo_recv(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=12, max_major=320)
        person = rng.choice(_GLOBAL_PEOPLE)
        memo = rng.choice(_P2P_MEMOS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal(f"{person} paid you")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(f" for {memo}")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("p2p_venmo_received_digitless", "venmo", "USD", _venmo_recv)

    # 3. Cash App sent digit-less
    def _cashapp_sent(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=15, max_major=350)
        person = rng.choice(_GLOBAL_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Payment Sent")
            .nl()
            .literal("You ")
            .tag("direction", "sent")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" to ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("p2p_cashapp_sent_digitless", "cash_app", "USD", _cashapp_sent)

    # 4. Cash App received digit-less
    def _cashapp_recv(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=15, max_major=420)
        person = rng.choice(_GLOBAL_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Cash Received")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("p2p_cashapp_received_digitless", "cash_app", "USD", _cashapp_recv)

    # 5. Cash App Cash Card spend
    def _cashapp_card(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=6, max_major=190)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Cash Card")
            .nl()
            .literal("You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using Cash Card ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("p2p_cashapp_card_spend", "cash_app", "USD", _cashapp_card)

    # 6. Zelle sent via Chase push
    def _zelle_chase(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=25, max_major=750)
        person = rng.choice(_GLOBAL_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Zelle® payment sent")
            .nl()
            .literal("You ")
            .tag("direction", "sent")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" to ")
            .tag("counterparty", person)
            .literal(" via Zelle from A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("p2p_zelle_chase_sent", "chase", "USD", _zelle_chase)

    # 7. Zelle received via Bank of America push
    def _zelle_bofa(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=30, max_major=850)
        person = rng.choice(_GLOBAL_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Zelle® Transfer")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(" via Zelle in A/c ")
            .tag("account", acct)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("p2p_zelle_bofa_received", "bank_of_america", "USD", _zelle_bofa)

    # 8. PayPal sent USD digit-less
    def _paypal_sent(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=10, max_major=420)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("You sent a payment")
            .nl()
            .literal("You ")
            .tag("direction", "sent")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("p2p_paypal_sent_usd", "paypal", "USD", _paypal_sent)

    # 9. PayPal received GBP digit-less
    def _paypal_recv(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=15, max_major=390)
        person = rng.choice(_GLOBAL_PEOPLE)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Money received")
            .nl()
            .literal("You ")
            .tag("direction", "received")
            .literal(" ")
            .tag("amount", f"£{amt_s}")
            .literal(" from ")
            .tag("counterparty", person)
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="credit")

    add("p2p_paypal_received_gbp", "paypal", "GBP", _paypal_recv)

    # 10. PayPal refund EUR comma-decimal
    def _paypal_refund(rng: random.Random, app: str) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_comma", min_major=12, max_major=290)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(app)
            .nl()
            .literal("Refund received")
            .nl()
            .tag("counterparty", merch)
            .literal(" ")
            .tag("direction", "refunded")
            .literal(" ")
            .tag("amount", f"{amt_s} €")
            .literal(" to your PayPal account")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="credit")

    add("p2p_paypal_refund_eur", "paypal", "EUR", _paypal_refund)

    return specs


def _build_email_alert_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        mail_app_id: str,
        bank_sender: str,
        currency: str,
        fn: Callable[[random.Random, str, str], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, mail_app_id)
            rendered, gold = fn(rng, display, bank_sender)
            return _push_result(
                rendered,
                gold,
                catalog=catalog,
                app_id=mail_app_id,
                primary_currency=currency,
                source_channel="email_notification",
                sender=bank_sender,
            )

        specs.append(
            TemplateSpec(name, "email_alert", "email_notification", mail_app_id, currency, _render)
        )

    # 1. Gmail - Chase card purchase
    def _gm_chase_card(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=12, max_major=750)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Card Transaction Alert: You made a ")
            .tag("amount", f"${amt_s}")
            .literal(" ")
            .tag("direction", "purchase")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ending in ")
            .tag("account", last4)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("em_gmail_chase_card", "gmail", "Chase", "USD", _gm_chase_card)

    # 2. Gmail - Amex card charge
    def _gm_amex_charge(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=45, max_major=1450)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Purchase Alert — A ")
            .tag("direction", "charge")
            .literal(" of ")
            .tag("amount", f"${amt_s}")
            .literal(" was posted at ")
            .tag("counterparty", merch)
            .literal(" on Card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("em_gmail_amex_charge", "gmail", "American Express", "USD", _gm_amex_charge)

    # 3. Gmail - HDFC Bank card spend (INR)
    def _gm_hdfc_card(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=250, max_major=24000)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Transaction Alert - ")
            .tag("amount", f"Rs. {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" on HDFC Bank Card ")
            .tag("account", acct)
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(f" on {_pick_date_str(rng, style='dd_mon')}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("em_gmail_hdfc_card", "gmail", "HDFC Bank Alerts", "INR", _gm_hdfc_card)

    # 4. Gmail - ICICI NEFT credit (INR)
    def _gm_icici_neft(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", style="lakh")
        emp = rng.choice(_IN_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Credit Alert: ")
            .tag("amount", f"INR {amt_s}")
            .literal(" ")
            .tag("direction", "credited")
            .literal(" to A/c ")
            .tag("account", acct)
            .literal(" via NEFT from ")
            .tag("counterparty", emp)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("em_gmail_icici_neft_credit", "gmail", "ICICI Bank", "INR", _gm_icici_neft)

    # 5. Gmail - Barclays bank transfer (GBP)
    def _gm_barclays_transfer(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=40, max_major=1200)
        person = rng.choice(_GLOBAL_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Transfer Confirmation: ")
            .tag("amount", f"£{amt_s}")
            .literal(" ")
            .tag("direction", "transferred")
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(" to ")
            .tag("counterparty", person)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("em_gmail_barclays_transfer", "gmail", "Barclays", "GBP", _gm_barclays_transfer)

    # 6. Gmail - Citi merchant refund (USD credit)
    def _gm_citi_refund(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=18, max_major=450)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Merchant Refund Posted: A refund of ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" has been ")
            .tag("direction", "credited")
            .literal(" to card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("em_gmail_citi_refund", "gmail", "Citi Alerts", "USD", _gm_citi_refund)

    # 7. Gmail - Capital One credit card bill payment received (USD credit, counterparty=null)
    def _gm_capone_bill(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=120, max_major=2800)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Payment Received: Thank you! Your payment of ")
            .tag("amount", f"${amt_s}")
            .literal(" was ")
            .tag("direction", "received")
            .literal(" on card ending ")
            .tag("account", last4)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("em_gmail_capone_cc_bill_recv", "gmail", "Capital One", "USD", _gm_capone_bill)

    # 8. Gmail - HDFC credit card bill payment received (INR credit, counterparty=null)
    def _gm_hdfc_bill(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=3500, max_major=58000)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Credit Card Payment Received: Payment of ")
            .tag("amount", f"INR {amt_s}")
            .literal(" has been ")
            .tag("direction", "credited")
            .literal(" to your Card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("em_gmail_hdfc_cc_bill_recv", "gmail", "HDFC Bank Cards", "INR", _gm_hdfc_bill)

    # 9. Outlook - Bank of America wire transfer (USD debit)
    def _ol_bofa_wire(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=450, max_major=4500)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Wire Transfer Sent: ")
            .tag("amount", f"${amt_s}")
            .literal(" was ")
            .tag("direction", "transferred")
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("em_outlook_bofa_wire", "outlook", "Bank of America", "USD", _ol_bofa_wire)

    # 10. Outlook - ING SEPA debit (EUR dot+comma)
    def _ol_ing_sepa(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(
            rng, "EUR", style="eu_dot_comma", min_major=1050, max_major=3900
        )
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("SEPA Debit Notice: ")
            .tag("amount", f"{amt_s} €")
            .literal(" was ")
            .tag("direction", "debited")
            .literal(" from account ")
            .tag("account", acct)
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("em_outlook_ing_sepa_debit", "outlook", "ING Bank", "EUR", _ol_ing_sepa)

    # 11. Outlook - HSBC UK refund (GBP credit)
    def _ol_hsbc_refund(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=15, max_major=360)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Refund Notification: ")
            .tag("amount", f"£{amt_s}")
            .literal(" ")
            .tag("direction", "refunded")
            .literal(" by ")
            .tag("counterparty", merch)
            .literal(" to card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="credit")

    add("em_outlook_hsbc_refund", "outlook", "HSBC UK", "GBP", _ol_hsbc_refund)

    # 12. Outlook - DBS PayNow (SGD debit)
    def _ol_dbs_paynow(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "SGD", min_major=12, max_major=640)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("PayNow Transfer: ")
            .tag("amount", f"S${amt_s}")
            .literal(" ")
            .tag("direction", "paid")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SGD", direction="debit")

    add("em_outlook_dbs_paynow", "outlook", "DBS digibank", "SGD", _ol_dbs_paynow)

    # 13. Outlook - CommBank incoming deposit (AUD credit)
    def _ol_commbank_dep(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AUD", min_major=850, max_major=4200)
        emp = rng.choice(_GLOBAL_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Incoming Deposit: ")
            .tag("amount", f"A${amt_s}")
            .literal(" ")
            .tag("direction", "deposited")
            .literal(" into A/c ")
            .tag("account", acct)
            .literal(" from ")
            .tag("counterparty", emp)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AUD", direction="credit")

    add("em_outlook_commbank_deposit", "outlook", "CommBank", "AUD", _ol_commbank_dep)

    # 14. Outlook - Amex bill payment received (USD credit, counterparty=null)
    def _ol_amex_bill(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=220, max_major=3600)
        acct = f"••{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Payment Credited: We ")
            .tag("direction", "received")
            .literal(" your card bill payment of ")
            .tag("amount", f"${amt_s}")
            .literal(" on Amex ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("em_outlook_amex_cc_bill_recv", "outlook", "Amex Alerts", "USD", _ol_amex_bill)

    # 15. Gmail - PayPal receipt digit-less (USD debit)
    def _gm_paypal_receipt(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=14, max_major=380)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal(f"Receipt for your payment to {merch}: You ")
            .tag("direction", "paid")
            .literal(" ")
            .tag("amount", f"${amt_s}")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("em_gmail_paypal_receipt", "gmail", "PayPal", "USD", _gm_paypal_receipt)

    # 16. Outlook - Emirates NBD card purchase (AED debit)
    def _ol_enbd_purchase(
        rng: random.Random, mail: str, sender: str
    ) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AED", min_major=40, max_major=1400)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .header(mail)
            .nl()
            .literal(sender)
            .nl()
            .literal("Card Purchase Alert: ")
            .tag("amount", f"AED {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using Card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AED", direction="debit")

    add("em_outlook_enbd_purchase", "outlook", "Emirates NBD", "AED", _ol_enbd_purchase)

    return specs


def _build_global_sms_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []

    def add(
        name: str,
        sender: str,
        currency: str,
        fn: Callable[[random.Random], tuple[RenderedAlert, dict[str, Any]]],
    ) -> None:
        def _render(
            rng: random.Random, _catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            rendered, gold = fn(rng)
            return _sms_result(rendered, gold, sender=sender, primary_currency=currency)

        specs.append(TemplateSpec(name, "global_sms", "sms", None, currency, _render))

    # 1. India HDFC UPI debit SMS
    def _sms_hdfc_upi(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=45, max_major=9500)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .tag("direction", "Sent")
            .literal(" ")
            .tag("amount", f"Rs.{amt_s}")
            .literal(" from HDFC Bank A/c ")
            .tag("account", acct)
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(f" on {_pick_date_str(rng)}. Ref {_pick_utr(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("sms_in_hdfc_upi_debit", "VM-HDFCBK", "INR", _sms_hdfc_upi)

    # 2. India ICICI card spend SMS
    def _sms_icici_card(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=180, max_major=19500)
        bal_s, _ = _pick_money(rng, "INR", min_major=25000, max_major=95000)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .tag("amount", f"INR {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" on ICICI Bank Card ")
            .tag("account", acct)
            .literal(f" on {_pick_date_str(rng, style='dd_mon')} at ")
            .tag("counterparty", merch)
            .literal(f". Avl Lmt: INR {bal_s}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("sms_in_icici_card_spend", "AX-ICICIB", "INR", _sms_icici_card)

    # 3. India SBI account credit SMS
    def _sms_sbi_credit(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=2500, max_major=85000)
        emp = rng.choice(_IN_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Dear Customer, A/c ")
            .tag("account", acct)
            .literal(" is ")
            .tag("direction", "credited")
            .literal(" with ")
            .tag("amount", f"Rs. {amt_s}")
            .literal(f" on {_pick_date_str(rng, style='dd_mon')} by ")
            .tag("counterparty", emp)
            .literal(f" (IMPS Ref {_pick_utr(rng)}).")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("sms_in_sbi_acct_credit", "JD-SBIINB", "INR", _sms_sbi_credit)

    # 4. India Axis ATM cash withdrawal (counterparty=null)
    def _sms_axis_atm(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=500, max_major=10000)
        bal_s, _ = _pick_money(rng, "INR", min_major=12000, max_major=80000)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .tag("amount", f"INR {amt_s}")
            .literal(" ")
            .tag("direction", "withdrawn")
            .literal(" from Axis Bank A/c ")
            .tag("account", acct)
            .literal(f" via ATM on {_pick_date_str(rng)}. Avl Bal INR {bal_s}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("sms_in_axis_atm_cash", "CP-AXISBK", "INR", _sms_axis_atm)

    # 5. India Kotak UPI credit SMS
    def _sms_kotak_upi_cr(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=150, max_major=14000)
        person = rng.choice(_IN_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .tag("direction", "Received")
            .literal(" ")
            .tag("amount", f"Rs.{amt_s}")
            .literal(" in Kotak Bank A/c ")
            .tag("account", acct)
            .literal(" from ")
            .tag("counterparty", person)
            .literal(f" via UPI Ref {_pick_utr(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("sms_in_kotak_upi_credit", "VK-KOTAKB", "INR", _sms_kotak_upi_cr)

    # 6. India HDFC refund SMS
    def _sms_hdfc_refund(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=120, max_major=6800)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Refund of ")
            .tag("amount", f"Rs.{amt_s}")
            .literal(" from ")
            .tag("counterparty", merch)
            .literal(" has been ")
            .tag("direction", "credited")
            .literal(" to HDFC Bank Card ")
            .tag("account", acct)
            .literal(f" on {_pick_date_str(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="credit")

    add("sms_in_hdfc_refund", "VM-HDFCBK", "INR", _sms_hdfc_refund)

    # 7. India SBI UPI autopay SMS
    def _sms_sbi_autopay(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", min_major=199, max_major=2499)
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .tag("amount", f"Rs.{amt_s}")
            .literal(" ")
            .tag("direction", "autopaid")
            .literal(" from SBI A/c ")
            .tag("account", acct)
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(f" via UPI Autopay on {_pick_date_str(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("sms_in_sbi_autopay", "JD-SBIINB", "INR", _sms_sbi_autopay)

    # 8. India ICICI lakh-grouped NEFT debit SMS
    def _sms_icici_lakh(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "INR", style="lakh")
        merch = rng.choice(_IN_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("A/c ")
            .tag("account", acct)
            .literal(" ")
            .tag("direction", "debited")
            .literal(" with ")
            .tag("amount", f"Rs.{amt_s}")
            .literal(f" on {_pick_date_str(rng, style='dd_mon')}; ")
            .tag("counterparty", merch)
            .literal(f" credited via NEFT Ref {_pick_utr(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="INR", direction="debit")

    add("sms_in_icici_lakh_neft", "AX-ICICIB", "INR", _sms_icici_lakh)

    # 9. US Chase card SMS
    def _sms_us_chase(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=8, max_major=520)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .literal("Chase Alert: A ")
            .tag("direction", "charge")
            .literal(" of ")
            .tag("amount", f"${amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" was posted on card ending ")
            .tag("account", last4)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("sms_us_chase_card", "CHASMS", "USD", _sms_us_chase)

    # 10. US Bank of America ATM cash withdrawal (counterparty=null)
    def _sms_us_bofa_atm(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=40, max_major=400)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Bank of America: ")
            .tag("amount", f"${amt_s}")
            .literal(" ")
            .tag("direction", "withdrawn")
            .literal(" at ATM from checking A/c ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="debit")

    add("sms_us_bofa_atm", "BOFAAL", "USD", _sms_us_bofa_atm)

    # 11. US Citi refund SMS
    def _sms_us_citi_refund(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=14, max_major=360)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .literal("Citi Alert: ")
            .tag("amount", f"${amt_s}")
            .literal(" ")
            .tag("direction", "refunded")
            .literal(" by ")
            .tag("counterparty", merch)
            .literal(" to card ending ")
            .tag("account", last4)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("sms_us_citi_refund", "CITIBK", "USD", _sms_us_citi_refund)

    # 12. US Wells Fargo direct deposit SMS
    def _sms_us_wells_dep(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "USD", min_major=950, max_major=4200)
        emp = rng.choice(_GLOBAL_EMPLOYERS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Wells Fargo: Direct deposit of ")
            .tag("amount", f"${amt_s}")
            .literal(" from ")
            .tag("counterparty", emp)
            .literal(" ")
            .tag("direction", "credited")
            .literal(" to A/c ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="USD", direction="credit")

    add("sms_us_wells_deposit", "WFBANK", "USD", _sms_us_wells_dep)

    # 13. UK Barclays card spend SMS
    def _sms_uk_barclays(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=5, max_major=290)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .literal("Barclays: You ")
            .tag("direction", "spent")
            .literal(" ")
            .tag("amount", f"£{amt_s}")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on debit card ending ")
            .tag("account", last4)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="debit")

    add("sms_uk_barclays_card", "BARCLY", "GBP", _sms_uk_barclays)

    # 14. UK HSBC incoming credit SMS
    def _sms_uk_hsbc_cr(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "GBP", min_major=25, max_major=1100)
        person = rng.choice(_GLOBAL_PEOPLE)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("HSBC UK: ")
            .tag("amount", f"£{amt_s}")
            .literal(" ")
            .tag("direction", "received")
            .literal(" from ")
            .tag("counterparty", person)
            .literal(" into account ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="GBP", direction="credit")

    add("sms_uk_hsbc_credit", "HSBCUK", "GBP", _sms_uk_hsbc_cr)

    # 15. EU ING comma-decimal debit SMS
    def _sms_eu_ing(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "EUR", style="eu_comma", min_major=10, max_major=420)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("ING Alert: ")
            .tag("amount", f"{amt_s} €")
            .literal(" ")
            .tag("direction", "debited")
            .literal(" from account ")
            .tag("account", acct)
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("sms_eu_ing_comma", "INGBNK", "EUR", _sms_eu_ing)

    # 16. EU Santander space-grouped EUR SMS
    def _sms_eu_santander(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(
            rng, "EUR", style="eu_space_comma", min_major=1050, max_major=4600
        )
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Santander: Transfer of ")
            .tag("amount", f"{amt_s} €")
            .literal(" ")
            .tag("direction", "paid")
            .literal(" to ")
            .tag("counterparty", merch)
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="EUR", direction="debit")

    add("sms_eu_santander_space", "SANTDR", "EUR", _sms_eu_santander)

    # 17. AU CommBank card SMS
    def _sms_au_commbank(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AUD", min_major=9, max_major=380)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("CommBank: ")
            .tag("amount", f"A${amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" using card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AUD", direction="debit")

    add("sms_au_commbank_card", "COMMBK", "AUD", _sms_au_commbank)

    # 18. SG DBS card SMS
    def _sms_sg_dbs(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "SGD", min_major=8, max_major=340)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        last4 = _pick_last4(rng)
        r = (
            RenderedAlert()
            .literal("DBS Alert: ")
            .tag("amount", f"S${amt_s}")
            .literal(" ")
            .tag("direction", "charged")
            .literal(" on card ending ")
            .tag("account", last4)
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(f" on {_pick_date_str(rng)}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SGD", direction="debit")

    add("sms_sg_dbs_card", "DBSSG", "SGD", _sms_sg_dbs)

    # 19. AE Emirates NBD card SMS
    def _sms_ae_enbd(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "AED", min_major=35, max_major=1150)
        bal_s, _ = _pick_money(rng, "AED", min_major=4500, max_major=22000)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Emirates NBD: ")
            .tag("amount", f"AED {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" on Card ")
            .tag("account", acct)
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(f". Avl Bal AED {bal_s}.")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="AED", direction="debit")

    add("sms_ae_enbd_card", "ENBD", "AED", _sms_ae_enbd)

    # 20. JP Card JPY 0-decimal SMS
    def _sms_jp_jpy(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "JPY")
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Card Alert: ")
            .tag("amount", f"JPY {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="JPY", direction="debit")

    add("sms_jp_card_jpy", "JPCARD", "JPY", _sms_jp_jpy)

    # 21. SA SAR debit SMS
    def _sms_sa_sar(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "SAR", min_major=25, max_major=950)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Bank Alert: ")
            .tag("amount", f"SAR {amt_s}")
            .literal(" ")
            .tag("direction", "debited")
            .literal(" from A/c ")
            .tag("account", acct)
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="SAR", direction="debit")

    add("sms_sa_sar_debit", "SARBNK", "SAR", _sms_sa_sar)

    # 22. ZA ZAR card spend SMS
    def _sms_za_zar(rng: random.Random) -> tuple[RenderedAlert, dict[str, Any]]:
        amt_s, amt_v = _pick_money(rng, "ZAR", min_major=50, max_major=2400)
        merch = rng.choice(_GLOBAL_MERCHANTS)
        acct = f"XX{_pick_last4(rng)}"
        r = (
            RenderedAlert()
            .literal("Card Alert: ")
            .tag("amount", f"ZAR {amt_s}")
            .literal(" ")
            .tag("direction", "spent")
            .literal(" at ")
            .tag("counterparty", merch)
            .literal(" on card ")
            .tag("account", acct)
            .literal(".")
        )
        return r, _build_posted_gold(r, amount_value=amt_v, currency="ZAR", direction="debit")

    add("sms_za_zar_card", "ZARBNK", "ZAR", _sms_za_zar)

    return specs


def _build_hard_negative_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []
    none_gold: dict[str, Any] = {"decision": "none"}

    def add_push(
        name: str,
        app_id: str,
        currency: str,
        fn: Callable[[random.Random, str], RenderedAlert],
        *,
        channel: str = "app_notification",
        sender_override: str | None = None,
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered = fn(rng, display)
            return _push_result(
                rendered,
                dict(none_gold),
                catalog=catalog,
                app_id=app_id,
                primary_currency=currency,
                source_channel=channel,
                sender=sender_override,
            )

        specs.append(TemplateSpec(name, "hard_negative", channel, app_id, currency, _render))

    def add_sms(
        name: str,
        sender: str,
        currency: str,
        fn: Callable[[random.Random], RenderedAlert],
    ) -> None:
        def _render(
            rng: random.Random, _catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            return _sms_result(
                fn(rng), dict(none_gold), sender=sender, primary_currency=currency
            )

        specs.append(TemplateSpec(name, "hard_negative", "sms", None, currency, _render))

    # 1. Venmo payment request
    add_push(
        "hn_venmo_request",
        "venmo",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Payment Request")
        .nl()
        .literal(
            f"{rng.choice(_GLOBAL_PEOPLE)} requested ${_pick_money(rng, 'USD', min_major=10, max_major=180)[0]} "
            f"from you for {rng.choice(_P2P_MEMOS)}"
        ),
    )

    # 2. Google Pay collect request
    add_push(
        "hn_gpay_collect_request",
        "google_pay",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Payment request")
        .nl()
        .literal(
            f"{rng.choice(_IN_PEOPLE)} has requested ₹{_pick_money(rng, 'INR', min_major=100, max_major=5000)[0]} "
            f"from you. Pay before {_pick_date_str(rng, style='dd_mon')}"
        ),
    )

    # 3. PhonePe collect request with future conditional clause
    add_push(
        "hn_phonepe_collect_request",
        "phonepe",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Collect Request")
        .nl()
        .literal(
            f"{rng.choice(_IN_MERCHANTS)} has requested ₹{_pick_money(rng, 'INR', min_major=150, max_major=4500)[0]}. "
            "Once approved, money will be debited from your A/c"
        ),
    )

    # 4. PayPal money request
    add_push(
        "hn_paypal_money_request",
        "paypal",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Money Request")
        .nl()
        .literal(
            f"{rng.choice(_GLOBAL_PEOPLE)} requested ${_pick_money(rng, 'USD', min_major=15, max_major=290)[0]} "
            "from you via PayPal"
        ),
    )

    # 5. Google Wallet declined payment banner
    add_push(
        "hn_gwallet_payment_declined",
        "google_wallet",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Payment declined")
        .nl()
        .literal(
            f"{rng.choice(_GLOBAL_MERCHANTS)} · ${_pick_money(rng, 'USD', min_major=8, max_major=250)[0]} "
            f"· Visa ••{_pick_last4(rng)}"
        ),
    )

    # 6. Samsung Wallet declined payment
    add_push(
        "hn_swallet_payment_declined",
        "samsung_wallet",
        "GBP",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Payment failed")
        .nl()
        .literal(
            f"{rng.choice(_GLOBAL_MERCHANTS)} · £{_pick_money(rng, 'GBP', min_major=6, max_major=180)[0]} "
            f"· Card ••{_pick_last4(rng)} was declined"
        ),
    )

    # 7. Chase declined card push
    add_push(
        "hn_chase_declined_push",
        "chase",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Transaction Declined")
        .nl()
        .literal(
            f"Your ${_pick_money(rng, 'USD', min_major=20, max_major=600)[0]} purchase at "
            f"{rng.choice(_GLOBAL_MERCHANTS)} on card XX{_pick_last4(rng)} was declined"
        ),
    )

    # 8. PhonePe failed UPI payment
    add_push(
        "hn_phonepe_upi_failed",
        "phonepe",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Payment Failed")
        .nl()
        .literal(
            f"Your payment of ₹{_pick_money(rng, 'INR', min_major=90, max_major=5200)[0]} to "
            f"{rng.choice(_IN_MERCHANTS)} failed. No money was debited."
        ),
    )

    # 9. Amex pre-auth / temporary hold push
    add_push(
        "hn_amex_preauth_hold_push",
        "american_express",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Authorization Hold")
        .nl()
        .literal(
            f"A temporary hold of ${_pick_money(rng, 'USD', min_major=50, max_major=450)[0]} "
            f"was authorized by {rng.choice(_GLOBAL_MERCHANTS)} on card ••{_pick_last4(rng)}"
        ),
    )

    # 10. Barclays pre-auth hold SMS
    add_sms(
        "hn_barclays_preauth_hold_sms",
        "BARCLY",
        "GBP",
        lambda rng: RenderedAlert().literal(
            f"Barclays: Temporary authorization hold of £{_pick_money(rng, 'GBP', min_major=30, max_major=300)[0]} "
            f"placed by {rng.choice(_GLOBAL_MERCHANTS)} on card XX{_pick_last4(rng)}. Not yet posted."
        ),
    )

    # 11. Gmail statement-ready email
    add_push(
        "hn_gmail_statement_ready",
        "gmail",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Chase")
        .nl()
        .literal(
            f"Your monthly statement is ready: Statement balance ${_pick_money(rng, 'USD', min_major=250, max_major=2400)[0]}, "
            f"minimum payment due ${_pick_money(rng, 'USD', min_major=25, max_major=95)[0]} on {_pick_date_str(rng, style='mon_dd')}."
        ),
        channel="email_notification",
        sender_override="Chase",
    )

    # 12. Outlook bill-due reminder email
    add_push(
        "hn_outlook_bill_due",
        "outlook",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("HDFC Bank Cards")
        .nl()
        .literal(
            f"Bill Payment Due Reminder: Total Amount Due Rs. {_pick_money(rng, 'INR', min_major=3500, max_major=48000)[0]} "
            f"on Card XX{_pick_last4(rng)} by {_pick_date_str(rng, style='dd_mon')}."
        ),
        channel="email_notification",
        sender_override="HDFC Bank Cards",
    )

    # 13. Gmail upcoming autopay notice
    add_push(
        "hn_gmail_upcoming_autopay",
        "gmail",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Citi Alerts")
        .nl()
        .literal(
            f"Upcoming AutoPay Notice: ${_pick_money(rng, 'USD', min_major=60, max_major=850)[0]} "
            f"is scheduled to be debited on {_pick_date_str(rng, style='mon_dd')} for Card XX{_pick_last4(rng)}."
        ),
        channel="email_notification",
        sender_override="Citi Alerts",
    )

    # 14. SMS OTP with amount
    add_sms(
        "hn_sms_otp_with_amount",
        "VM-HDFCBK",
        "INR",
        lambda rng: RenderedAlert().literal(
            f"Use OTP {_pick_otp(rng)} to authorize transaction of Rs. {_pick_money(rng, 'INR', min_major=300, max_major=18000)[0]} "
            f"at {rng.choice(_IN_MERCHANTS)} on HDFC Card XX{_pick_last4(rng)}. Do not share."
        ),
    )

    # 15. Revolut push OTP with amount
    add_push(
        "hn_revolut_otp_with_amount",
        "revolut",
        "GBP",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Verification Code")
        .nl()
        .literal(
            f"Your 6-digit security code is {_pick_otp(rng)} to approve £{_pick_money(rng, 'GBP', min_major=25, max_major=480)[0]} "
            f"at {rng.choice(_GLOBAL_MERCHANTS)}."
        ),
    )

    # 16. CRED cashback/reward promo push
    add_push(
        "hn_cred_cashback_promo",
        "cred",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Exclusive Cashback Offer")
        .nl()
        .literal(
            f"Pay your utility bill and win up to ₹{_pick_money(rng, 'INR', min_major=50, max_major=500)[0]} "
            "cashback offer today! Limited time deal."
        ),
    )

    # 17. OS-redacted notification
    add_push(
        "hn_os_sensitive_redacted",
        "chase",
        "USD",
        lambda _rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Sensitive notification content hidden"),
    )

    # 18. Notification group summary
    add_push(
        "hn_notification_group_summary",
        "google_pay",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal(f"{rng.randint(2, 9)} new notifications"),
    )

    return specs


def _build_abstain_templates() -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []
    abstain_gold: dict[str, Any] = {"decision": "abstain"}

    def add_push(
        name: str,
        app_id: str,
        currency: str,
        fn: Callable[[random.Random, str], RenderedAlert],
        *,
        channel: str = "app_notification",
        sender_override: str | None = None,
    ) -> None:
        def _render(
            rng: random.Random, catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            _, display = _app_meta(catalog, app_id)
            rendered = fn(rng, display)
            return _push_result(
                rendered,
                dict(abstain_gold),
                catalog=catalog,
                app_id=app_id,
                primary_currency=currency,
                source_channel=channel,
                sender=sender_override,
            )

        specs.append(TemplateSpec(name, "abstain", channel, app_id, currency, _render))

    def add_sms(
        name: str,
        sender: str,
        currency: str,
        fn: Callable[[random.Random], RenderedAlert],
    ) -> None:
        def _render(
            rng: random.Random, _catalog: dict[str, dict[str, Any]]
        ) -> RenderedTemplateResult:
            return _sms_result(
                fn(rng), dict(abstain_gold), sender=sender, primary_currency=currency
            )

        specs.append(TemplateSpec(name, "abstain", "sms", None, currency, _render))

    # 1. Truncated card activity push missing amount
    add_push(
        "abs_chase_missing_amount",
        "chase",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Card Activity")
        .nl()
        .literal(
            f"A new transaction was recorded at {rng.choice(_GLOBAL_MERCHANTS)} "
            f"on card XX{_pick_last4(rng)}. Tap to view details."
        ),
    )

    # 2. Truncated bank SMS cut off before amount
    add_sms(
        "abs_hdfc_truncated_sms",
        "VM-HDFCBK",
        "INR",
        lambda rng: RenderedAlert().literal(
            f"HDFC Bank: Transaction on Card XX{_pick_last4(rng)} at {rng.choice(_IN_MERCHANTS)} for Rs."
        ),
    )

    # 3. Ambiguous direction push with amount
    add_push(
        "abs_revolut_ambiguous_direction",
        "revolut",
        "GBP",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Account update")
        .nl()
        .literal(
            f"Activity of £{_pick_money(rng, 'GBP', min_major=12, max_major=380)[0]} involving "
            f"{rng.choice(_GLOBAL_MERCHANTS)} on card ••{_pick_last4(rng)}. Open app to review."
        ),
    )

    # 4. Ambiguous direction email alert
    add_push(
        "abs_gmail_ambiguous_entry",
        "gmail",
        "USD",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Bank of America")
        .nl()
        .literal(
            f"Account Activity Alert: ${_pick_money(rng, 'USD', min_major=25, max_major=650)[0]} "
            f"entry posted with {rng.choice(_GLOBAL_MERCHANTS)} on A/c XX{_pick_last4(rng)}. Sign in to view."
        ),
        channel="email_notification",
        sender_override="Bank of America",
    )

    # 5. Vague UPI verification status
    add_push(
        "abs_paytm_vague_upi_status",
        "paytm",
        "INR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("UPI Update")
        .nl()
        .literal(
            f"Your UPI transaction with {rng.choice(_IN_MERCHANTS)} for "
            f"₹{_pick_money(rng, 'INR', min_major=100, max_major=4200)[0]} is being verified by your bank."
        ),
    )

    # 6. Truncated Wise email alert missing amount & direction
    add_push(
        "abs_outlook_truncated_wise",
        "outlook",
        "EUR",
        lambda rng, app: RenderedAlert()
        .header(app)
        .nl()
        .literal("Wise")
        .nl()
        .literal(
            f"Transfer update: Activity on your EUR balance with {rng.choice(_GLOBAL_MERCHANTS)}... "
            "Open Wise to see full receipt."
        ),
        channel="email_notification",
        sender_override="Wise",
    )

    return specs


def _build_all_templates() -> tuple[TemplateSpec, ...]:
    all_specs = [
        *_build_in_upi_push_templates(),
        *_build_global_bank_push_templates(),
        *_build_wallet_tap_templates(),
        *_build_p2p_push_templates(),
        *_build_email_alert_templates(),
        *_build_global_sms_templates(),
        *_build_hard_negative_templates(),
        *_build_abstain_templates(),
    ]
    names = [spec.name for spec in all_specs]
    if len(names) != len(set(names)):
        raise RuntimeError("duplicate synthetic template names detected")
    return tuple(all_specs)


TEMPLATE_SPECS: tuple[TemplateSpec, ...] = _build_all_templates()
TEMPLATE_COUNT: int = len(TEMPLATE_SPECS)


# ---------------------------------------------------------------------------
# Quota Allocation & Verification Helpers
# ---------------------------------------------------------------------------


def _allocate_archetype_counts(count: int, archetypes: tuple[str, ...]) -> dict[str, int]:
    """Allocate integer counts per archetype summing to ``count``."""
    if count <= 0:
        return {arch: 0 for arch in archetypes}
    raw = {arch: ARCHETYPE_WEIGHTS[arch] * count for arch in archetypes}
    allocated = {arch: int(val) for arch, val in raw.items()}
    # Guarantee every archetype appears when count >= len(archetypes).
    if count >= len(archetypes):
        for arch in archetypes:
            if allocated[arch] == 0:
                allocated[arch] = 1
    diff = count - sum(allocated.values())
    if diff > 0:
        order = sorted(archetypes, key=lambda a: (raw[a] - int(raw[a])), reverse=True)
        for idx in range(diff):
            allocated[order[idx % len(order)]] += 1
    elif diff < 0:
        order = sorted(archetypes, key=lambda a: (allocated[a], raw[a] - int(raw[a])), reverse=True)
        for _ in range(-diff):
            for arch in order:
                if allocated[arch] > (1 if count >= len(archetypes) else 0):
                    allocated[arch] -= 1
                    break
    return allocated


def _load_app_catalog(repo_root: Path) -> dict[str, dict[str, Any]]:
    path = repo_root / "configs" / "sms_processing" / "profiles" / "app-catalog.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(app["app_id"]): app for app in payload["apps"]}


def _load_supported_currencies(repo_root: Path) -> set[str]:
    path = repo_root / "configs" / "sms_processing" / "profiles" / "currency.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload["currencies"].keys())


def _load_validators(
    repo_root: Path,
) -> tuple[jsonschema.Draft202012Validator, jsonschema.Draft202012Validator]:
    schemas_dir = repo_root / "configs" / "sms_processing" / "schemas"
    gold_schema = json.loads(
        (schemas_dir / "sms-extractor.schema.json").read_text(encoding="utf-8")
    )
    input_schema = json.loads(
        (schemas_dir / "sms-extractor-input.schema.json").read_text(encoding="utf-8")
    )
    return (
        jsonschema.Draft202012Validator(gold_schema),
        jsonschema.Draft202012Validator(input_schema),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_synthetic_dataset(
    repo_root: Path,
    *,
    count: int = 600,
    seed: int = 42,
    include_advisory: bool = True,
) -> list[dict[str, Any]]:
    """Generate and strictly verify a deterministic synthetic multi-channel dataset."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if count == 0:
        return []

    root = Path(repo_root).resolve()
    catalog = _load_app_catalog(root)
    supported_currencies = _load_supported_currencies(root)
    gold_validator, input_validator = _load_validators(root)

    by_archetype: dict[str, list[TemplateSpec]] = {}
    for spec in TEMPLATE_SPECS:
        by_archetype.setdefault(spec.archetype, []).append(spec)
    archetypes = tuple(ARCHETYPE_WEIGHTS.keys())
    quotas = _allocate_archetype_counts(count, archetypes)

    rng = random.Random(seed)
    scheduled: list[TemplateSpec] = []
    for arch in archetypes:
        arch_specs = list(by_archetype[arch])
        rng.shuffle(arch_specs)
        needed = quotas[arch]
        for i in range(needed):
            scheduled.append(arch_specs[i % len(arch_specs)])
    rng.shuffle(scheduled)

    analyzers: dict[str, DeterministicSmsAnalyzer] = {}
    base_time = datetime(2025, 11, 1, 8, 0, 0, tzinfo=timezone.utc)
    records: list[dict[str, Any]] = []

    for idx, spec in enumerate(scheduled):
        rendered = spec.render(rng, catalog)
        if rendered.primary_currency not in supported_currencies:
            raise ValueError(f"unsupported primary_currency {rendered.primary_currency!r}")

        # Spread synthetic timestamps deterministically across ~6 months.
        offset_minutes = rng.randint(0, 180 * 24 * 60)
        received_dt = base_time + timedelta(minutes=offset_minutes, seconds=rng.randint(0, 59))
        received_iso = received_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        epoch_ms = int(received_dt.timestamp() * 1000)

        source_id = f"syn-{seed}-{idx:05d}"
        external_id = f"{spec.name}#{seed}-{idx:05d}"
        fam = normalize_sender_family(rendered.sender)

        # 1. Strict JSON Schema validation of gold (stillcent.alert-extractor/2).
        gold_validator.validate(rendered.gold)

        # 2. Strict extractor normalization + Unicode-scalar coordinate verification.
        normalized = parse_and_normalize_extraction(
            json.dumps(rendered.gold, ensure_ascii=False),
            rendered.text,
            primary_currency=rendered.primary_currency,
            enabled_profile_ids=DEFAULT_ENABLED_PROFILES,
            strict_span_coordinates=True,
        )
        if normalized.decision != rendered.gold["decision"]:
            raise AssertionError(
                f"normalized decision mismatch for {spec.name}: "
                f"{normalized.decision!r} != {rendered.gold['decision']!r}"
            )

        # 3. Assert every posted record passes the deterministic prefilter.
        if rendered.gold["decision"] == "posted":
            pf = prefilter(rendered.text)
            if pf.decision != "pass":
                raise AssertionError(
                    f"posted synthetic alert from template {spec.name!r} was excluded by prefilter "
                    f"(reason={pf.reason!r})"
                )

        record: dict[str, Any] = {
            "source_id": source_id,
            "external_id": external_id,
            "dataset_origin": DATASET_ORIGIN,
            "source_channel": rendered.source_channel,
            "source_app_id": rendered.source_app_id,
            "source_app_display_name": rendered.source_app_display_name,
            "sender": rendered.sender,
            "sender_family": fam,
            "primary_currency": rendered.primary_currency,
            "received_at_iso": received_iso,
            "text": rendered.text,
            "archetype": spec.archetype,
            "template_name": spec.name,
            "gold": rendered.gold,
        }

        # 4. Build and strictly validate extractor_input when include_advisory=True.
        if include_advisory:
            analyzer = analyzers.get(rendered.primary_currency)
            if analyzer is None:
                ctx = CurrencyContext(
                    primary_currency=rendered.primary_currency,
                    profile_ids=DEFAULT_ENABLED_PROFILES,
                )
                analyzer = DeterministicSmsAnalyzer(
                    ctx,
                    analysis_contract=ANALYSIS_CONTRACT_V3,
                )
                analyzers[rendered.primary_currency] = analyzer
            analysis = analyzer.analyze(
                rendered.text,
                operation_id=source_id,
                is_outgoing=False,
                operation_config_hash=analyzer.currency_context.config_hash,
                source_timestamp_epoch_ms=epoch_ms,
                source_timestamp_provenance=TimestampProvenance.PLATFORM_RECEIVED,
            )
            extractor_input = build_extractor_input(
                rendered.text,
                analysis,
                sender_family=fam,
                primary_currency=rendered.primary_currency,
                enabled_profile_ids=DEFAULT_ENABLED_PROFILES,
                source_channel=rendered.source_channel,
                source_app_id=rendered.source_app_id,
                source_app_display_name=rendered.source_app_display_name,
            )
            if (
                extractor_input["contract"] != EXTRACTOR_INPUT_CONTRACT
                or extractor_input["output_contract"] != EXTRACTOR_CONTRACT
            ):
                raise AssertionError("unexpected extractor_input contract headers")
            input_validator.validate(extractor_input)
            record["extractor_input"] = extractor_input

        records.append(record)

    return records


def write_synthetic_jsonl(
    records: Iterable[dict[str, Any]],
    output_path: Path,
) -> dict[str, Any]:
    """Write synthetic records to a UTF-8 LF JSONL file and return aggregate stats."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    channel_counts: Counter[str] = Counter()
    archetype_counts: Counter[str] = Counter()
    decision_counts: Counter[str] = Counter()
    currency_counts: Counter[str] = Counter()
    unique_templates: set[str] = set()
    total = 0

    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1
            channel_counts[str(record.get("source_channel", "unknown"))] += 1
            archetype_counts[str(record.get("archetype", "unknown"))] += 1
            gold = record.get("gold")
            decision = gold.get("decision", "unknown") if isinstance(gold, dict) else "unknown"
            decision_counts[str(decision)] += 1
            currency_counts[str(record.get("primary_currency", "unknown"))] += 1
            text = record.get("text")
            if isinstance(text, str):
                unique_templates.add(normalized_template(text))

    return {
        "output_path": str(target),
        "count": total,
        "unique_templates": len(unique_templates),
        "by_channel": dict(sorted(channel_counts.items())),
        "by_archetype": dict(sorted(archetype_counts.items())),
        "by_decision": dict(sorted(decision_counts.items())),
        "by_currency": dict(sorted(currency_counts.items())),
    }
