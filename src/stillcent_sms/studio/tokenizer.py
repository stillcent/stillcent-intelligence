"""Unicode-scalar tokenizer, currency/amount inference, analyzer prefill, and target builder."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from ..analyzer import ANALYSIS_CONTRACT_V3, DeterministicSmsAnalyzer
from ..currency import (
    ISO_MINOR_UNITS,
    CurrencyContext,
    CurrencyProvenance,
    normalize_money_number_text,
    parse_money,
)
from ..extractor import (
    ExtractionValidationError,
    parse_and_normalize_extraction,
)
from ..provenance import object_sha256
from ..types import CandidateKind

_LEADING_APP_HEADER_RE = re.compile(r"^\[(?P<app>[^\]\r\n]{1,64})\](?=\r?\n|$)")
_NON_WS_RE = re.compile(r"\S+")

_LEADING_PUNCT = frozenset('("\'“‘')
_TRAILING_PUNCT = frozenset('),;:"\'”’!?')
_DOT_ABBREVIATIONS = frozenset(
    {"rs.", "fr.", "no.", "ltd.", "inc.", "co.", "pvt.", "dr.", "mr.", "ms.", "st."}
)
_PURE_PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)

_MONEY_NUMBER_RE = re.compile(
    r"(?<![\w,])(?:"
    r"\d{1,3}(?:\.\d{3})+,\d{1,3}"
    r"|\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,3})?"
    r"|(?:\d{1,3}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+)(?:\.\d+)?"
    r"|\d+(?:[.,]\d+)?"
    r")(?![\w,]|\.\d|,\d)"
)
_DECLARED_MONEY_RE = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")

_DOLLAR_CURRENCIES = frozenset({"USD", "AUD", "CAD", "SGD", "HKD", "NZD", "MXN", "TWD"})
_YEN_YUAN_CURRENCIES = frozenset({"JPY", "CNY"})
_KRONA_CURRENCIES = frozenset({"SEK", "NOK", "DKK"})

_REGIONAL_PREFIX_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z])AU\$", re.IGNORECASE), "AUD"),
    (re.compile(r"(?<![A-Za-z])A\$", re.IGNORECASE), "AUD"),
    (re.compile(r"(?<![A-Za-z])CA\$", re.IGNORECASE), "CAD"),
    (re.compile(r"(?<![A-Za-z])C\$", re.IGNORECASE), "CAD"),
    (re.compile(r"(?<![A-Za-z])HK\$", re.IGNORECASE), "HKD"),
    (re.compile(r"(?<![A-Za-z])NZ\$", re.IGNORECASE), "NZD"),
    (re.compile(r"(?<![A-Za-z])NT\$", re.IGNORECASE), "TWD"),
    (re.compile(r"(?<![A-Za-z])US\$", re.IGNORECASE), "USD"),
    (re.compile(r"(?<![A-Za-z])S\$", re.IGNORECASE), "SGD"),
    (re.compile(r"(?<![A-Za-z])R\$", re.IGNORECASE), "BRL"),
    (re.compile(r"(?<![A-Za-z])Fr\.?(?![A-Za-z])", re.IGNORECASE), "CHF"),
    (re.compile(r"(?<![A-Za-z])Rs\.?(?![A-Za-z])", re.IGNORECASE), "INR"),
    (re.compile(r"(?<![A-Za-z])RM(?![A-Za-z])", re.IGNORECASE), "MYR"),
    (re.compile(r"z\u0142", re.IGNORECASE), "PLN"),
)

_SYMBOL_CURRENCY_MAP: tuple[tuple[str, str], ...] = (
    ("₹", "INR"),
    ("€", "EUR"),
    ("£", "GBP"),
    ("₪", "ILS"),
    ("₩", "KRW"),
    ("₱", "PHP"),
    ("฿", "THB"),
    ("₺", "TRY"),
    ("₫", "VND"),
)

_WALLET_HEADER_TERMS = frozenset({"google wallet", "samsung wallet", "apple wallet", "wallet tap"})
_WALLET_NON_DEBIT_CUE = re.compile(
    r"\b(?:credit|credited|refund|refunded|reversed|reversal|cashback|received|deposited|"
    r"declined|failed|rejected)\b",
    re.IGNORECASE,
)

_CREDIT_DIRECTION_TERMS = (
    "credited",
    "credit",
    "deposited",
    "deposit",
    "received",
    "refunded",
    "refund",
    "reversed",
    "reversal",
    "cashback",
    "adjusted",
    "cr",
)
_DEBIT_DIRECTION_TERMS = (
    "debited",
    "debit",
    "deducted",
    "withdrawn",
    "spent",
    "paid",
    "charged",
    "charge",
    "sent",
    "purchased",
    "purchase",
    "autopaid",
    "without otp",
    "transferred",
    "transfer",
    "transaction",
    "payment",
    "txn",
    "used",
    "dr",
)
_BLOCKING_CUE_KINDS = frozenset(
    {
        "failure",
        "negation",
        "pending",
        "due",
        "request",
        "credential_otp",
        "expectation",
        "authorization_hold",
        "promotion",
    }
)


@lru_cache(maxsize=1)
def _extractor_schema_validator() -> Draft202012Validator:
    repo_root = Path(__file__).resolve().parents[3]
    schema_path = repo_root / "configs" / "sms_processing" / "schemas" / "sms-extractor.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def validate_extractor_target(
    target: dict[str, Any],
    source: str,
    *,
    primary_currency: str = "INR",
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> None:
    """Validate a ``stillcent.alert-extractor/2`` dict strictly against schema + runtime rules."""
    validator = _extractor_schema_validator()
    errors = sorted(validator.iter_errors(target), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        path_str = ".".join(str(p) for p in first.path)
        prefix = f"{path_str}: " if path_str else ""
        raise ValueError(f"schema validation failed: {prefix}{first.message}")

    raw_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    parse_and_normalize_extraction(
        raw_json,
        source,
        primary_currency=primary_currency,
        enabled_profile_ids=enabled_profile_ids,
        strict_span_coordinates=True,
    )


def _split_chunk_spans(chunk: str, base_offset: int) -> list[tuple[int, int]]:
    """Split leading/trailing punctuation off a whitespace-delimited chunk while preserving offsets."""
    if not chunk:
        return []
    # Preserve bracketed tokens like [Google] or [App] intact if completely enclosed.
    if chunk.startswith("[") and chunk.endswith("]") and len(chunk) > 2:
        return [(base_offset, base_offset + len(chunk))]

    left = 0
    right = len(chunk)
    leading_spans: list[tuple[int, int]] = []
    trailing_spans: list[tuple[int, int]] = []

    while left < right and chunk[left] in _LEADING_PUNCT:
        leading_spans.append((base_offset + left, base_offset + left + 1))
        left += 1

    while right > left:
        ch = chunk[right - 1]
        core = chunk[left:right]
        if ch in _TRAILING_PUNCT:
            trailing_spans.append((base_offset + right - 1, base_offset + right))
            right -= 1
            continue
        if ch == ".":
            if core.casefold() in _DOT_ABBREVIATIONS:
                break
            # Keep single-letter initial like "A."? Only strip trailing period after words/numbers.
            if right - left > 1:
                trailing_spans.append((base_offset + right - 1, base_offset + right))
                right -= 1
                continue
        break

    spans: list[tuple[int, int]] = []
    spans.extend(leading_spans)
    if left < right:
        spans.append((base_offset + left, base_offset + right))
    spans.extend(reversed(trailing_spans))
    return spans


def tokenize_for_editor(source: str) -> list[dict[str, Any]]:
    """Tokenize ``source`` into clickable tokens with exact 0-based Unicode-scalar spans."""
    if not source:
        return []

    tokens: list[dict[str, Any]] = []
    cursor = 0
    line_idx = 0
    length = len(source)

    # Keep leading `[App Name]` header on line 0 as a single cleanly tappable token.
    header_match = _LEADING_APP_HEADER_RE.match(source)
    if header_match is not None:
        h_start, h_end = header_match.span()
        tokens.append(
            {
                "index": len(tokens),
                "text": source[h_start:h_end],
                "start_scalar": h_start,
                "end_scalar": h_end,
                "line": 0,
                "is_punctuation": False,
            }
        )
        cursor = h_end

    while cursor < length:
        nl_pos = source.find("\n", cursor)
        if nl_pos == -1:
            line_end = length
            next_cursor = length
        else:
            line_end = nl_pos
            next_cursor = nl_pos + 1

        segment = source[cursor:line_end]
        for match in _NON_WS_RE.finditer(segment):
            chunk_start = cursor + match.start()
            chunk_text = match.group(0)
            for span_start, span_end in _split_chunk_spans(chunk_text, chunk_start):
                tok_text = source[span_start:span_end]
                tokens.append(
                    {
                        "index": len(tokens),
                        "text": tok_text,
                        "start_scalar": span_start,
                        "end_scalar": span_end,
                        "line": line_idx,
                        "is_punctuation": bool(_PURE_PUNCT_RE.fullmatch(tok_text)),
                    }
                )

        if nl_pos != -1:
            line_idx += 1
        cursor = next_cursor

    return tokens


def infer_currency_from_span(span_text: str, primary_currency: str = "INR") -> str:
    """Infer an ISO-4217 3-letter currency code from an amount span and user primary currency."""
    fallback = primary_currency.strip().upper() if primary_currency else "INR"
    if fallback not in ISO_MINOR_UNITS:
        fallback = "INR"
    if not span_text:
        return fallback

    normalized = unicodedata.normalize("NFKC", span_text)

    # 1. Explicit 3-letter ISO currency code in the 33-currency supported table
    for match in re.finditer(r"(?<![A-Za-z])([A-Za-z]{3})(?![A-Za-z])", normalized):
        code = match.group(1).upper()
        if code in ISO_MINOR_UNITS:
            return code

    # 2. Unambiguous regional / multi-character markers (must precede bare `$`)
    for pattern, code in _REGIONAL_PREFIX_MAP:
        if pattern.search(normalized):
            return code

    # 3. Unambiguous single-character currency symbols
    for symbol, code in _SYMBOL_CURRENCY_MAP:
        if symbol in normalized:
            return code

    # 4. Ambiguous symbols resolved consistently with extractor._validate_currency_grounding
    if "$" in normalized:
        return fallback if fallback in _DOLLAR_CURRENCIES else "USD"
    if "¥" in normalized:
        return fallback if fallback in _YEN_YUAN_CURRENCIES else "JPY"
    if re.search(r"(?<![A-Za-z])kr(?![A-Za-z])", normalized, re.IGNORECASE):
        return fallback if fallback in _KRONA_CURRENCIES else fallback

    return fallback


def normalize_amount_decimal(span_text: str, currency: str) -> str | None:
    """Normalize a grounded amount span into a plain unsigned dot-decimal string."""
    if not span_text or not currency:
        return None
    code = currency.strip().upper()
    if code not in ISO_MINOR_UNITS:
        return None

    normalized = unicodedata.normalize("NFKC", span_text)
    numbers = [match.group(0) for match in _MONEY_NUMBER_RE.finditer(normalized)]
    if len(numbers) != 1:
        return None

    raw_number = numbers[0]
    try:
        parsed = parse_money(raw_number, currency=code, provenance=CurrencyProvenance.EXPLICIT_CODE)
        dot_number = normalize_money_number_text(raw_number)
    except ValueError:
        return None

    scale = ISO_MINOR_UNITS[code]
    if scale == 0:
        result = str(parsed.minor_units)
    else:
        dec = Decimal(dot_number)
        result = format(dec, "f")
        # Strip negative sign just in case (parse_money already enforces > 0)
        if result.startswith("+"):
            result = result[1:]

    return result if _DECLARED_MONEY_RE.fullmatch(result) else None


_FALLBACK_MONEY_TOKEN_RE = re.compile(
    r"^(?:(?:AU|CA|HK|NZ|NT|US|[ACSR])?\$|[₹€£¥₪₩₱฿₺₫])\s*\d",
    re.IGNORECASE,
)


def _infer_direction_from_span(span_text: str, source: str = "") -> str | None:
    normalized = " ".join(unicodedata.normalize("NFKC", span_text).casefold().split())
    stripped_brackets = normalized.strip("[]").strip()
    if stripped_brackets in _WALLET_HEADER_TERMS and not _WALLET_NON_DEBIT_CUE.search(source):
        return "debit"

    for term in _CREDIT_DIRECTION_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            return "credit"
    for term in _DEBIT_DIRECTION_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            return "debit"
    return None


def _matching_token_indices(
    tokens: Sequence[dict[str, Any]],
    start_scalar: int,
    end_scalar: int,
) -> list[int]:
    return [
        tok["index"]
        for tok in tokens
        if tok["start_scalar"] < end_scalar and tok["end_scalar"] > start_scalar
    ]


def _span_from_tokens(
    source: str,
    tokens: Sequence[dict[str, Any]],
    token_indices: Sequence[int],
) -> dict[str, Any] | None:
    valid_indices = sorted({idx for idx in token_indices if isinstance(idx, int) and 0 <= idx < len(tokens)})
    if not valid_indices:
        return None
    start = tokens[valid_indices[0]]["start_scalar"]
    end = tokens[valid_indices[-1]]["end_scalar"]
    if start < 0 or end <= start or end > len(source):
        return None
    return {
        "start_scalar": start,
        "end_scalar": end,
        "text": source[start:end],
    }


def _normalize_app_header_token(value: str) -> str:
    stripped = unicodedata.normalize("NFKC", value).strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    return " ".join(stripped.casefold().split())


def _resolve_account_reference(
    source: str,
    account_span: dict[str, Any] | None,
    explicit_reference: str | None,
) -> str | None:
    if account_span is None:
        return None
    span_text = account_span["text"].strip()
    header_match = _LEADING_APP_HEADER_RE.match(source)
    is_header_span = (
        header_match is not None
        and account_span["start_scalar"] == 0
        and account_span["end_scalar"] <= header_match.end("app") + 1
    )

    if explicit_reference is not None and explicit_reference.strip():
        cleaned = explicit_reference.strip()
        if is_header_span and header_match is not None and cleaned.lower().startswith("app:"):
            candidate_app = cleaned[4:].strip()
            if _normalize_app_header_token(candidate_app) == _normalize_app_header_token(
                header_match.group("app")
            ):
                return header_match.group("app").strip()
        return cleaned

    if span_text.startswith("[") and span_text.endswith("]") and len(span_text) > 2:
        unwrapped = span_text[1:-1].strip()
        if unwrapped:
            return unwrapped
    return span_text or None


def compute_analyzer_prefill(
    source: str,
    *,
    primary_currency: str = "INR",
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> dict[str, Any]:
    """Run ``DeterministicSmsAnalyzer(ANALYSIS_CONTRACT_V3)`` and map suggestions to token indices."""
    tokens = tokenize_for_editor(source)
    currency_ctx = CurrencyContext(primary_currency, enabled_profile_ids)
    analyzer = DeterministicSmsAnalyzer(currency_ctx, analysis_contract=ANALYSIS_CONTRACT_V3)
    op_config_hash = object_sha256(
        {
            "contract": ANALYSIS_CONTRACT_V3,
            "primary_currency": currency_ctx.primary_currency,
            "enabled_profile_ids": list(enabled_profile_ids),
        }
    )
    analysis = analyzer.analyze(
        source,
        operation_id="studio-prefill",
        operation_config_hash=op_config_hash,
    )

    cues_out: list[dict[str, Any]] = []
    balance_clauses: set[str] = set()
    has_blocking_cue = False
    for cue in analysis.cues:
        if cue.kind == "balance":
            balance_clauses.add(cue.clause_id)
        if cue.kind in _BLOCKING_CUE_KINDS:
            has_blocking_cue = True
        cues_out.append(
            {
                "kind": cue.kind,
                "reason_code": cue.reason_code,
                "clause_id": cue.clause_id,
                "start_scalar": cue.evidence.start_char,
                "end_scalar": cue.evidence.end_char,
                "text": cue.evidence.text,
                "token_indices": _matching_token_indices(
                    tokens, cue.evidence.start_char, cue.evidence.end_char
                ),
            }
        )

    candidates_out: list[dict[str, Any]] = []
    for cand in analysis.candidates:
        if cand.evidence is None or cand.explicit_absence:
            continue
        candidates_out.append(
            {
                "candidate_id": cand.candidate_id,
                "kind": cand.kind.value,
                "clause_id": cand.clause_id,
                "value": dict(cand.value),
                "start_scalar": cand.evidence.start_char,
                "end_scalar": cand.evidence.end_char,
                "text": cand.evidence.text,
                "token_indices": _matching_token_indices(
                    tokens, cand.evidence.start_char, cand.evidence.end_char
                ),
            }
        )

    # Pick primary amount candidate (preferring non-balance clause)
    amount_cands = [
        c for c in analysis.candidates_of(CandidateKind.AMOUNT) if c.evidence is not None and not c.explicit_absence
    ]
    non_balance_amounts = [c for c in amount_cands if c.clause_id not in balance_clauses]
    chosen_amount = (non_balance_amounts or amount_cands)[0] if amount_cands else None

    amount_tokens: list[int] = []
    inferred_currency = currency_ctx.primary_currency
    inferred_amount_value: str | None = None
    if chosen_amount is not None and chosen_amount.evidence is not None:
        amount_tokens = _matching_token_indices(
            tokens, chosen_amount.evidence.start_char, chosen_amount.evidence.end_char
        )
        cand_currency = chosen_amount.value.get("currency")
        if isinstance(cand_currency, str) and cand_currency.upper() in ISO_MINOR_UNITS:
            inferred_currency = cand_currency.upper()
        else:
            inferred_currency = infer_currency_from_span(
                chosen_amount.evidence.text, currency_ctx.primary_currency
            )
        inferred_amount_value = normalize_amount_decimal(
            chosen_amount.evidence.text, inferred_currency
        )
    else:
        for tok in tokens:
            if _FALLBACK_MONEY_TOKEN_RE.match(tok["text"]):
                cand_curr = infer_currency_from_span(tok["text"], currency_ctx.primary_currency)
                cand_val = normalize_amount_decimal(tok["text"], cand_curr)
                if cand_val is not None:
                    amount_tokens = [tok["index"]]
                    inferred_currency = cand_curr
                    inferred_amount_value = cand_val
                    break

    # Pick primary direction candidate (with verb-free wallet header fallback)
    dir_cands = [
        c for c in analysis.candidates_of(CandidateKind.DIRECTION) if c.evidence is not None and not c.explicit_absence
    ]
    chosen_dir = dir_cands[0] if dir_cands else None
    direction_tokens: list[int] = []
    inferred_direction: str | None = None
    if chosen_dir is not None and chosen_dir.evidence is not None:
        direction_tokens = _matching_token_indices(
            tokens, chosen_dir.evidence.start_char, chosen_dir.evidence.end_char
        )
        raw_dir = chosen_dir.value.get("direction")
        if isinstance(raw_dir, str) and raw_dir in {"debit", "credit"}:
            inferred_direction = raw_dir
        else:
            inferred_direction = _infer_direction_from_span(chosen_dir.evidence.text, source)
    elif tokens:
        first_header_dir = _infer_direction_from_span(tokens[0]["text"], source)
        if first_header_dir == "debit" and tokens[0]["text"].startswith("["):
            direction_tokens = [0]
            inferred_direction = "debit"

    # Pick primary account candidate
    acc_cands = [
        c for c in analysis.candidates_of(CandidateKind.ACCOUNT) if c.evidence is not None and not c.explicit_absence
    ]
    chosen_acc = acc_cands[0] if acc_cands else None
    account_tokens: list[int] = []
    inferred_account: str | None = None
    if chosen_acc is not None and chosen_acc.evidence is not None:
        account_tokens = _matching_token_indices(
            tokens, chosen_acc.evidence.start_char, chosen_acc.evidence.end_char
        )
        account_span = _span_from_tokens(source, tokens, account_tokens)
        inferred_account = _resolve_account_reference(source, account_span, None)

    # Pick primary counterparty candidate
    cp_cands = [
        c for c in analysis.candidates_of(CandidateKind.COUNTERPARTY) if c.evidence is not None and not c.explicit_absence
    ]
    chosen_cp = cp_cands[0] if cp_cands else None
    counterparty_tokens: list[int] = []
    inferred_counterparty: str | None = None
    if chosen_cp is not None and chosen_cp.evidence is not None:
        counterparty_tokens = _matching_token_indices(
            tokens, chosen_cp.evidence.start_char, chosen_cp.evidence.end_char
        )
        cp_span = _span_from_tokens(source, tokens, counterparty_tokens)
        if cp_span is not None:
            inferred_counterparty = cp_span["text"].strip() or None

    if has_blocking_cue or not amount_tokens or not direction_tokens:
        suggested_decision = "none"
    else:
        suggested_decision = "posted"

    return {
        "suggested_decision": suggested_decision,
        "amount_tokens": amount_tokens,
        "amount_value": inferred_amount_value,
        "currency": inferred_currency,
        "direction_tokens": direction_tokens,
        "direction": inferred_direction,
        "account_tokens": account_tokens,
        "account_reference": inferred_account,
        "counterparty_tokens": counterparty_tokens,
        "counterparty_value": inferred_counterparty,
        "cues": cues_out,
        "candidates": candidates_out,
        "reason_codes": list(analysis.reason_codes),
    }


def build_and_validate_target(
    source: str,
    *,
    decision: str,
    amount_tokens: Sequence[int] = (),
    amount_value: str | None = None,
    currency: str | None = None,
    direction_tokens: Sequence[int] = (),
    direction: str | None = None,
    account_tokens: Sequence[int] = (),
    account_reference: str | None = None,
    counterparty_tokens: Sequence[int] = (),
    counterparty_value: str | None = None,
    primary_currency: str = "INR",
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> dict[str, Any]:
    """Build and strictly validate a ``stillcent.alert-extractor/2`` target from token selections."""
    tokens = tokenize_for_editor(source)
    amount_span = _span_from_tokens(source, tokens, amount_tokens)
    direction_span = _span_from_tokens(source, tokens, direction_tokens)
    account_span = _span_from_tokens(source, tokens, account_tokens)
    counterparty_span = _span_from_tokens(source, tokens, counterparty_tokens)

    inferred_currency = (
        currency.strip().upper()
        if isinstance(currency, str) and currency.strip()
        else (
            infer_currency_from_span(amount_span["text"], primary_currency)
            if amount_span is not None
            else (primary_currency.strip().upper() or "INR")
        )
    )
    inferred_amount = (
        amount_value.strip()
        if isinstance(amount_value, str) and amount_value.strip()
        else (
            normalize_amount_decimal(amount_span["text"], inferred_currency)
            if amount_span is not None
            else None
        )
    )
    inferred_direction = (
        direction.strip().lower()
        if isinstance(direction, str) and direction.strip()
        else (
            _infer_direction_from_span(direction_span["text"], source)
            if direction_span is not None
            else None
        )
    )
    inferred_account = _resolve_account_reference(source, account_span, account_reference)
    inferred_counterparty = (
        None
        if counterparty_span is None
        else (
            counterparty_value.strip()
            if isinstance(counterparty_value, str) and counterparty_value.strip()
            else counterparty_span["text"].strip() or None
        )
    )

    spans = {
        "amount": amount_span,
        "direction": direction_span,
        "account": account_span,
        "counterparty": counterparty_span,
    }
    inferred = {
        "currency": inferred_currency,
        "amount_value": inferred_amount,
        "direction": inferred_direction,
        "account_reference": inferred_account,
        "counterparty_value": inferred_counterparty,
    }

    if decision not in {"none", "abstain", "posted"}:
        return {
            "valid": False,
            "error": f"unsupported decision: {decision!r}",
            "reason_code": "extractor_unknown_decision",
            "target": None,
            "inferred": inferred,
            "spans": spans,
        }

    if decision in {"none", "abstain"}:
        target: dict[str, Any] = {"decision": decision}
        try:
            validate_extractor_target(
                target,
                source,
                primary_currency=primary_currency,
                enabled_profile_ids=enabled_profile_ids,
            )
        except (ExtractionValidationError, ValueError) as exc:
            return {
                "valid": False,
                "error": str(exc),
                "reason_code": getattr(exc, "reason_code", "schema_validation_error"),
                "target": target,
                "inferred": inferred,
                "spans": spans,
            }
        return {
            "valid": True,
            "error": None,
            "reason_code": None,
            "target": target,
            "inferred": inferred,
            "spans": spans,
        }

    # decision == "posted"
    if amount_span is None:
        return {
            "valid": False,
            "error": "amount evidence span is required for posted transactions",
            "reason_code": "extractor_missing_amount",
            "target": None,
            "inferred": inferred,
            "spans": spans,
        }
    if not inferred_amount:
        return {
            "valid": False,
            "error": "could not normalize a valid positive amount from the selected tokens",
            "reason_code": "extractor_amount_invalid",
            "target": None,
            "inferred": inferred,
            "spans": spans,
        }
    if direction_span is None:
        return {
            "valid": False,
            "error": "direction evidence span is required for posted transactions",
            "reason_code": "extractor_missing_direction",
            "target": None,
            "inferred": inferred,
            "spans": spans,
        }
    if inferred_direction not in {"debit", "credit"}:
        return {
            "valid": False,
            "error": "direction must be 'debit' or 'credit'",
            "reason_code": "extractor_direction_invalid",
            "target": None,
            "inferred": inferred,
            "spans": spans,
        }

    target = {
        "decision": "posted",
        "amount": {
            "value": inferred_amount,
            "currency": inferred_currency,
            "evidence": amount_span,
        },
        "direction": {
            "value": inferred_direction,
            "evidence": direction_span,
        },
        "account": (
            {"reference": inferred_account, "evidence": account_span}
            if account_span is not None and inferred_account
            else None
        ),
        "counterparty": (
            {"value": inferred_counterparty, "evidence": counterparty_span}
            if counterparty_span is not None and inferred_counterparty
            else None
        ),
    }

    try:
        validate_extractor_target(
            target,
            source,
            primary_currency=primary_currency,
            enabled_profile_ids=enabled_profile_ids,
        )
    except (ExtractionValidationError, ValueError) as exc:
        return {
            "valid": False,
            "error": str(exc),
            "reason_code": getattr(exc, "reason_code", "schema_validation_error"),
            "target": target,
            "inferred": inferred,
            "spans": spans,
        }

    return {
        "valid": True,
        "error": None,
        "reason_code": None,
        "target": target,
        "inferred": inferred,
        "spans": spans,
    }
