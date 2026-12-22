"""Generalized deterministic SMS analyzer shared by triage and candidate selection."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from typing import Any

from .currency import (
    ISO_4217_CURRENT_CODES,
    ISO_MINOR_UNITS,
    CurrencyContext,
    parse_money,
)
from .profiles import resolve_profiles
from .structural_text import (
    StructuralMatch,
    StructuralView,
    build_structural_view,
    clause_for_span,
    split_clauses,
)
from .types import (
    Analysis,
    Candidate,
    CandidateKind,
    Cue,
    CurrencyProvenance,
    Direction,
    EvidenceSpan,
    TimestampProvenance,
)


ANALYSIS_CONTRACT_V1 = "stillcent.sms-analysis/1"
ANALYSIS_CONTRACT_V2 = "stillcent.sms-analysis/2"
ANALYSIS_CONTRACT_V3 = "stillcent.alert-analysis/3"
ANALYZER_BEHAVIOR_V2 = "stillcent.structural-sms-analyzer/2"
ANALYZER_BEHAVIOR_V3 = "stillcent.structural-alert-analyzer/3"

_WESTERN_INTEGER = r"(?:\d{1,3}(?:,\d{3})+|\d+)"
_LAKH_INTEGER = r"(?:\d{1,3}(?:,\d{2})+,\d{3})"
_EU_DOT_GROUP_COMMA_DEC = r"(?:\d{1,3}(?:\.\d{3})+,\d{1,3})"
_SPACE_GROUP_NUM = r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,3})?)"
_BARE_AMOUNT_CONTEXT = re.compile(
    r"\b(?:amount|amt|payment|purchase|transfer|txn|transaction|paid|spent|received|"
    r"withdrawn|deposited|refunded|debited|credited|charged)\b",
    re.IGNORECASE,
)

_DIRECTION_PATTERNS: tuple[tuple[Direction, re.Pattern[str]], ...] = (
    (
        Direction.DEBIT,
        re.compile(
            r"\b(?:has\s+been\s+|was\s+|is\s+)?(?:debited|deducted|withdrawn|spent|paid|charged)\b",
            re.IGNORECASE,
        ),
    ),
    (
        Direction.CREDIT,
        re.compile(
            r"\b(?:has\s+been\s+|was\s+|is\s+)?(?:credited|deposited|received|refunded)\b",
            re.IGNORECASE,
        ),
    ),
)

_ACCOUNT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bank_account",
        re.compile(
            r"\b(?:a/?c|acct|account)\s*(?:no\.?\s*)?(?:ending\s*(?:in|with)?\s*)?"
            r"(?P<identifier>(?:[xX*•-]+\s*)?\d{3,8})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "card",
        re.compile(
            r"\b(?:credit\s+|debit\s+)?card\s*(?:ending\s*(?:in|with)?\s*)?"
            r"(?P<identifier>(?:[xX*•-]+\s*)?\d{3,8})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "card",
        re.compile(
            r"\b(?:visa|mastercard|mc|amex|american\s+express|discover|rupay|maestro)"
            r"(?:\s+card)?(?:\s+ending\s*(?:in|with)?)?\s*"
            r"(?P<identifier>[xX*•-]{2,}\s*\d{3,8})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vpa",
        re.compile(r"\b(?P<identifier>[A-Z0-9._-]{2,}@[A-Z][A-Z0-9.-]{1,})\b", re.IGNORECASE),
    ),
)

_COUNTERPARTY_TOKEN = r"[A-Z0-9](?:[A-Z0-9&._@*/-]*[A-Z0-9&_@*/-])?"
_COUNTERPARTY_PATTERN = re.compile(
    rf"\b(?:at|to|from|by)\s+(?P<name>{_COUNTERPARTY_TOKEN}"
    rf"(?:\s+(?!(?:at|to|from|by)\s){_COUNTERPARTY_TOKEN}){{0,4}})",
    re.IGNORECASE,
)
_COUNTERPARTY_STOP_MARKER = re.compile(
    r"(?:\s|^)(?:"
    r"on\s+(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}[-\s](?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:[-\s]\d{2,4})?)\b|"
    r"(?:ref(?:\s*(?:no\.?|id|#))?|rrn)\b|"
    r"by\s+upi\b"
    r")",
    re.IGNORECASE,
)

_CUE_PATTERNS: dict[str, tuple[str, re.Pattern[str]]] = {
    "failure": (
        "non_posted_failure",
        re.compile(
            r"\b(?:failed|declined|rejected|unsuccessful|could\s+not\s+be\s+processed)\b", re.I
        ),
    ),
    "negation": (
        "negated_movement",
        re.compile(
            r"\b(?:not\s+(?:(?:been|be)\s+)?(?:debited|credited|charged|processed)|"
            r"no\s+money\s+(?:was\s+)?(?:debited|credited))\b",
            re.I,
        ),
    ),
    "pending": (
        "pending_event",
        re.compile(
            r"\b(?:pending|processing|in\s+progress|"
            r"(?:will|may|scheduled\s+to|set\s+to)\s+(?:be\s+)?"
            r"(?:debited|credited|charged|paid))\b",
            re.I,
        ),
    ),
    "due": (
        "amount_due",
        re.compile(r"\b(?:amount\s+due|payment\s+due|minimum\s+due|due\s+date)\b", re.I),
    ),
    "request": (
        "request_or_authorization",
        re.compile(
            r"\b(?:collect\s+request|payment\s+request|approve|authorize|mandate\s+request)\b", re.I
        ),
    ),
    "balance": (
        "balance_information",
        re.compile(r"\b(?:available|avail|avl|current|closing)\s+(?:a/?c\s+)?bal(?:ance)?\b", re.I),
    ),
    "promotion": (
        "promotion",
        re.compile(
            r"\b(?:offer|cashback\s+offer|discount|sale|apply\s+now|limited\s+time)\b", re.I
        ),
    ),
    "administrative": (
        "administrative",
        re.compile(
            r"\b(?:statement\s+generated|kyc|profile\s+updated|nomination|registered)\b", re.I
        ),
    ),
    "credential_otp": (
        "credential_otp",
        re.compile(
            r"\b(?:otp|one[- ]time\s+password|verification\s+code|login\s+code|passcode)\b", re.I
        ),
    ),
}

_V2_CUE_PATTERNS: dict[str, tuple[str, re.Pattern[str]]] = {
    "expectation": (
        "expected_refund_not_posted",
        re.compile(
            r"\b(?:(?:refund|reversal)(?:\s+of\s+(?:[a-z]{3}\s+)?[\d,.]+)?\s+"
            r"(?:is\s+|was\s+)?(?:expected|anticipated|promised)|"
            r"(?:expect|expected|anticipate|anticipated)\s+(?:a\s+)?(?:refund|reversal)|"
            r"(?:will|may|scheduled\s+to|set\s+to)\s+(?:be\s+)?(?:refunded|reversed))\b",
            re.I,
        ),
    ),
    "authorization_hold": (
        "authorization_or_hold_not_posted",
        re.compile(
            r"\b(?:authorization\s+hold|pre[- ]?authori[sz](?:ation|ed)?|"
            r"(?:payment|charge|transaction|amount)\s+(?:is\s+|was\s+|has\s+been\s+)?"
            r"authori[sz]ed|(?:temporary\s+)?hold\s+(?:of|for|on)|"
            r"(?:payment|charge|transaction|amount)\s+(?:is\s+|was\s+|has\s+been\s+)?held)\b",
            re.I,
        ),
    ),
}

_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("refund", re.compile(r"\b(?:refund|refunded|reversal|reversed)\b", re.I)),
    ("wallet", re.compile(r"\bwallet\b", re.I)),
    ("cash_withdrawal", re.compile(r"\b(?:cash\s+withdrawal|withdrawn|atm)\b", re.I)),
    ("cash_deposit", re.compile(r"\b(?:cash\s+deposit|deposited)\b", re.I)),
    ("fee_charge", re.compile(r"\b(?:fee|fees|service\s+charge)\b", re.I)),
    ("salary_income", re.compile(r"\bsalary\b", re.I)),
    ("upi_transfer", re.compile(r"\b(?:upi|vpa)\b", re.I)),
    ("bank_transfer", re.compile(r"\b(?:transfer|imps|neft|rtgs|nach)\b", re.I)),
    ("card_purchase", re.compile(r"\b(?:card\s+purchase|purchase\s+on\s+(?:your\s+)?card)\b", re.I)),
    ("merchant_payment", re.compile(r"\b(?:merchant\s+payment|purchase|spent|paid)\b", re.I)),
)

_CLAUSE_STATE_BY_CUE = {
    "failure": "failed",
    "negation": "failed",
    "pending": "pending",
    "due": "due",
    "request": "request",
    "expectation": "expectation",
    "authorization_hold": "authorization",
    "credential_otp": "security",
}


class DeterministicSmsAnalyzer:
    """Enumerate source-backed cues and candidates without assigning human truth."""

    def __init__(
        self,
        currency_context: CurrencyContext,
        *,
        analysis_contract: str = ANALYSIS_CONTRACT_V1,
    ) -> None:
        if analysis_contract not in {
            ANALYSIS_CONTRACT_V1,
            ANALYSIS_CONTRACT_V2,
            ANALYSIS_CONTRACT_V3,
        }:
            raise ValueError("analysis contract is unsupported")
        self.currency_context = currency_context
        self.analysis_contract = analysis_contract
        self.profiles = resolve_profiles(currency_context.profile_ids)
        self.transaction_terms = tuple(
            dict.fromkeys(term for profile in self.profiles for term in profile.transaction_terms)
        )
        self.number_expression = self._number_expression()
        self.explicit_code_amount_pattern = re.compile(
            rf"(?<![A-Z])(?P<currency>[A-Z]{{3}})\s*[:.-]?\s*"
            rf"(?P<number>{self.number_expression})(?![\w,]|\.\d|,\d)",
            re.IGNORECASE,
        )
        self.postfix_code_amount_pattern = re.compile(
            rf"(?<![\w,])(?P<number>{self.number_expression})\s*"
            rf"(?P<currency>[A-Z]{{3}})(?![A-Za-z])",
            re.IGNORECASE,
        )
        self.bare_number_pattern = re.compile(
            rf"(?<![\w,])(?P<number>{self.number_expression})(?![\w,]|\.\d|,\d)"
        )

    def analyze(
        self,
        source: str,
        *,
        operation_id: str,
        is_outgoing: bool | None = None,
        input_valid: bool = True,
        operation_config_hash: str | None = None,
        source_timestamp_epoch_ms: int | None = None,
        source_timestamp_provenance: TimestampProvenance = TimestampProvenance.UNKNOWN,
    ) -> Analysis:
        if not isinstance(source, str):
            source = ""
            input_valid = False
        if not operation_id:
            raise ValueError("operation_id is required to scope candidate IDs")
        if self.analysis_contract in {ANALYSIS_CONTRACT_V2, ANALYSIS_CONTRACT_V3}:
            if not _is_sha256(operation_config_hash):
                raise ValueError("analysis /2 requires an operation configuration hash")
            if not isinstance(source_timestamp_provenance, TimestampProvenance):
                raise ValueError("analysis timestamp provenance is unsupported")
            if source_timestamp_epoch_ms is not None and (
                isinstance(source_timestamp_epoch_ms, bool)
                or not isinstance(source_timestamp_epoch_ms, int)
                or source_timestamp_epoch_ms < 0
            ):
                raise ValueError("analysis source timestamp is invalid")
            if (
                source_timestamp_epoch_ms is None
                and source_timestamp_provenance != TimestampProvenance.UNKNOWN
            ):
                raise ValueError("analysis timestamp provenance requires a timestamp")

        source_fingerprint = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if self.analysis_contract == ANALYSIS_CONTRACT_V1:
            analysis_identity = (
                f"{operation_id}\0{source_fingerprint}\0{self.currency_context.config_hash}"
            )
            config_hash = self.currency_context.config_hash
        elif self.analysis_contract == ANALYSIS_CONTRACT_V2:
            analysis_identity = (
                f"{operation_id}\0{source_fingerprint}\0{operation_config_hash}\0"
                f"{ANALYZER_BEHAVIOR_V2}"
            )
            config_hash = operation_config_hash
        else:
            analysis_identity = (
                f"{operation_id}\0{source_fingerprint}\0{operation_config_hash}\0"
                f"{ANALYZER_BEHAVIOR_V3}"
            )
            config_hash = operation_config_hash
        analysis_id = hashlib.sha256(analysis_identity.encode()).hexdigest()[:24]
        structural_view = build_structural_view(source)
        clauses = split_clauses(source)
        candidates: list[Candidate] = []
        cues: list[Cue] = []

        cue_patterns = dict(_CUE_PATTERNS)
        if self.analysis_contract in {ANALYSIS_CONTRACT_V2, ANALYSIS_CONTRACT_V3}:
            cue_patterns.update(_V2_CUE_PATTERNS)
        for kind, (reason_code, pattern) in cue_patterns.items():
            for match in structural_view.finditer(pattern):
                cues.append(self._cue(source, clauses, analysis_id, kind, reason_code, match))

        explicit_currency_spans = [
            match.span()
            for code_pattern in (self.explicit_code_amount_pattern, self.postfix_code_amount_pattern)
            for match in structural_view.finditer(code_pattern)
            if match.group("currency").upper() in ISO_4217_CURRENT_CODES
        ]
        for _currency, _marker, pattern in self._marker_patterns():
            explicit_currency_spans.extend(
                match.span() for match in structural_view.finditer(pattern)
            )
        for pattern in self._ambiguous_marker_patterns():
            for match in structural_view.finditer(pattern):
                if self._overlaps(match.span(), explicit_currency_spans):
                    continue
                cues.append(
                    self._cue(
                        source,
                        clauses,
                        analysis_id,
                        "currency_ambiguous",
                        "ambiguous_currency_marker",
                        match,
                    )
                )
        for code_pattern in (self.explicit_code_amount_pattern, self.postfix_code_amount_pattern):
            for match in structural_view.finditer(code_pattern):
                code = match.group("currency").upper()
                if code in ISO_4217_CURRENT_CODES and code not in ISO_MINOR_UNITS:
                    cues.append(
                        self._cue(
                            source,
                            clauses,
                            analysis_id,
                            "currency_unsupported",
                            "unsupported_currency_code",
                            match,
                        )
                    )

        for profile in self.profiles:
            for rail, terms in profile.rails.items():
                rail_pattern = re.compile(
                    r"\b(?:" + "|".join(re.escape(term) for term in terms) + r")\b",
                    re.IGNORECASE,
                )
                for match in structural_view.finditer(rail_pattern):
                    cues.append(
                        self._cue(
                            source, clauses, analysis_id, "payment_rail", f"rail_{rail}", match
                        )
                    )

        candidates.extend(self._amount_candidates(source, structural_view, clauses, analysis_id))
        candidates.extend(
            self._direction_candidates(source, structural_view, clauses, analysis_id, cues)
        )
        account_candidates = tuple(
            self._account_candidates(source, structural_view, clauses, analysis_id)
        )
        non_vpa_account_spans = [
            (candidate.evidence.start_char, candidate.evidence.end_char)
            for candidate in account_candidates
            if candidate.evidence is not None
            and candidate.value.get("account_type") in {"bank_account", "card"}
        ]
        candidates.extend(account_candidates)
        candidates.extend(
            self._counterparty_candidates(
                source,
                structural_view,
                clauses,
                analysis_id,
                non_vpa_account_spans=non_vpa_account_spans,
            )
        )
        candidates.extend(self._absence_candidates(analysis_id))

        candidates = self._deduplicate_candidates(
            candidates,
            reject_duplicates=self.analysis_contract
            in {ANALYSIS_CONTRACT_V2, ANALYSIS_CONTRACT_V3},
        )
        cues = self._deduplicate_cues(cues)
        reason_codes = self._aggregate_reason_codes(candidates, cues, input_valid, is_outgoing)
        metadata: dict[str, Any] = {
            "input_valid": bool(input_valid and source.strip()),
            "is_outgoing": is_outgoing,
            "normalized_structural_fingerprint": hashlib.sha256(
                structural_view.normalized.encode("utf-8")
            ).hexdigest(),
            "completed_event_candidate_count": sum(
                candidate.kind == CandidateKind.DIRECTION for candidate in candidates
            ),
            "completed_event_clause_count": len(
                {
                    candidate.clause_id
                    for candidate in candidates
                    if candidate.kind == CandidateKind.DIRECTION and candidate.clause_id is not None
                }
            ),
        }
        if self.analysis_contract in {ANALYSIS_CONTRACT_V2, ANALYSIS_CONTRACT_V3}:
            behavior_version = (
                ANALYZER_BEHAVIOR_V3
                if self.analysis_contract == ANALYSIS_CONTRACT_V3
                else ANALYZER_BEHAVIOR_V2
            )
            metadata.update(
                {
                    "analyzer_behavior_version": behavior_version,
                    "currency_context_hash": self.currency_context.config_hash,
                    "unicode_behavior": {
                        "normalization": "per_code_point_nfkc_casefold",
                        "whitespace": "collapse_unicode_whitespace",
                        "unicode_database_version": unicodedata.unidata_version,
                    },
                    "source_timestamp": {
                        "epoch_ms": source_timestamp_epoch_ms,
                        "provenance": source_timestamp_provenance.value,
                    },
                    "clause_annotations": self._clause_annotations(
                        source,
                        structural_view,
                        clauses,
                        candidates,
                        cues,
                    ),
                }
            )
        if self.analysis_contract == ANALYSIS_CONTRACT_V3:
            metadata["reference_ids"] = _extract_reference_ids(source, structural_view)
            metadata["embedded_timestamps"] = _extract_embedded_timestamps(
                source, structural_view
            )
        return Analysis(
            contract=self.analysis_contract,
            analysis_id=analysis_id,
            source_fingerprint=source_fingerprint,
            profile_id="+".join(profile.profile_id for profile in self.profiles),
            config_hash=config_hash,
            primary_currency=self.currency_context.primary_currency,
            source_length_chars=len(source),
            source_length_utf8=len(source.encode("utf-8")),
            clauses=clauses,
            candidates=tuple(candidates),
            cues=tuple(cues),
            reason_codes=tuple(sorted(reason_codes)),
            metadata=metadata,
        )

    def _amount_candidates(
        self,
        source: str,
        structural_view: StructuralView,
        clauses: tuple,
        analysis_id: str,
    ) -> Iterable[Candidate]:
        covered: list[tuple[int, int]] = []
        for code_pattern in (self.explicit_code_amount_pattern, self.postfix_code_amount_pattern):
            for match in structural_view.finditer(code_pattern):
                if self._overlaps(match.span(), covered):
                    continue
                code = match.group("currency").upper()
                if code not in ISO_MINOR_UNITS:
                    if code in ISO_4217_CURRENT_CODES:
                        covered.append(match.span())
                    continue
                try:
                    money = parse_money(
                        match.group("number"),
                        currency=code,
                        provenance=CurrencyProvenance.EXPLICIT_CODE,
                    )
                except ValueError:
                    continue
                covered.append(match.span())
                yield self._candidate(
                    source,
                    clauses,
                    analysis_id,
                    CandidateKind.AMOUNT,
                    match.start(),
                    match.end(),
                    {
                        "minor_units": money.minor_units,
                        "currency": money.currency,
                        "currency_provenance": money.provenance.value,
                    },
                )

        marker_patterns = self._marker_patterns()
        for currency, marker, pattern in marker_patterns:
            for match in structural_view.finditer(pattern):
                if self._overlaps(match.span(), covered):
                    continue
                try:
                    money = parse_money(
                        match.group("number"),
                        currency=currency,
                        provenance=CurrencyProvenance.EXPLICIT_UNAMBIGUOUS_MARKER,
                    )
                except ValueError:
                    continue
                covered.append(match.span())
                yield self._candidate(
                    source,
                    clauses,
                    analysis_id,
                    CandidateKind.AMOUNT,
                    match.start(),
                    match.end(),
                    {
                        "minor_units": money.minor_units,
                        "currency": money.currency,
                        "currency_provenance": money.provenance.value,
                        "marker": marker,
                    },
                )

        for pattern in self._ambiguous_marker_patterns():
            covered.extend(match.span() for match in structural_view.finditer(pattern))

        # Known account identifiers are never valid bare-money evidence.
        for _account_type, pattern in _ACCOUNT_PATTERNS:
            covered.extend(match.span() for match in structural_view.finditer(pattern))

        if not _BARE_AMOUNT_CONTEXT.search(structural_view.normalized):
            return
        for match in structural_view.finditer(self.bare_number_pattern):
            if self._overlaps(match.span(), covered):
                continue
            local_context = structural_view.normalized[
                max(0, match.normalized_start - 40) : min(
                    len(structural_view.normalized), match.normalized_end + 40
                )
            ]
            if not _BARE_AMOUNT_CONTEXT.search(local_context):
                continue
            try:
                money = parse_money(
                    match.group("number"),
                    currency=self.currency_context.primary_currency,
                    provenance=CurrencyProvenance.USER_PRIMARY_DEFAULT,
                )
            except ValueError:
                continue
            yield self._candidate(
                source,
                clauses,
                analysis_id,
                CandidateKind.AMOUNT,
                match.start(),
                match.end(),
                {
                    "minor_units": money.minor_units,
                    "currency": money.currency,
                    "currency_provenance": money.provenance.value,
                },
                context=("bare_amount_with_transaction_context",),
            )

    def _direction_candidates(
        self,
        source: str,
        structural_view: StructuralView,
        clauses: tuple,
        analysis_id: str,
        cues: list[Cue],
    ) -> Iterable[Candidate]:
        blocking_kinds = {"negation", "pending", "request", "expectation", "authorization_hold"}
        non_completed = [cue.evidence for cue in cues if cue.kind in blocking_kinds]
        blocked_clauses = {
            cue.clause_id
            for cue in cues
            if cue.kind in blocking_kinds and cue.clause_id != "cl_unknown"
        }
        for direction, pattern in _DIRECTION_PATTERNS:
            for match in structural_view.finditer(pattern):
                if self.analysis_contract in {ANALYSIS_CONTRACT_V2, ANALYSIS_CONTRACT_V3}:
                    clause_id = clause_for_span(clauses, match.start(), match.end())
                    blocked = clause_id in blocked_clauses
                else:
                    blocked = any(
                        evidence.start_char <= match.start() and evidence.end_char >= match.end()
                        for evidence in non_completed
                    )
                if blocked:
                    continue
                yield self._candidate(
                    source,
                    clauses,
                    analysis_id,
                    CandidateKind.DIRECTION,
                    match.start(),
                    match.end(),
                    {"direction": direction.value},
                )

    def _account_candidates(
        self,
        source: str,
        structural_view: StructuralView,
        clauses: tuple,
        analysis_id: str,
    ) -> Iterable[Candidate]:
        for account_type, pattern in _ACCOUNT_PATTERNS:
            for match in structural_view.finditer(pattern):
                identifier = source[match.start("identifier") : match.end("identifier")]
                yield self._candidate(
                    source,
                    clauses,
                    analysis_id,
                    CandidateKind.ACCOUNT,
                    match.start(),
                    match.end(),
                    {"account_type": account_type, "identifier": identifier},
                )

    def _counterparty_candidates(
        self,
        source: str,
        structural_view: StructuralView,
        clauses: tuple,
        analysis_id: str,
        *,
        non_vpa_account_spans: list[tuple[int, int]] | None = None,
    ) -> Iterable[Candidate]:
        stop_words = {"your", "the", "a", "an", "account", "card", "bank", "a/c", "acct"}
        account_spans = non_vpa_account_spans or []
        for match in structural_view.finditer(_COUNTERPARTY_PATTERN):
            start = match.start("name")
            end = match.end("name")
            raw_span = source[start:end]
            newline_index = next(
                (idx for idx, char in enumerate(raw_span) if char in "\r\n"),
                None,
            )
            if newline_index is not None:
                raw_span = raw_span[:newline_index]
            stop_match = _COUNTERPARTY_STOP_MARKER.search(raw_span)
            if stop_match is not None:
                raw_span = raw_span[: stop_match.start()]
            raw_span = raw_span.rstrip()
            end = start + len(raw_span)
            if end <= start:
                continue
            words = unicodedata.normalize("NFKC", raw_span).casefold().split()
            if not words or all(word in stop_words for word in words):
                continue
            if (
                raw_span.strip().casefold() == "upi"
                and source[match.start() : start].strip().casefold() == "by"
            ):
                continue
            if self._overlaps((start, end), account_spans):
                continue
            if words[-1] == "bank" and any(
                acc_start >= end and not source[end:acc_start].strip(" ,:-")
                for acc_start, _ in account_spans
            ):
                continue
            yield self._candidate(
                source,
                clauses,
                analysis_id,
                CandidateKind.COUNTERPARTY,
                start,
                end,
                {"surface": raw_span},
            )

    def _absence_candidates(self, analysis_id: str) -> Iterable[Candidate]:
        for kind in (CandidateKind.ACCOUNT, CandidateKind.COUNTERPARTY):
            value = {"state": "absent"}
            yield Candidate(
                candidate_id=self._candidate_id(analysis_id, kind, None, value),
                kind=kind,
                clause_id=None,
                evidence=None,
                value=value,
                context=("explicit_absence",),
                explicit_absence=True,
            )

    def _marker_patterns(self) -> Iterable[tuple[str, str, re.Pattern[str]]]:
        seen: set[tuple[str, str]] = set()
        entries: list[tuple[str, str]] = []
        for profile in self.profiles:
            for currency, markers in profile.explicit_markers.items():
                for marker in markers:
                    key = (currency, marker.casefold())
                    if key in seen or marker.casefold() == currency.casefold():
                        continue
                    seen.add(key)
                    entries.append((currency, marker))
        # Longest marker first ensures regional prefixes (S$, AU$, NT$, Fr.) match before short substrings.
        entries.sort(key=lambda item: len(item[1]), reverse=True)
        for currency, marker in entries:
            escaped = re.escape(marker)
            prefix_pattern = re.compile(
                rf"(?<![^\W\d_])(?:{escaped})\s*[:.-]?\s*"
                rf"(?P<number>{self.number_expression})(?![\w,]|\.\d|,\d)",
                re.IGNORECASE,
            )
            yield currency, marker, prefix_pattern
            postfix_pattern = re.compile(
                rf"(?<![\w,])(?P<number>{self.number_expression})\s*"
                rf"(?:{escaped})(?![^\W\d_])",
                re.IGNORECASE,
            )
            yield currency, marker, postfix_pattern

    def _ambiguous_marker_patterns(self) -> Iterable[re.Pattern[str]]:
        seen: set[str] = set()
        for profile in self.profiles:
            for marker in profile.ambiguous_markers:
                key = marker.casefold()
                if key in seen:
                    continue
                seen.add(key)
                yield re.compile(
                    rf"(?<!\w)(?:{re.escape(marker)})\s*[:.-]?\s*"
                    rf"(?P<number>{self.number_expression})(?![\w,]|\.\d|,\d)",
                    re.IGNORECASE,
                )
                if marker == "kr":
                    yield re.compile(
                        rf"(?<![\w,])(?P<number>{self.number_expression})\s*"
                        rf"(?:{re.escape(marker)})(?![^\W\d_])",
                        re.IGNORECASE,
                    )

    def _number_expression(self) -> str:
        styles = {style for profile in self.profiles for style in profile.grouping_styles}
        unsupported = styles - {"western", "lakh", "european_comma_decimal"}
        if unsupported or "western" not in styles:
            raise ValueError("analyzer profile has unsupported numeric grouping")
        patterns = []
        if "european_comma_decimal" in styles:
            patterns.append(_EU_DOT_GROUP_COMMA_DEC)
            patterns.append(_SPACE_GROUP_NUM)
        if "lakh" in styles:
            patterns.append(rf"{_LAKH_INTEGER}(?:\.\d{{1,3}})?")
        patterns.append(rf"{_WESTERN_INTEGER}(?:\.\d{{1,3}})?")
        if "european_comma_decimal" in styles:
            patterns.append(r"\d+(?:,\d{1,2})?")
        return rf"(?:{'|'.join(patterns)})"

    def _candidate(
        self,
        source: str,
        clauses: tuple,
        analysis_id: str,
        kind: CandidateKind,
        start: int,
        end: int,
        value: dict[str, Any],
        *,
        context: tuple[str, ...] = (),
    ) -> Candidate:
        evidence = EvidenceSpan.from_source(source, start, end)
        clause_id = clause_for_span(clauses, start, end)
        return Candidate(
            candidate_id=self._candidate_id(analysis_id, kind, evidence, value),
            kind=kind,
            clause_id=clause_id,
            evidence=evidence,
            value=value,
            context=context,
        )

    def _cue(
        self,
        source: str,
        clauses: tuple,
        analysis_id: str,
        kind: str,
        reason_code: str,
        match: StructuralMatch,
    ) -> Cue:
        evidence = EvidenceSpan.from_source(source, match.start(), match.end())
        clause_id = clause_for_span(clauses, match.start(), match.end()) or "cl_unknown"
        digest = hashlib.sha256(
            f"{analysis_id}|cue|{kind}|{match.start()}|{match.end()}".encode()
        ).hexdigest()[:12]
        return Cue(f"q_{digest}", kind, clause_id, evidence, reason_code)

    @staticmethod
    def _candidate_id(
        analysis_id: str,
        kind: CandidateKind,
        evidence: EvidenceSpan | None,
        value: dict[str, Any],
    ) -> str:
        span = "absent" if evidence is None else f"{evidence.start_char}:{evidence.end_char}"
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(
            f"{analysis_id}|{kind.value}|{span}|{payload}".encode()
        ).hexdigest()[:12]
        prefix = {
            CandidateKind.AMOUNT: "amt",
            CandidateKind.DIRECTION: "dir",
            CandidateKind.ACCOUNT: "acc",
            CandidateKind.COUNTERPARTY: "cp",
        }[kind]
        return f"{prefix}_{digest}"

    @staticmethod
    def _overlaps(span: tuple[int, int], covered: list[tuple[int, int]]) -> bool:
        return any(
            span[0] < other_end and span[1] > other_start for other_start, other_end in covered
        )

    @staticmethod
    def _deduplicate_candidates(
        candidates: list[Candidate], *, reject_duplicates: bool
    ) -> list[Candidate]:
        by_id: dict[str, Candidate] = {}
        for candidate in candidates:
            if candidate.candidate_id in by_id:
                if reject_duplicates:
                    raise ValueError("analysis candidate ID collision")
                continue
            by_id[candidate.candidate_id] = candidate
        return list(by_id.values())

    @staticmethod
    def _deduplicate_cues(cues: list[Cue]) -> list[Cue]:
        return list({cue.cue_id: cue for cue in cues}.values())

    @staticmethod
    def _aggregate_reason_codes(
        candidates: list[Candidate], cues: list[Cue], input_valid: bool, is_outgoing: bool | None
    ) -> set[str]:
        reasons = {cue.reason_code for cue in cues}
        if not input_valid:
            reasons.add("invalid_input")
        if is_outgoing is True:
            reasons.add("reliable_outgoing_metadata")
        currencies = {
            candidate.value["currency"]
            for candidate in candidates
            if candidate.kind == CandidateKind.AMOUNT
        }
        if len(currencies) > 1:
            reasons.add("conflicting_currencies")
        if any(candidate.kind == CandidateKind.AMOUNT for candidate in candidates):
            reasons.add("amount_candidate_present")
        if any(candidate.kind == CandidateKind.DIRECTION for candidate in candidates):
            reasons.add("completed_direction_candidate_present")
        return reasons

    @staticmethod
    def _clause_annotations(
        source: str,
        structural_view: StructuralView,
        clauses: tuple,
        candidates: list[Candidate],
        cues: list[Cue],
    ) -> list[dict[str, Any]]:
        states_by_clause: dict[str, set[str]] = {
            clause.clause_id: set() for clause in clauses
        }
        families_by_clause: dict[str, list[dict[str, Any]]] = {
            clause.clause_id: [] for clause in clauses
        }
        for cue in cues:
            state = _CLAUSE_STATE_BY_CUE.get(cue.kind)
            if state is not None and cue.clause_id in states_by_clause:
                states_by_clause[cue.clause_id].add(state)
        for candidate in candidates:
            if candidate.kind == CandidateKind.DIRECTION and candidate.clause_id in states_by_clause:
                states_by_clause[candidate.clause_id].add("completed")
        for family, pattern in _FAMILY_PATTERNS:
            for match in structural_view.finditer(pattern):
                clause_id = clause_for_span(clauses, match.start(), match.end())
                if clause_id is None:
                    continue
                evidence = EvidenceSpan.from_source(source, match.start(), match.end())
                families_by_clause[clause_id].append(
                    {
                        "family": family,
                        "evidence": {
                            "start_char": evidence.start_char,
                            "end_char": evidence.end_char,
                            "start_utf8": evidence.start_utf8,
                            "end_utf8": evidence.end_utf8,
                            "text": evidence.text,
                        },
                    }
                )
        return [
            {
                "clause_id": clause.clause_id,
                "states": sorted(states_by_clause[clause.clause_id]) or ["unknown"],
                "financial_families": families_by_clause[clause.clause_id],
            }
            for clause in clauses
        ]


_LABELED_REF_PATTERN = re.compile(
    r"\b(?P<label>upi\s*ref(?:\s*no\.?)?|utr(?:\s*no\.?)?|rrn|"
    r"imps\s*ref(?:\s*no\.?)?|neft\s*ref(?:\s*no\.?)?|"
    r"txn\s*(?:id|no\.?|ref)|transaction\s*(?:id|ref|no\.?)|"
    r"ref(?:erence)?(?:\s*(?:no\.?|id|#))?)"
    r"\s*(?::|#|-|\bis\b)?\s*(?P<value>[A-Z0-9]{6,32})\b",
    re.IGNORECASE,
)
_SLASH_UTR_PATTERN = re.compile(
    r"\b(?:upi|imps)\s*[/:]\s*(?P<value>\d{12})\b",
    re.IGNORECASE,
)

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_ISO_DATETIME_RE = re.compile(
    r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})[T ]"
    r"(?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
    r"(?P<tz>Z|[+-]\d{2}:?\d{2})?\b"
)
_DMY_DATETIME_RE = re.compile(
    r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{2,4})"
    r"(?:,?\s+|\s+at\s+)"
    r"(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?"
    r"(?:\s*(?P<ampm>am|pm))?\b",
    re.IGNORECASE,
)
_DMONY_DATETIME_RE = re.compile(
    r"\b(?P<d>\d{1,2})[-\s](?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[-\s](?P<y>\d{2,4})(?:,?\s+|\s+at\s+)"
    r"(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?(?:\s*(?P<ampm>am|pm))?\b",
    re.IGNORECASE,
)
_MONDY_DATETIME_RE = re.compile(
    r"\b(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+(?P<d>\d{1,2}),\s*(?P<y>\d{4})(?:,?\s+|\s+at\s+)"
    r"(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?(?:\s*(?P<ampm>am|pm))?\b",
    re.IGNORECASE,
)
_TIME_ONLY_AT_RE = re.compile(
    r"(?:\b(?:at|time)\s*[: ]?|@\s*)(?P<time>(?P<H>\d{1,2}):(?P<M>\d{2})(?::(?P<S>\d{2}))?(?:\s*(?P<ampm>am|pm))?)\b",
    re.IGNORECASE,
)
_TIME_ONLY_HMS_RE = re.compile(
    r"\b(?P<H>\d{1,2}):(?P<M>\d{2}):(?P<S>\d{2})(?:\s*(?P<ampm>am|pm))?\b",
    re.IGNORECASE,
)
_DATE_ONLY_ISO_RE = re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})\b")
_DATE_ONLY_DMY_RE = re.compile(r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{2,4})\b")
_DATE_ONLY_DMONY_RE = re.compile(
    r"\b(?P<d>\d{1,2})[-\s](?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"[-\s](?P<y>\d{2,4})\b",
    re.IGNORECASE,
)


def _evidence_dict(source: str, start: int, end: int) -> dict[str, Any]:
    span = EvidenceSpan.from_source(source, start, end)
    return {
        "start_char": span.start_char,
        "end_char": span.end_char,
        "start_utf8": span.start_utf8,
        "end_utf8": span.end_utf8,
        "text": span.text,
    }


def _extract_reference_ids(source: str, structural_view: StructuralView) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_spans: set[tuple[int, int, str]] = set()
    for match in structural_view.finditer(_LABELED_REF_PATTERN):
        val_start = match.start("value")
        val_end = match.end("value")
        raw_value = source[val_start:val_end]
        if not any(ch.isdigit() for ch in raw_value):
            continue
        label = match.group("label").casefold()
        normalized_value = raw_value.upper()
        if len(normalized_value) == 12 and normalized_value.isdigit():
            ref_type = "utr_12d"
        elif "rrn" in label:
            ref_type = "rrn"
        elif "txn" in label or "transaction" in label:
            ref_type = "txn_id"
        else:
            ref_type = "ref_no"
        key = (val_start, val_end, normalized_value)
        if key not in seen_spans:
            seen_spans.add(key)
            items.append(
                {
                    "ref_type": ref_type,
                    "value": normalized_value,
                    "evidence": _evidence_dict(source, val_start, val_end),
                }
            )
    for match in structural_view.finditer(_SLASH_UTR_PATTERN):
        val_start = match.start("value")
        val_end = match.end("value")
        raw_value = source[val_start:val_end]
        key = (val_start, val_end, raw_value)
        if key not in seen_spans:
            seen_spans.add(key)
            items.append(
                {
                    "ref_type": "utr_12d",
                    "value": raw_value,
                    "evidence": _evidence_dict(source, val_start, val_end),
                }
            )
    items.sort(key=lambda item: (item["evidence"]["start_char"], item["evidence"]["end_char"]))
    return items


def _normalize_year(year_str: str) -> int:
    year = int(year_str)
    if len(year_str) == 2:
        return 2000 + year if year < 70 else 1900 + year
    return year


def _normalize_hour(hour: int, ampm: str | None) -> int:
    if ampm is None:
        return hour
    marker = ampm.casefold()
    if not 1 <= hour <= 12:
        raise ValueError("12-hour clock out of range")
    if marker == "am":
        return 0 if hour == 12 else hour
    return 12 if hour == 12 else hour + 12


def _parse_tz_offset(tz_text: str | None) -> timezone:
    if not tz_text or tz_text.upper() == "Z":
        return timezone.utc
    compact = tz_text.replace(":", "")
    sign = 1 if compact[0] == "+" else -1
    hours = int(compact[1:3])
    minutes = int(compact[3:5])
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _extract_embedded_timestamps(
    source: str, structural_view: StructuralView
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    covered: list[tuple[int, int]] = []

    def _add(start: int, end: int, normalized_iso: str, epoch_ms: int | None, precision: str) -> None:
        if any(start < other_end and end > other_start for other_start, other_end in covered):
            return
        covered.append((start, end))
        results.append(
            {
                "raw_text": source[start:end],
                "normalized_iso": normalized_iso,
                "epoch_ms": epoch_ms,
                "precision": precision,
                "evidence": _evidence_dict(source, start, end),
            }
        )

    for match in structural_view.finditer(_ISO_DATETIME_RE):
        try:
            tz = _parse_tz_offset(match.group("tz"))
            dt = datetime(
                int(match.group("y")),
                int(match.group("m")),
                int(match.group("d")),
                int(match.group("H")),
                int(match.group("M")),
                int(match.group("S") or 0),
                tzinfo=tz,
            )
        except ValueError:
            continue
        _add(match.start(), match.end(), dt.isoformat(), int(dt.timestamp() * 1000), "datetime")

    for pattern in (_DMY_DATETIME_RE, _DMONY_DATETIME_RE, _MONDY_DATETIME_RE):
        for match in structural_view.finditer(pattern):
            try:
                year = _normalize_year(match.group("y"))
                month = (
                    _MONTH_MAP[match.group("mon").casefold()]
                    if "mon" in match.match.groupdict()
                    else int(match.group("m"))
                )
                day = int(match.group("d"))
                hour = _normalize_hour(int(match.group("H")), match.group("ampm"))
                minute = int(match.group("M"))
                second = int(match.group("S") or 0)
                dt = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
            except ValueError:
                continue
            _add(match.start(), match.end(), dt.isoformat(), int(dt.timestamp() * 1000), "datetime")

    for match in structural_view.finditer(_TIME_ONLY_AT_RE):
        try:
            hour = _normalize_hour(int(match.group("H")), match.group("ampm"))
            minute = int(match.group("M"))
            second = int(match.group("S") or 0)
            if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
                continue
        except ValueError:
            continue
        _add(
            match.start("time"),
            match.end("time"),
            f"{hour:02d}:{minute:02d}:{second:02d}",
            None,
            "time_only",
        )

    for match in structural_view.finditer(_TIME_ONLY_HMS_RE):
        try:
            hour = _normalize_hour(int(match.group("H")), match.group("ampm"))
            minute = int(match.group("M"))
            second = int(match.group("S"))
            if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
                continue
        except ValueError:
            continue
        _add(
            match.start(),
            match.end(),
            f"{hour:02d}:{minute:02d}:{second:02d}",
            None,
            "time_only",
        )

    for pattern in (_DATE_ONLY_ISO_RE, _DATE_ONLY_DMY_RE, _DATE_ONLY_DMONY_RE):
        for match in structural_view.finditer(pattern):
            try:
                year = _normalize_year(match.group("y"))
                month = (
                    _MONTH_MAP[match.group("mon").casefold()]
                    if "mon" in match.match.groupdict()
                    else int(match.group("m"))
                )
                day = int(match.group("d"))
                dt = datetime(year, month, day, tzinfo=timezone.utc)
            except ValueError:
                continue
            _add(match.start(), match.end(), dt.date().isoformat(), None, "date_only")

    results.sort(key=lambda item: (item["evidence"]["start_char"], item["evidence"]["end_char"]))
    return results


def _is_sha256(value: str | None) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )
