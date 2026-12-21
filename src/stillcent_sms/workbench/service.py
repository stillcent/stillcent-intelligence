"""Workbench workflows, blind-review policy, validation, and target preview."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..analyzer import ANALYSIS_CONTRACT_V2, DeterministicSmsAnalyzer
from ..currency import CurrencyContext, ISO_MINOR_UNITS, parse_money
from ..extractor import (
    ExtractionValidationError,
    SourceSpan,
    normalize_account_reference,
    normalize_counterparty,
)
from ..labels import (
    CanonicalLabelV2,
    ExtractorCanonicalEvent,
    EventState,
    FINANCIAL_FAMILIES,
    LabelValidationError,
    OperationalClass,
    PAYMENT_RAILS,
    ReviewStatus,
    canonical_label_v2_to_dict,
    project_extractor_target,
    validate_canonical_label_v2,
)
from ..prefilter import POLICY_ID as PREFILTER_POLICY_ID, PrefilterResult, prefilter
from ..provenance import object_sha256
from ..types import CandidateKind, CurrencyProvenance, Direction, EvidenceSpan
from .native_import import NativeTraceImporter
from .source_sets import SourceSetCatalog
from .store import WorkbenchStore


PROTECTED_POOLS = frozenset({"protected_test", "later_time_holdout"})
V2_CONTRACT = "stillcent.canonical-label/2"
STANDARD_EXCLUDE_REASONS = (
    "otp_verification",
    "collect_or_mandate_request",
    "gaming_promo",
    "telecom_notice",
    "brokerage_eod_report",
    "no_financial_cue",
    "no_digits",
    "empty",
)
_STANDARD_EXCLUDE_ORDER = {
    reason: index for index, reason in enumerate(STANDARD_EXCLUDE_REASONS)
}
_PREFILTER_BUCKET_LABELS: dict[tuple[str, str], str] = {
    ("pass", "eligible"): "Eligible (passes to SLM)",
    ("exclude", "otp_verification"): "OTP / verification",
    ("exclude", "collect_or_mandate_request"): "Collect / mandate request",
    ("exclude", "gaming_promo"): "Gaming promo",
    ("exclude", "telecom_notice"): "Telecom notice",
    ("exclude", "brokerage_eod_report"): "Brokerage EOD report",
    ("exclude", "no_financial_cue"): "No financial cue",
    ("exclude", "no_digits"): "No digits",
    ("exclude", "empty"): "Empty",
}
_FALSE_EXCLUSION_ID_LIMIT = 200
RESUME_FILTERS = frozenset({
    "pool", "operational_class", "event_state", "financial_family",
    "payment_rail", "normalized_template_group", "sender_family_group",
    "sender_template_group", "time_group", "time_from", "time_to",
    "disposition", "selector_action", "review_state", "reviewer_state",
    "candidate_coverage", "disagreement", "imported_feedback", "source_set",
    "prefilter_decision", "prefilter_reason", "prefilter_false_exclusion",
})
RESUME_SORTS = frozenset({
    "timestamp", "source_id", "pool", "review_state", "operational_class",
    "payment_rail", "time_group", "sender_template_group",
})


class WorkbenchValidationError(ValueError):
    """Actionable aggregate-safe validation error."""


class WorkbenchService:
    def __init__(
        self,
        store: WorkbenchStore,
        *,
        native_trace_importer: NativeTraceImporter | None = None,
        private_root: Path | None = None,
    ) -> None:
        self.store = store
        self.native_trace_importer = native_trace_importer
        self.source_sets = (
            SourceSetCatalog(store, private_root) if private_root is not None else None
        )
        self._prefilter_lock = threading.Lock()
        self._prefilter_cache: dict[tuple[str | None, str], PrefilterResult] = {}
        self._prefilter_cache_meta: tuple[str | None, int] | None = None
        self._analyzer_cache: dict[str, DeterministicSmsAnalyzer] = {}

    def list_source_sets(self) -> list[dict[str, str | int]]:
        if self.source_sets is None:
            return []
        return [source_set.summary() for source_set in self.source_sets.list_sets()]

    def list_rows(
        self,
        *,
        reviewer_id: str,
        filters: dict[str, str | None],
        search: str | None = None,
        sort: str = "timestamp",
        descending: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if not reviewer_id:
            raise WorkbenchValidationError("reviewer_id is required")
        selected_set = filters.get("source_set")
        source_ids = None
        if selected_set:
            if not isinstance(selected_set, str) or len(selected_set) > 256:
                raise WorkbenchValidationError("source set is invalid")
            if self.source_sets is None:
                raise WorkbenchValidationError("source set is unavailable")
            try:
                source_ids = self.source_sets.get_set(selected_set).source_ids
            except KeyError as exc:
                raise WorkbenchValidationError("source set is unavailable") from exc
        filters = {key: value for key, value in filters.items() if key != "source_set"}
        prefilter_decision = filters.pop("prefilter_decision", None)
        prefilter_reason = filters.pop("prefilter_reason", None)
        prefilter_false_exclusion = filters.pop("prefilter_false_exclusion", None)
        if prefilter_decision and prefilter_decision not in {"pass", "exclude"}:
            raise WorkbenchValidationError("prefilter decision filter is invalid")
        if prefilter_reason is not None and (
            not isinstance(prefilter_reason, str) or len(prefilter_reason) > 128
        ):
            raise WorkbenchValidationError("prefilter reason filter is invalid")
        if prefilter_false_exclusion and prefilter_false_exclusion != "yes":
            raise WorkbenchValidationError("prefilter false exclusion filter is invalid")
        has_prefilter_filter = bool(
            prefilter_decision or prefilter_reason or prefilter_false_exclusion
        )
        pool = filters.get("pool")
        hidden_filters = {
            "operational_class",
            "event_state",
            "financial_family",
            "payment_rail",
            "disposition",
            "selector_action",
            "review_state",
            "candidate_coverage",
            "disagreement",
            "imported_feedback",
            "normalized_template_group",
            "sender_family_group",
            "sender_template_group",
        }
        has_hidden_filter = any(filters.get(name) for name in hidden_filters)
        if pool in PROTECTED_POOLS and has_hidden_filter:
            raise WorkbenchValidationError(
                "suggestion, group, and prior-review filters are unavailable during protected blind review"
            )
        if pool is None and has_hidden_filter:
            filters = {**filters, "exclude_protected": "true"}
        if filters.get("imported_feedback") and self.native_trace_importer is None:
            raise WorkbenchValidationError("imported feedback view is unavailable")

        revealed_ids = self.store.revealed_source_ids(reviewer_id)
        if has_prefilter_filter:
            run_id, meta_rows = self._ensure_prefilter_cache()
            matching_ids: set[str] = {
                row["source_id"]
                for row in meta_rows
                if row["pool"] not in PROTECTED_POOLS or row["source_id"] in revealed_ids
            }
            if source_ids is not None:
                matching_ids &= set(source_ids)
            if prefilter_decision:
                matching_ids = {
                    sid
                    for sid in matching_ids
                    if self._prefilter_cache[(run_id, sid)].decision == prefilter_decision
                }
            if prefilter_reason:
                matching_ids = {
                    sid
                    for sid in matching_ids
                    if self._prefilter_cache[(run_id, sid)].reason == prefilter_reason
                }
            if prefilter_false_exclusion == "yes":
                committed_by_source = self.store.committed_annotations_by_source()
                false_exclusion_ids: set[str] = set()
                for sid in matching_ids:
                    if self._prefilter_cache[(run_id, sid)].decision != "exclude":
                        continue
                    label = _select_committed_v2_label(committed_by_source.get(sid, ()))
                    if label is not None and label.get("decision") == "posted":
                        false_exclusion_ids.add(sid)
                matching_ids = false_exclusion_ids
            source_ids = tuple(sorted(matching_ids))
        else:
            run_id = self.store.corpus_run_id()

        result = self.store.list_rows(
            filters=filters,
            search=search,
            sort=sort,
            descending=descending,
            limit=limit,
            offset=offset,
            reviewer_id=reviewer_id,
            source_ids=source_ids,
        )
        for row in result["rows"]:
            if row["pool"] in PROTECTED_POOLS and row["source_id"] not in revealed_ids:
                for name in hidden_filters:
                    row[name] = None
                row["blind_locked"] = True
                row["prefilter_decision"] = None
                row["prefilter_reason"] = None
            else:
                pf = self._get_prefilter(row["source_id"], row["body"], run_id=run_id)
                row["blind_locked"] = False
                row["prefilter_decision"] = pf.decision
                row["prefilter_reason"] = pf.reason
        return result

    def save_resume(
        self,
        *,
        reviewer_id: str,
        source_id: str,
        offset: int,
        filters: dict[str, str | None],
        search: str = "",
        sort: str = "timestamp",
        descending: bool = False,
    ) -> dict[str, Any]:
        if not reviewer_id or len(reviewer_id) > 128:
            raise WorkbenchValidationError("reviewer_id is invalid")
        if self.store.get_record(source_id) is None:
            raise WorkbenchValidationError("source row does not exist")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise WorkbenchValidationError("resume offset is invalid")
        if not isinstance(filters, dict) or any(
            key not in RESUME_FILTERS or (
                value is not None and (not isinstance(value, str) or len(value) > 256)
            )
            for key, value in filters.items()
        ):
            raise WorkbenchValidationError("resume filters are invalid")
        if not isinstance(search, str) or len(search) > 256:
            raise WorkbenchValidationError("resume search is invalid")
        if sort not in RESUME_SORTS or not isinstance(descending, bool):
            raise WorkbenchValidationError("resume sort is invalid")
        self.list_rows(
            reviewer_id=reviewer_id, filters=filters, search=search,
            sort=sort, descending=descending, limit=1, offset=0,
        )
        state = {
            "source_id": source_id, "offset": offset, "filters": filters,
            "search": search, "sort": sort, "descending": descending,
        }
        self.store.save_resume(reviewer_id, state)
        return state

    def load_resume(self, reviewer_id: str) -> dict[str, Any] | None:
        if not reviewer_id or len(reviewer_id) > 128:
            raise WorkbenchValidationError("reviewer_id is invalid")
        return self.store.load_resume(reviewer_id)

    def view_row(self, source_id: str, reviewer_id: str) -> dict[str, Any]:
        record = self.store.get_record(source_id)
        if record is None:
            raise WorkbenchValidationError("source row does not exist")
        latest = self.store.latest_annotation(source_id, reviewer_id)
        may_reveal = record["pool"] not in PROTECTED_POOLS or self._may_reveal(
            source_id, reviewer_id
        )
        result = {
            "source_id": source_id,
            "source": record["source"],
            "source_metadata": record["source_metadata"],
            "pool": record["pool"],
            "review_state": (
                (latest["status"] if latest is not None else "unreviewed")
                if not may_reveal
                else record["review_state"]
            ),
            "latest_annotation": latest,
            "annotation_history": self.store.annotation_history(source_id, reviewer_id),
            "blind_locked": not may_reveal,
            "can_reveal": (
                record["pool"] in PROTECTED_POOLS
                and self.store.has_initial_submission(source_id, reviewer_id)
                and not self.store.is_revealed(source_id, reviewer_id)
            ),
        }
        if may_reveal:
            body = record["source"]["body"]
            pf = self._get_prefilter(source_id, body)
            native_traces = (
                self.native_trace_importer.records_for_source(source_id)
                if self.native_trace_importer is not None
                else []
            )
            result.update(
                {
                    "prefilter": {
                        "policy_id": PREFILTER_POLICY_ID,
                        "decision": pf.decision,
                        "reason": pf.reason,
                    },
                    "live_suggestions": self._build_live_suggestions(source_id, record),
                    "analysis": record["analysis"],
                    "weak_facets": record["weak_facets"],
                    "grouping": record["grouping"],
                    "processing_trace": record.get("processing_trace"),
                    "latest_weak_correction": self.store.latest_weak_correction(source_id),
                    "candidate_coverage": _candidate_coverage(record["analysis"]),
                    "native_traces": native_traces,
                    "native_suggestions": _native_evidence_suggestions(
                        native_traces, body
                    ),
                }
            )
        else:
            result.update({"prefilter": None, "live_suggestions": None})
        return result

    def segregation(self, reviewer_id: str) -> dict[str, Any]:
        if not reviewer_id:
            raise WorkbenchValidationError("reviewer_id is required")
        run_id, meta_rows = self._ensure_prefilter_cache()
        revealed_ids = self.store.revealed_source_ids(reviewer_id)
        committed_by_source = self.store.committed_annotations_by_source()

        total_rows = len(meta_rows)
        blind_pools = {"protected_test": 0, "later_time_holdout": 0}
        blind_locked_total = 0
        non_blind_total = 0
        annotated_total = 0

        bucket_map: dict[tuple[str, str], dict[str, Any]] = {
            ("pass", "eligible"): _empty_bucket("pass", "eligible"),
            **{
                ("exclude", reason): _empty_bucket("exclude", reason)
                for reason in STANDARD_EXCLUDE_REASONS
            },
        }

        annotated_non_blind_total = 0
        annotated_posted_total = 0
        annotated_none_total = 0
        annotated_abstain_total = 0
        false_exclusions = 0
        false_exclusion_source_ids: list[str] = []
        avoided_calls = 0
        passed_non_transactions = 0
        passed_transactions = 0

        evaluated_posted_count = 0
        field_stats = {
            "amount": {"exact_span_hits": 0, "value_hits": 0, "total": 0},
            "direction": {"exact_span_hits": 0, "value_hits": 0, "total": 0},
            "account": {"exact_span_hits": 0, "value_hits": 0, "total": 0},
            "counterparty": {"exact_span_hits": 0, "value_hits": 0, "total": 0},
        }

        for row in meta_rows:
            sid = row["source_id"]
            pool = row["pool"]
            review_state = row["review_state"]
            if pool in blind_pools:
                blind_pools[pool] += 1
            if review_state in {"submitted", "adjudicated"}:
                annotated_total += 1
            if pool in PROTECTED_POOLS and sid not in revealed_ids:
                blind_locked_total += 1
                continue

            non_blind_total += 1
            pf = self._prefilter_cache[(run_id, sid)]
            key = (pf.decision, pf.reason)
            bucket = bucket_map.get(key)
            if bucket is None:
                bucket = _empty_bucket(pf.decision, pf.reason)
                bucket_map[key] = bucket
            bucket["count"] += 1
            if review_state in {"submitted", "adjudicated"}:
                bucket["reviewed_count"] += 1

            entries = committed_by_source.get(sid)
            if not entries:
                continue
            label = _select_committed_v2_label(entries)
            if label is None:
                continue

            decision = label.get("decision")
            annotated_non_blind_total += 1
            if decision == "posted":
                bucket["submitted_posted"] += 1
                annotated_posted_total += 1
                if pf.decision == "exclude":
                    false_exclusions += 1
                    if len(false_exclusion_source_ids) < _FALSE_EXCLUSION_ID_LIMIT:
                        false_exclusion_source_ids.append(sid)
                else:
                    passed_transactions += 1
                evaluated_posted_count += 1
                self._score_analyzer_on_posted_row(
                    source_id=sid,
                    body=str(entries[0]["body"]),
                    is_outgoing=entries[0]["is_outgoing"],
                    primary_currency=entries[0]["primary_currency"],
                    event=label.get("event") or {},
                    field_stats=field_stats,
                )
            elif decision == "none":
                bucket["submitted_none"] += 1
                annotated_none_total += 1
                if pf.decision == "exclude":
                    avoided_calls += 1
                else:
                    passed_non_transactions += 1
            elif decision == "abstain":
                bucket["submitted_abstain"] += 1
                annotated_abstain_total += 1

        buckets = sorted(
            bucket_map.values(),
            key=lambda item: (
                0
                if (item["decision"], item["reason"]) == ("pass", "eligible")
                else (1 if item["decision"] == "pass" else 2),
                -item["count"],
                _STANDARD_EXCLUDE_ORDER.get(item["reason"], 999),
                item["reason"],
            ),
        )
        for item in buckets:
            item["pct"] = (
                round((item["count"] / non_blind_total) * 100.0, 1)
                if non_blind_total > 0
                else 0.0
            )

        return {
            "policy_id": PREFILTER_POLICY_ID,
            "analysis_contract": ANALYSIS_CONTRACT_V2,
            "total_rows": total_rows,
            "non_blind_total": non_blind_total,
            "blind_locked_total": blind_locked_total,
            "blind_pools": blind_pools,
            "annotated_total": annotated_total,
            "buckets": buckets,
            "pipeline_health": {
                "annotated_non_blind_total": annotated_non_blind_total,
                "annotated_posted_total": annotated_posted_total,
                "annotated_none_total": annotated_none_total,
                "annotated_abstain_total": annotated_abstain_total,
                "prefilter": {
                    "false_exclusions": false_exclusions,
                    "false_exclusion_source_ids": false_exclusion_source_ids,
                    "avoided_calls": avoided_calls,
                    "passed_non_transactions": passed_non_transactions,
                    "passed_transactions": passed_transactions,
                },
                "analyzer": {
                    "evaluated_posted_count": evaluated_posted_count,
                    "fields": field_stats,
                },
            },
        }

    def save_draft(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        self._require_record_and_reviewer(source_id, reviewer_id)
        if not isinstance(payload, dict):
            raise WorkbenchValidationError("draft payload must be an object")
        _validate_payload_contract(payload)
        return self.store.append_annotation_revision(
            source_id=source_id,
            reviewer_id=reviewer_id,
            expected_revision=expected_revision,
            status="draft",
            payload=payload,
            canonical_label=None,
            created_at_epoch_ms=_now_ms(),
        )

    def submit(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        payload: dict[str, Any],
        adjudicated: bool = False,
    ) -> dict[str, Any]:
        try:
            return self._submit_impl(
                source_id=source_id,
                reviewer_id=reviewer_id,
                expected_revision=expected_revision,
                payload=payload,
                adjudicated=adjudicated,
            )
        except WorkbenchValidationError:
            self.store.record_validation_failure()
            raise

    def _submit_impl(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        payload: dict[str, Any],
        adjudicated: bool = False,
    ) -> dict[str, Any]:
        record = self._require_record_and_reviewer(source_id, reviewer_id)
        if not isinstance(payload, dict):
            raise WorkbenchValidationError("annotation payload must be an object")
        _validate_payload_contract(payload)
        revision = expected_revision + 1
        status = ReviewStatus.ADJUDICATED if adjudicated else ReviewStatus.SUBMITTED
        stored_payload = payload
        if adjudicated:
            disagreement = self.disagreements(source_id, reviewer_id)
            if not disagreement["has_disagreement"]:
                raise WorkbenchValidationError(
                    "adjudication requires at least two disagreeing submitted labels"
                )
            stored_payload = {
                **payload,
                "adjudication_of": [
                    item["revision_hash"] for item in disagreement["annotations"]
                ],
            }
        label = _build_label_v2(
            source_id=source_id,
            reviewer_id=reviewer_id,
            revision=revision,
            status=status,
            payload=payload,
            source=record["source"]["body"],
        )
        canonical = canonical_label_v2_to_dict(label)
        return self.store.append_annotation_revision(
            source_id=source_id,
            reviewer_id=reviewer_id,
            expected_revision=expected_revision,
            status=status.value,
            payload=stored_payload,
            canonical_label=canonical,
            created_at_epoch_ms=label.created_at_epoch_ms,
        )

    def reveal(self, source_id: str, reviewer_id: str) -> dict[str, Any]:
        self._require_record_and_reviewer(source_id, reviewer_id)
        self.store.reveal(source_id, reviewer_id, _now_ms())
        return self.view_row(source_id, reviewer_id)

    def correct_weak_facets(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        facets: dict[str, Any],
    ) -> dict[str, Any]:
        record = self._require_record_and_reviewer(source_id, reviewer_id)
        if record["pool"] in PROTECTED_POOLS and not self._may_reveal(
            source_id, reviewer_id
        ):
            raise WorkbenchValidationError(
                "weak segregation cannot be corrected before protected review is revealed"
            )
        _validate_weak_correction(facets)
        return self.store.append_weak_correction(
            source_id=source_id,
            reviewer_id=reviewer_id,
            expected_revision=expected_revision,
            facets=facets,
            created_at_epoch_ms=_now_ms(),
        )

    def target_preview(self, source_id: str, reviewer_id: str) -> dict[str, Any]:
        record = self._require_record_and_reviewer(source_id, reviewer_id)
        if record["pool"] in PROTECTED_POOLS and not self._may_reveal(
            source_id, reviewer_id
        ):
            raise WorkbenchValidationError(
                "selector target preview remains hidden until protected review is revealed"
            )
        latest = self.store.latest_annotation(source_id, reviewer_id)
        if latest is None or latest["canonical_label"] is None:
            return {
                "convertible": False,
                "reason_code": "projection_submitted_canonical_label_missing",
            }
        canonical = latest["canonical_label"]
        source = record["source"]["body"]
        if canonical.get("contract") == V2_CONTRACT:
            try:
                label_v2 = _label_v2_from_dict(canonical, source)
                target = project_extractor_target(label_v2, source)
            except (LabelValidationError, WorkbenchValidationError) as exc:
                reason = exc.reason_code if isinstance(exc, LabelValidationError) else str(exc)
                return {"convertible": False, "reason_code": reason}
            return {
                "convertible": True,
                "target": target,
                "target_contract": "stillcent.alert-extractor/2",
            }
        return {
            "convertible": False,
            "reason_code": "historical_selector_contract_retired",
        }

    def disagreements(self, source_id: str, reviewer_id: str) -> dict[str, Any]:
        record = self._require_record_and_reviewer(source_id, reviewer_id)
        if record["pool"] in PROTECTED_POOLS and not self._may_reveal(
            source_id, reviewer_id
        ):
            raise WorkbenchValidationError(
                "disagreement details remain hidden until protected review is revealed"
            )
        annotations = self.store.submitted_annotations(source_id)
        semantic_labels = {
            object_sha256(_semantic_label(item["canonical_label"]))
            for item in annotations
            if item["canonical_label"] is not None
        }
        return {
            "source_id": source_id,
            "has_disagreement": len(semantic_labels) > 1,
            "review_count": len(annotations),
            "annotations": annotations,
        }

    def _may_reveal(self, source_id: str, reviewer_id: str) -> bool:
        return self.store.is_revealed(source_id, reviewer_id)

    def _require_record_and_reviewer(
        self, source_id: str, reviewer_id: str
    ) -> dict[str, Any]:
        if not reviewer_id:
            raise WorkbenchValidationError("reviewer_id is required")
        record = self.store.get_record(source_id)
        if record is None:
            raise WorkbenchValidationError("source row does not exist")
        return record

    def _ensure_prefilter_cache(self) -> tuple[str | None, list[dict[str, Any]]]:
        with self._prefilter_lock:
            run_id = self.store.corpus_run_id()
            row_count = self.store.corpus_row_count()
            if self._prefilter_cache_meta == (run_id, row_count):
                meta_rows = self.store.list_segregation_metadata()
                if all((run_id, row["source_id"]) in self._prefilter_cache for row in meta_rows):
                    return run_id, meta_rows
            rows_with_body = self.store.list_corpus_bodies()
            self._prefilter_cache = {
                key: value
                for key, value in self._prefilter_cache.items()
                if key[0] == run_id
            }
            for row in rows_with_body:
                self._prefilter_cache[(run_id, row["source_id"])] = prefilter(row["body"])
            self._prefilter_cache_meta = (run_id, len(rows_with_body))
            meta_rows = [
                {
                    "source_id": row["source_id"],
                    "pool": row["pool"],
                    "review_state": row["review_state"],
                }
                for row in rows_with_body
            ]
            return run_id, meta_rows

    def _get_prefilter(
        self,
        source_id: str,
        body: str,
        *,
        run_id: str | None = None,
    ) -> PrefilterResult:
        resolved_run_id = run_id if run_id is not None else self.store.corpus_run_id()
        key = (resolved_run_id, source_id)
        with self._prefilter_lock:
            cached = self._prefilter_cache.get(key)
            if cached is not None:
                return cached
        computed = prefilter(body)
        with self._prefilter_lock:
            self._prefilter_cache[key] = computed
        return computed

    def _get_analyzer(self, primary_currency: str | None) -> DeterministicSmsAnalyzer:
        code = str(primary_currency or "INR").upper()
        if code not in ISO_MINOR_UNITS:
            code = "INR"
        analyzer = self._analyzer_cache.get(code)
        if analyzer is None:
            analyzer = DeterministicSmsAnalyzer(
                CurrencyContext(code, ("core-en", "india")),
                analysis_contract=ANALYSIS_CONTRACT_V2,
            )
            self._analyzer_cache[code] = analyzer
        return analyzer

    def _analyze_live(
        self,
        source_id: str,
        body: str,
        *,
        is_outgoing: bool | None,
        primary_currency: str | None,
    ):
        analyzer = self._get_analyzer(primary_currency)
        return analyzer.analyze(
            body,
            operation_id=source_id,
            is_outgoing=is_outgoing,
            operation_config_hash=analyzer.currency_context.config_hash,
        )

    def _build_live_suggestions(self, source_id: str, record: dict[str, Any]) -> dict[str, Any]:
        body = record["source"]["body"]
        metadata = record.get("source_metadata") or {}
        stored_analysis = record.get("analysis") or {}
        analysis = self._analyze_live(
            source_id,
            body,
            is_outgoing=metadata.get("is_outgoing"),
            primary_currency=stored_analysis.get("primary_currency") or "INR",
        )
        amount_items: list[dict[str, Any]] = []
        direction_items: list[dict[str, Any]] = []
        account_items: list[dict[str, Any]] = []
        counterparty_items: list[dict[str, Any]] = []

        for candidate in analysis.candidates:
            if candidate.explicit_absence or candidate.evidence is None or not candidate.evidence.text:
                continue
            try:
                span = SourceSpan.from_source(
                    body, candidate.evidence.start_char, candidate.evidence.end_char
                )
            except ExtractionValidationError:
                continue
            if candidate.kind == CandidateKind.AMOUNT:
                minor_units = int(candidate.value["minor_units"])
                currency = str(candidate.value["currency"])
                amount_items.append(
                    {
                        "text": span.text,
                        "start_scalar": span.start_scalar,
                        "end_scalar": span.end_scalar,
                        "amount_value": _format_amount_value(minor_units, currency),
                        "currency": currency,
                        "currency_source": str(candidate.value.get("currency_provenance") or ""),
                        "minor_units": minor_units,
                    }
                )
            elif candidate.kind == CandidateKind.DIRECTION:
                direction_items.append(
                    {
                        "text": span.text,
                        "start_scalar": span.start_scalar,
                        "end_scalar": span.end_scalar,
                        "direction": str(candidate.value["direction"]),
                    }
                )
            elif candidate.kind == CandidateKind.ACCOUNT:
                raw_identifier = str(candidate.value.get("identifier") or "")
                account_ref = (
                    normalize_account_reference(span.text)
                    or normalize_account_reference(raw_identifier)
                    or raw_identifier
                    or span.text
                )
                account_items.append(
                    {
                        "text": span.text,
                        "start_scalar": span.start_scalar,
                        "end_scalar": span.end_scalar,
                        "account_reference": account_ref,
                        "kind": str(candidate.value.get("account_type") or ""),
                    }
                )
            elif candidate.kind == CandidateKind.COUNTERPARTY:
                counterparty_items.append(
                    {
                        "text": span.text,
                        "start_scalar": span.start_scalar,
                        "end_scalar": span.end_scalar,
                        "counterparty": str(candidate.value.get("surface") or span.text),
                    }
                )

        return {
            "analysis_contract": ANALYSIS_CONTRACT_V2,
            "amount": amount_items,
            "direction": direction_items,
            "account": account_items,
            "counterparty": counterparty_items,
        }

    def _score_analyzer_on_posted_row(
        self,
        *,
        source_id: str,
        body: str,
        is_outgoing: bool | None,
        primary_currency: str | None,
        event: dict[str, Any],
        field_stats: dict[str, dict[str, int]],
    ) -> None:
        analysis = self._analyze_live(
            source_id,
            body,
            is_outgoing=is_outgoing,
            primary_currency=primary_currency or "INR",
        )
        candidates = [
            cand
            for cand in analysis.candidates
            if not cand.explicit_absence and cand.evidence is not None and cand.evidence.text
        ]

        field_stats["amount"]["total"] += 1
        gold_amt_span = event.get("amount_span") or {}
        gold_currency = str(event.get("currency") or "").upper()
        gold_minor = _gold_minor_units(str(event.get("amount_value") or ""), gold_currency)
        amt_cands = [cand for cand in candidates if cand.kind == CandidateKind.AMOUNT]
        if any(
            cand.evidence.start_char == gold_amt_span.get("start_scalar")
            and cand.evidence.end_char == gold_amt_span.get("end_scalar")
            for cand in amt_cands
        ):
            field_stats["amount"]["exact_span_hits"] += 1
        if gold_minor is not None and any(
            cand.value.get("minor_units") == gold_minor
            and cand.value.get("currency") == gold_currency
            for cand in amt_cands
        ):
            field_stats["amount"]["value_hits"] += 1

        field_stats["direction"]["total"] += 1
        gold_dir_span = event.get("direction_span") or {}
        gold_dir = str(event.get("direction") or "")
        dir_cands = [cand for cand in candidates if cand.kind == CandidateKind.DIRECTION]
        if any(
            cand.evidence.start_char == gold_dir_span.get("start_scalar")
            and cand.evidence.end_char == gold_dir_span.get("end_scalar")
            for cand in dir_cands
        ):
            field_stats["direction"]["exact_span_hits"] += 1
        if any(cand.value.get("direction") == gold_dir for cand in dir_cands):
            field_stats["direction"]["value_hits"] += 1

        field_stats["account"]["total"] += 1
        gold_acct_span = event.get("account_span") or {}
        gold_acct = normalize_account_reference(str(event.get("account_reference") or ""))
        acct_cands = [cand for cand in candidates if cand.kind == CandidateKind.ACCOUNT]
        if any(
            cand.evidence.start_char == gold_acct_span.get("start_scalar")
            and cand.evidence.end_char == gold_acct_span.get("end_scalar")
            for cand in acct_cands
        ):
            field_stats["account"]["exact_span_hits"] += 1
        if gold_acct and any(
            normalize_account_reference(cand.evidence.text) == gold_acct
            or normalize_account_reference(str(cand.value.get("identifier") or "")) == gold_acct
            for cand in acct_cands
        ):
            field_stats["account"]["value_hits"] += 1

        gold_cp = event.get("counterparty")
        if gold_cp is not None:
            field_stats["counterparty"]["total"] += 1
            gold_cp_span = event.get("counterparty_span")
            gold_cp_norm = normalize_counterparty(str(gold_cp))
            cp_cands = [cand for cand in candidates if cand.kind == CandidateKind.COUNTERPARTY]
            if gold_cp_span is not None and any(
                cand.evidence.start_char == gold_cp_span.get("start_scalar")
                and cand.evidence.end_char == gold_cp_span.get("end_scalar")
                for cand in cp_cands
            ):
                field_stats["counterparty"]["exact_span_hits"] += 1
            if gold_cp_norm and any(
                normalize_counterparty(str(cand.value.get("surface") or cand.evidence.text))
                == gold_cp_norm
                for cand in cp_cands
            ):
                field_stats["counterparty"]["value_hits"] += 1


def _empty_bucket(decision: str, reason: str) -> dict[str, Any]:
    label = _PREFILTER_BUCKET_LABELS.get(
        (decision, reason),
        reason.replace("_", " ").capitalize(),
    )
    return {
        "decision": decision,
        "reason": reason,
        "label": label,
        "count": 0,
        "pct": 0.0,
        "reviewed_count": 0,
        "submitted_posted": 0,
        "submitted_none": 0,
        "submitted_abstain": 0,
    }


def _select_committed_v2_label(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not entries:
        return None
    adjudicated = [item for item in entries if item.get("status") == "adjudicated"]
    if adjudicated:
        selected = max(
            adjudicated,
            key=lambda item: (int(item.get("revision", 0)), int(item.get("created_at_epoch_ms", 0))),
        )
    else:
        submitted = [item for item in entries if item.get("status") == "submitted"]
        if not submitted:
            return None
        if len(submitted) == 1:
            selected = submitted[0]
        else:
            semantic_hashes = {
                object_sha256(_semantic_label(item["canonical_label"]))
                for item in submitted
                if item.get("canonical_label") is not None
            }
            if len(semantic_hashes) != 1:
                return None
            selected = max(
                submitted,
                key=lambda item: (int(item.get("revision", 0)), int(item.get("created_at_epoch_ms", 0))),
            )
    label = selected.get("canonical_label")
    if not isinstance(label, dict) or label.get("contract") != V2_CONTRACT:
        return None
    return label


def _format_amount_value(minor_units: int, currency: str) -> str:
    scale = ISO_MINOR_UNITS.get(currency, 2)
    if scale <= 0:
        return str(minor_units)
    whole, frac = divmod(minor_units, 10**scale)
    if frac == 0:
        return str(whole)
    frac_str = f"{frac:0{scale}d}".rstrip("0")
    return f"{whole}.{frac_str}"


def _gold_minor_units(amount_value: str, currency: str) -> int | None:
    if not amount_value or currency not in ISO_MINOR_UNITS:
        return None
    try:
        return parse_money(
            amount_value,
            currency=currency,
            provenance=CurrencyProvenance.EXPLICIT_CODE,
        ).minor_units
    except ValueError:
        return None



def _validate_payload_contract(payload: dict[str, Any]) -> str:
    contract = payload.get("contract")
    if contract != V2_CONTRACT:
        raise WorkbenchValidationError("annotation contract is unsupported")
    return contract


def _source_span(value: Any, source: str) -> SourceSpan:
    try:
        return SourceSpan.from_payload(value, source, strict_coordinates=True)
    except ValueError as exc:
        raise WorkbenchValidationError("annotation source span is invalid") from exc


def _build_v2_event(value: Any, source: str) -> ExtractorCanonicalEvent:
    if not isinstance(value, dict):
        raise WorkbenchValidationError("posted annotation requires one event")
    required = {
        "amount_value", "currency", "amount_span", "direction", "direction_span",
        "account_reference", "account_span", "existing_account_id",
        "counterparty", "counterparty_span",
    }
    if set(value) != required:
        raise WorkbenchValidationError("posted event fields are incomplete or unsupported")
    try:
        return ExtractorCanonicalEvent(
            amount_value=value["amount_value"],
            currency=value["currency"],
            amount_span=_source_span(value["amount_span"], source),
            direction=Direction(value["direction"]),
            direction_span=_source_span(value["direction_span"], source),
            account_reference=value["account_reference"],
            account_span=_source_span(value["account_span"], source),
            existing_account_id=value["existing_account_id"],
            counterparty=value["counterparty"],
            counterparty_span=(
                _source_span(value["counterparty_span"], source)
                if value["counterparty_span"] is not None else None
            ),
        )
    except WorkbenchValidationError:
        raise
    except (TypeError, ValueError) as exc:
        raise WorkbenchValidationError("posted event value is invalid") from exc


def _build_label_v2(
    *,
    source_id: str,
    reviewer_id: str,
    revision: int,
    status: ReviewStatus,
    payload: dict[str, Any],
    source: str,
) -> CanonicalLabelV2:
    if payload.get("contract") != V2_CONTRACT:
        raise WorkbenchValidationError("v2 annotation contract must be explicit")
    try:
        decision = payload["decision"]
        operational = OperationalClass(payload["operational_class"])
        event_state = EventState(payload["event_state"])
        uncertain = payload["uncertain"]
        notes = payload.get("notes", "")
        event_value = payload.get("event")
        event = _build_v2_event(event_value, source) if decision == "posted" else None
        if decision != "posted" and event_value is not None:
            raise WorkbenchValidationError("non-posted annotation cannot contain an event")
    except WorkbenchValidationError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkbenchValidationError("annotation payload has invalid or missing fields") from exc
    if not isinstance(uncertain, bool) or not isinstance(notes, str):
        raise WorkbenchValidationError("annotation uncertainty or notes are invalid")
    try:
        label = CanonicalLabelV2(
            label_id="lbl_" + object_sha256({
                "source_id": source_id, "reviewer_id": reviewer_id,
                "revision": revision, "payload": payload,
            })[:24],
            source_id=source_id,
            revision=revision,
            status=status,
            decision=decision,
            operational_class=operational,
            event_state=event_state,
            financial_family=payload.get("financial_family"),
            payment_rail=payload.get("payment_rail"),
            event=event,
            uncertain=uncertain,
            notes=notes,
            reviewer_id=reviewer_id,
            created_at_epoch_ms=_now_ms(),
            supersedes_revision=revision - 1 if revision > 1 else None,
        )
        validate_canonical_label_v2(label, source)
    except LabelValidationError as exc:
        raise WorkbenchValidationError(exc.reason_code) from exc
    return label


def _label_v2_from_dict(value: dict[str, Any], source: str) -> CanonicalLabelV2:
    event = value.get("event")
    label = CanonicalLabelV2(
        label_id=value["label_id"],
        source_id=value["source_id"],
        revision=value["revision"],
        status=ReviewStatus(value["status"]),
        decision=value["decision"],
        operational_class=OperationalClass(value["operational_class"]),
        event_state=EventState(value["event_state"]),
        financial_family=value.get("financial_family"),
        payment_rail=value.get("payment_rail"),
        event=_build_v2_event(event, source) if event is not None else None,
        uncertain=value["uncertain"],
        notes=value["notes"],
        reviewer_id=value["reviewer_id"],
        created_at_epoch_ms=value["created_at_epoch_ms"],
        supersedes_revision=value.get("supersedes_revision"),
    )
    validate_canonical_label_v2(label, source)
    return label


def _validate_weak_correction(facets: dict[str, Any]) -> None:
    try:
        OperationalClass(facets["operational_class"])
        EventState(facets["event_state"])
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkbenchValidationError("weak correction taxonomy axes are invalid") from exc
    family = facets.get("financial_family")
    rail = facets.get("payment_rail")
    if family is not None and family not in FINANCIAL_FAMILIES:
        raise WorkbenchValidationError("weak correction financial family is invalid")
    if rail is not None and rail not in PAYMENT_RAILS:
        raise WorkbenchValidationError("weak correction payment rail is invalid")
    if not isinstance(facets.get("reason"), str) or not facets["reason"].strip():
        raise WorkbenchValidationError("weak correction requires a reason")


def _now_ms() -> int:
    return int(time.time() * 1000)


SEMANTIC_METADATA = frozenset({
    "label_id", "source_id", "reviewer_id", "revision", "status",
    "created_at_epoch_ms", "supersedes_revision", "notes",
})


def _semantic_label(label: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in label.items() if key not in SEMANTIC_METADATA}


def _native_evidence_suggestions(
    traces: list[dict[str, Any]], source: str
) -> list[dict[str, Any]]:
    """Show only source-grounded native corrections as advisory span suggestions."""

    suggestions: list[dict[str, Any]] = []
    for trace in traces:
        try:
            record = json.loads(trace["record_json"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(record, dict) or not isinstance(record.get("native_feedback"), list):
            continue
        for feedback in record["native_feedback"]:
            if not isinstance(feedback, dict):
                continue
            contract = feedback.get("contract")
            if contract == "stillcent.user-feedback/3" and isinstance(
                feedback.get("field_revisions"), list
            ):
                for revision in feedback["field_revisions"]:
                    if not isinstance(revision, dict):
                        continue
                    field = revision.get("field")
                    span = revision.get("span")
                    if field not in {"amount", "direction", "account", "counterparty"} or not isinstance(
                        span, dict
                    ):
                        continue
                    try:
                        expected_span = SourceSpan.from_source(
                            source, span.get("start_scalar"), span.get("end_scalar")  # type: ignore[arg-type]
                        )
                    except (TypeError, ValueError):
                        continue
                    if span != expected_span.to_dict() or not expected_span.text:
                        continue
                    suggestions.append({
                        "provenance_class": "native_feedback_correction",
                        "source_platform": trace["source_platform"],
                        "field": field,
                        "classification": revision.get("provenance"),
                        "evidence": expected_span.to_dict(),
                    })
                    if len(suggestions) >= 200:
                        return suggestions
                continue
            if (
                contract != "stillcent.user-feedback/2"
                or not isinstance(feedback.get("field_corrections"), list)
            ):
                continue
            for correction in feedback["field_corrections"]:
                if not isinstance(correction, dict):
                    continue
                field = correction.get("field")
                evidence = correction.get("evidence")
                if (
                    field not in {"amount", "direction", "account", "counterparty"}
                    or correction.get("classification")
                    == "supplied_manual_ungrounded_value"
                    or not isinstance(evidence, dict)
                ):
                    continue
                if any(
                    isinstance(evidence.get(key), bool)
                    or not isinstance(evidence.get(key), int)
                    for key in ("start_char", "end_char")
                ):
                    continue
                try:
                    expected = EvidenceSpan.from_source(
                        source, evidence["start_char"], evidence["end_char"]
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if evidence != asdict(expected) or not expected.text:
                    continue
                suggestions.append({
                    "provenance_class": "native_feedback_correction",
                    "source_platform": trace["source_platform"],
                    "field": field,
                    "classification": correction.get("classification"),
                    "evidence": asdict(expected),
                })
                if len(suggestions) >= 200:
                    return suggestions
    return suggestions


def _candidate_coverage(analysis: dict[str, Any]) -> dict[str, Any]:
    counts = {kind: 0 for kind in ("amount", "direction", "account", "counterparty")}
    amount_clauses: set[str] = set()
    direction_clauses: set[str] = set()
    for candidate in analysis.get("candidates", []):
        kind = candidate.get("kind")
        if kind in counts and not candidate.get("explicit_absence"):
            counts[kind] += 1
        clause = candidate.get("clause_id")
        if candidate.get("explicit_absence"):
            continue
        if kind == "amount" and clause:
            amount_clauses.add(clause)
        elif kind == "direction" and clause:
            direction_clauses.add(clause)
    return {
        "field_candidate_counts": counts,
        "complete_core_clause_count": len(amount_clauses & direction_clauses),
    }
