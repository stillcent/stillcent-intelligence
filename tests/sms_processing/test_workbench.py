"""Synthetic-only workbench workflow, safety, recovery, and export tests."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from stillcent_sms.analyzer import DeterministicSmsAnalyzer
from stillcent_sms.corpus.grouping import build_grouping
from stillcent_sms.currency import CurrencyContext
from stillcent_sms.extractor import SourceSpan
from stillcent_sms.provenance import PrivateArtifactError, file_sha256
from stillcent_sms.workbench.service import WorkbenchService, WorkbenchValidationError
from stillcent_sms.workbench.store import WorkbenchConflict, WorkbenchStore


def _manifest_record(
    *, pool: str = "protected_test", source_id: str | None = None,
) -> dict:
    source_id = source_id or "src_" + "a" * 32
    source = "INR 42.50 was credited to account **7788 from FRIEND."
    analysis = DeterministicSmsAnalyzer(CurrencyContext("INR", ("core-en", "india"))).analyze(
        source, operation_id=source_id, is_outgoing=False
    )
    grouping = build_grouping(b"synthetic-key" * 3, source, "SYNTH-BANK", "2024-01-01T00:00:00Z")
    return {
        "contract": "stillcent.corpus-record/1",
        "source_id": source_id,
        "source": {"body": source, "sender": "SYNTH-BANK"},
        "source_metadata": {
            "source_record_id": "synthetic-1",
            "source_row_index": 0,
            "timestamp": "2024-01-01T00:00:00Z",
            "service": "SMS",
            "is_outgoing": False,
        },
        "analysis": analysis.to_dict(),
        "weak_facets": {
            "disposition": "invoke",
            "selector_action": "run_normal",
            "operational_class": "posted_candidate",
            "event_state": "posted",
            "financial_family": "bank_transfer",
            "payment_rail": "bank_internal",
            "confidence": "medium",
            "reason_codes": ["amount_and_direction_present"],
        },
        "grouping": asdict(grouping),
        "pool": pool,
        "review_state": "unreviewed",
        "provenance": {"corpus_run_id": "synthetic-run"},
    }


def _store(tmp_path: Path, *, pool: str = "protected_test") -> tuple[WorkbenchStore, dict]:
    record = _manifest_record(pool=pool)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    store = WorkbenchStore(tmp_path / "private" / "workbench.sqlite3")
    assert store.import_manifest(manifest, corpus_run_id="synthetic-run") == 1
    return store, record


def test_protected_review_is_blind_until_submission_and_explicit_reveal(tmp_path: Path) -> None:
    store, record = _store(tmp_path)
    service = WorkbenchService(store)
    source_id = record["source_id"]

    blind = service.view_row(source_id, "reviewer-one")
    assert blind["blind_locked"] is True
    assert "analysis" not in blind
    listed = service.list_rows(reviewer_id="reviewer-one", filters={})
    assert listed["rows"][0]["operational_class"] is None

    with pytest.raises(WorkbenchConflict, match="blind review must be submitted"):
        service.reveal(source_id, "reviewer-one")
    with pytest.raises(WorkbenchValidationError, match="disagreement details remain hidden"):
        service.disagreements(source_id, "reviewer-one")

    draft = service.save_draft(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload={"contract": "stillcent.canonical-label/2", "decision": "posted"},
    )
    assert draft["revision"] == 1
    submitted = service.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=1,
        payload=_posted_v2_payload(record),
    )
    assert submitted["revision"] == 2
    assert service.view_row(source_id, "reviewer-one")["blind_locked"] is True
    with pytest.raises(WorkbenchValidationError, match="preview remains hidden"):
        service.target_preview(source_id, "reviewer-one")
    with pytest.raises(WorkbenchValidationError, match="cannot be corrected"):
        service.correct_weak_facets(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=0,
            facets={
                "operational_class": "ambiguous",
                "event_state": "unknown",
                "financial_family": "unknown",
                "payment_rail": "unknown",
                "reason": "synthetic blind correction",
            },
        )

    revealed = service.reveal(source_id, "reviewer-one")
    assert revealed["blind_locked"] is False
    assert revealed["analysis"]["analysis_id"] == record["analysis"]["analysis_id"]
    preview = service.target_preview(source_id, "reviewer-one")
    assert preview["convertible"] is True
    assert preview["target_contract"] == "stillcent.alert-extractor/2"


def test_revision_conflicts_and_invalid_submissions_never_downgrade_to_negative(
    tmp_path: Path,
) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    service.save_draft(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload={"contract": "stillcent.canonical-label/2"},
    )
    with pytest.raises(WorkbenchConflict, match="revision changed"):
        service.save_draft(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=0,
            payload={"contract": "stillcent.canonical-label/2"},
        )
    with pytest.raises(WorkbenchValidationError, match="posted annotation requires one event"):
        service.submit(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=1,
            payload={
                "contract": "stillcent.canonical-label/2",
                "decision": "posted",
                "operational_class": "posted_candidate",
                "event_state": "posted",
                "financial_family": None,
                "payment_rail": None,
                "event": None,
                "uncertain": False,
                "notes": "",
            },
        )
    assert store.latest_annotation(source_id, "reviewer-one")["revision"] == 1
    assert store.progress(reviewer_id="reviewer-one")["validation_failures"] == 1
    assert store.progress(reviewer_id="reviewer-one")["my_remaining"] == 1
    assert store.latest_annotation(source_id, "reviewer-one")["status"] == "draft"
    row = service.view_row(source_id, "reviewer-one")
    assert [item["revision"] for item in row["annotation_history"]] == [1]
    assert row["annotation_history"][0]["status"] == "draft"


def test_weak_corrections_are_separate_from_raw_source_and_human_truth(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    before = store.get_record(record["source_id"])["source"]
    correction = service.correct_weak_facets(
        source_id=record["source_id"],
        reviewer_id="reviewer-one",
        expected_revision=0,
        facets={
            "operational_class": "ambiguous",
            "event_state": "unknown",
            "financial_family": "unknown",
            "payment_rail": "unknown",
            "reason": "synthetic correction",
        },
    )

    assert correction["revision"] == 1
    assert store.get_record(record["source_id"])["source"] == before
    assert store.latest_annotation(record["source_id"], "reviewer-one") is None


def test_global_review_progress_never_downgrades_when_another_reviewer_drafts(
    tmp_path: Path,
) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    service.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    service.save_draft(
        source_id=source_id,
        reviewer_id="reviewer-two",
        expected_revision=0,
        payload={"contract": "stillcent.canonical-label/2", "decision": "abstain"},
    )

    assert store.get_record(source_id)["review_state"] == "submitted"
    assert store.progress()["review_states"] == {"submitted": 1}


def test_group_time_and_category_navigation_filters_are_available_off_protected_pools(
    tmp_path: Path,
) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    grouping = record["grouping"]
    result = service.list_rows(
        reviewer_id="reviewer-one",
        filters={
            "normalized_template_group": grouping["normalized_template_hash"],
            "sender_family_group": grouping["sender_family_hash"],
            "sender_template_group": grouping["sender_template_group_hash"],
            "time_group": grouping["time_group"],
            "time_from": "2024-01-01",
            "time_to": "2024-01-31",
            "financial_family": "bank_transfer",
            "selector_action": "run_normal",
        },
    )

    assert result["total"] == 1
    assert result["rows"][0]["normalized_template_group"] == grouping["normalized_template_hash"]


def test_backup_recovery_integrity_and_reproducible_hash_bound_export(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    service.submit(
        source_id=record["source_id"],
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    assert store.integrity_check() is True

    backup = store.create_backup(tmp_path / "backups")
    assert backup["corpus_run_id"] == "synthetic-run"
    assert not list((tmp_path / "backups").glob(".*.tmp*"))
    assert not list((tmp_path / "backups").glob("*-wal"))
    assert not list((tmp_path / "backups").glob("*-shm"))

    revision = store.latest_annotation(record["source_id"], "reviewer-one")
    selection = [{
        "source_id": record["source_id"], "reviewer_id": "reviewer-one",
        "revision": revision["revision"], "revision_hash": revision["revision_hash"],
    }]
    with pytest.raises(PrivateArtifactError, match="explicit consent"):
        store.export_labels(tmp_path / "exports", selected_revisions=selection)
    with pytest.raises(PrivateArtifactError, match="nonempty revision selection"):
        store.export_labels(tmp_path / "exports", explicit_consent=True)
    first = store.export_labels(
        tmp_path / "exports", explicit_consent=True, selected_revisions=selection,
    )
    second = store.export_labels(
        tmp_path / "exports", explicit_consent=True, selected_revisions=selection,
    )
    assert first == second
    assert first["label_count"] == 1
    export_dir = tmp_path / "exports" / first["export_id"]
    assert (export_dir / "canonical_labels.jsonl").is_file()
    assert (export_dir / "manifest.json").is_file()


def test_export_and_backup_fail_closed_if_revision_history_is_tampered(
    tmp_path: Path,
) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    WorkbenchService(store).submit(
        source_id=record["source_id"],
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    with store.connect() as connection:
        connection.execute(
            "UPDATE annotation_revisions SET payload_json = ?",
            ('{"decision":"tampered"}',),
        )
        connection.commit()

    with pytest.raises(PrivateArtifactError, match="revision chain is invalid"):
        store.export_labels(
            tmp_path / "exports", explicit_consent=True,
            selected_revisions=[{
                "source_id": record["source_id"], "reviewer_id": "reviewer-one",
                "revision": 1, "revision_hash": "0" * 64,
            }],
        )
    with pytest.raises(PrivateArtifactError, match="revision chain is invalid"):
        store.create_backup(tmp_path / "backups")


def test_adjudication_requires_disagreement_and_binds_resolved_revision_hashes(
    tmp_path: Path,
) -> None:
    store, record = _store(tmp_path, pool="annotation_development")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    service.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    service.submit(
        source_id=source_id,
        reviewer_id="reviewer-two",
        expected_revision=0,
        payload={
            "contract": "stillcent.canonical-label/2",
            "decision": "none",
            "operational_class": "non_financial",
            "event_state": "no_event",
            "financial_family": None,
            "payment_rail": None,
            "event": None,
            "uncertain": False,
            "notes": "synthetic disagreement",
        },
    )
    disagreement = service.disagreements(source_id, "adjudicator")
    assert disagreement["has_disagreement"] is True
    assert service.list_rows(
        reviewer_id="adjudicator", filters={"disagreement": "yes"},
    )["total"] == 1
    result = service.submit(
        source_id=source_id,
        reviewer_id="adjudicator",
        expected_revision=0,
        payload=_posted_v2_payload(record),
        adjudicated=True,
    )

    assert result["status"] == "adjudicated"
    assert store.progress(reviewer_id="adjudicator")["disagreements"] == 1
    assert store.progress(reviewer_id="adjudicator")["my_remaining"] == 0
    assert store.progress()["submitted_last_day"] >= 3
    latest = store.latest_annotation(source_id, "adjudicator")
    assert len(latest["payload"]["adjudication_of"]) == 2
    assert set(latest["payload"]["adjudication_of"]) == {
        item["revision_hash"] for item in disagreement["annotations"]
    }


def _posted_v2_payload(record: dict) -> dict:
    source = record["source"]["body"]

    def span(text: str) -> dict:
        start = source.index(text)
        return SourceSpan.from_source(source, start, start + len(text)).to_dict()

    return {
        "contract": "stillcent.canonical-label/2",
        "decision": "posted",
        "operational_class": "posted_candidate",
        "event_state": "posted",
        "financial_family": "bank_transfer",
        "payment_rail": "bank_internal",
        "event": {
            "amount_value": "42.50",
            "currency": "INR",
            "amount_span": span("INR 42.50"),
            "direction": "credit",
            "direction_span": span("credited"),
            "account_reference": "**7788",
            "account_span": span("**7788"),
            "existing_account_id": None,
            "counterparty": "FRIEND",
            "counterparty_span": span("FRIEND"),
        },
        "uncertain": False,
        "notes": "",
    }


def test_v2_submission_projects_direct_extractor_without_analyzer_candidates(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    payload = _posted_v2_payload(record)
    saved = service.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=payload,
    )
    assert saved["revision"] == 1
    assert store.latest_annotation(source_id, "reviewer-one")["canonical_label"]["contract"] == "stillcent.canonical-label/2"
    preview = service.target_preview(source_id, "reviewer-one")
    assert preview["convertible"] is True
    assert preview["target_contract"] == "stillcent.alert-extractor/2"
    assert preview["target"]["amount"]["value"] == "42.50"
    assert preview["target"]["account"]["evidence"]["text"] == "**7788"
    assert "candidate_id" not in json.dumps(preview)


def test_v2_invalid_grounding_and_decision_do_not_append_revision(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    payload = _posted_v2_payload(record)
    payload["event"]["account_span"]["text"] = "not in source"
    with pytest.raises(WorkbenchValidationError, match="annotation source span is invalid"):
        service.submit(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=0,
            payload=payload,
        )
    assert store.latest_annotation(source_id, "reviewer-one") is None
    bad_offset = _posted_v2_payload(record)
    bad_offset["event"]["account_span"]["start_scalar"] = 0
    bad_offset["event"]["account_span"]["end_scalar"] = 6
    with pytest.raises(WorkbenchValidationError, match="annotation source span is invalid"):
        service.submit(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=0,
            payload=bad_offset,
        )
    assert store.latest_annotation(source_id, "reviewer-one") is None
    payload = _posted_v2_payload(record)
    payload["decision"] = "unknown"
    payload["event"] = None
    with pytest.raises(WorkbenchValidationError, match="label_decision_invalid"):
        service.submit(
            source_id=source_id,
            reviewer_id="reviewer-one",
            expected_revision=0,
            payload=payload,
        )
    assert store.latest_annotation(source_id, "reviewer-one") is None


def test_v2_protected_review_keeps_direct_preview_blind_until_reveal(tmp_path: Path) -> None:
    store, record = _store(tmp_path)
    service = WorkbenchService(store)
    source_id = record["source_id"]
    service.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    with pytest.raises(WorkbenchValidationError, match="preview remains hidden"):
        service.target_preview(source_id, "reviewer-one")
    service.reveal(source_id, "reviewer-one")
    assert service.target_preview(source_id, "reviewer-one")["convertible"] is True


def test_progress_does_not_expose_protected_weak_facets(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    progress = store.progress()
    assert progress["total"] == 1
    assert progress["pools"]["protected_test"] == 1
    assert progress["classes"] == {}
    assert progress["families"] == {}
    assert progress["rails"] == {}
    assert progress["class_coverage"] == {}


def test_durable_resume_and_reviewer_unfinished_queue(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    saved = service.save_resume(
        reviewer_id="reviewer-one",
        source_id=source_id,
        offset=0,
        filters={"pool": "annotation_training", "reviewer_state": "unfinished"},
        search="",
        sort="timestamp",
        descending=False,
    )
    reopened = WorkbenchService(WorkbenchStore(store.database_path))
    assert reopened.load_resume("reviewer-one") == saved
    assert reopened.load_resume("reviewer-two") is None
    assert reopened.list_rows(
        reviewer_id="reviewer-one",
        filters={"reviewer_state": "unfinished"},
    )["total"] == 1

    reopened.submit(
        source_id=source_id,
        reviewer_id="reviewer-one",
        expected_revision=0,
        payload=_posted_v2_payload(record),
    )
    assert reopened.list_rows(
        reviewer_id="reviewer-one",
        filters={"reviewer_state": "unfinished"},
    )["total"] == 0
    assert reopened.list_rows(
        reviewer_id="reviewer-two",
        filters={"reviewer_state": "unfinished"},
    )["total"] == 1
    assert reopened.list_rows(
        reviewer_id="reviewer-one",
        filters={"reviewer_state": "completed"},
    )["total"] == 1

    with pytest.raises(WorkbenchValidationError, match="resume filters"):
        reopened.save_resume(
            reviewer_id="reviewer-one",
            source_id=source_id,
            offset=0,
            filters={"unsafe": "value"},
        )
    assert reopened.load_resume("reviewer-one") == saved


def test_export_rejects_stale_or_duplicate_selection(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    result = WorkbenchService(store).submit(
        source_id=record["source_id"], reviewer_id="reviewer-one",
        expected_revision=0, payload=_posted_v2_payload(record),
    )
    selection = {
        "source_id": record["source_id"], "reviewer_id": "reviewer-one",
        "revision": result["revision"], "revision_hash": result["revision_hash"],
    }
    with pytest.raises(PrivateArtifactError, match="missing or changed"):
        store.export_labels(
            tmp_path / "exports", explicit_consent=True,
            selected_revisions=[{**selection, "revision_hash": "0" * 64}],
        )
    with pytest.raises(PrivateArtifactError, match="duplicates"):
        store.export_labels(
            tmp_path / "exports", explicit_consent=True,
            selected_revisions=[selection, selection],
        )
    assert not (tmp_path / "exports" / "canonical_labels.jsonl").exists()


def test_candidate_coverage_filter_preserves_protected_blindness(tmp_path: Path) -> None:
    store, _record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    complete = service.list_rows(
        reviewer_id="reviewer-one", filters={"candidate_coverage": "core_complete"},
    )["total"]
    missing = service.list_rows(
        reviewer_id="reviewer-one", filters={"candidate_coverage": "core_missing"},
    )["total"]
    assert complete + missing == 1

    protected_root = tmp_path / "protected"
    protected_root.mkdir()
    protected_store, _ = _store(protected_root, pool="protected_test")
    protected = WorkbenchService(protected_store)
    assert protected.list_rows(
        reviewer_id="reviewer-one", filters={"candidate_coverage": "core_complete"},
    )["total"] == 0
    with pytest.raises(WorkbenchValidationError, match="blind review"):
        protected.list_rows(
            reviewer_id="reviewer-one",
            filters={"pool": "protected_test", "candidate_coverage": "core_complete"},
        )


def test_label_correction_appends_new_draft_and_preserves_submission(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_training")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    submitted = service.submit(
        source_id=source_id, reviewer_id="reviewer-one",
        expected_revision=0, payload=_posted_v2_payload(record),
    )
    draft = service.save_draft(
        source_id=source_id, reviewer_id="reviewer-one",
        expected_revision=submitted["revision"],
        payload=_posted_v2_payload(record),
    )
    assert draft["revision"] == submitted["revision"] + 1
    assert [item["status"] for item in store.annotation_history(
        source_id, "reviewer-one"
    )] == ["submitted", "draft"]
    assert store.progress(reviewer_id="reviewer-one")["my_remaining"] == 1
    store.verify_revision_chains()


def test_field_level_disagreement_enters_adjudication_queue(tmp_path: Path) -> None:
    store, record = _store(tmp_path, pool="annotation_development")
    service = WorkbenchService(store)
    source_id = record["source_id"]
    first = _posted_v2_payload(record)
    second = _posted_v2_payload(record)
    second["event"]["counterparty"] = None
    second["event"]["counterparty_span"] = None
    service.submit(
        source_id=source_id, reviewer_id="reviewer-one",
        expected_revision=0, payload=first,
    )
    service.submit(
        source_id=source_id, reviewer_id="reviewer-two",
        expected_revision=0, payload=second,
    )
    assert service.disagreements(source_id, "adjudicator")["has_disagreement"] is True
    assert service.list_rows(
        reviewer_id="adjudicator", filters={"disagreement": "yes"},
    )["total"] == 1
    assert store.progress()["disagreements"] == 1


def _source_set_fixture(tmp_path: Path) -> tuple[WorkbenchService, WorkbenchStore, dict, Path]:
    private_root = tmp_path / "private_data"
    run_root = private_root / "runs" / "synthetic-run"
    run_root.mkdir(parents=True)
    records = [
        _manifest_record(pool="annotation_training", source_id="src_" + "a" * 32),
        _manifest_record(pool="legacy_review", source_id="src_" + "b" * 32),
        _manifest_record(pool="protected_test", source_id="src_" + "c" * 32),
    ]
    canonical_path = run_root / "canonical_manifest.jsonl"
    canonical_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    (private_root / "CURRENT.json").write_text(
        json.dumps({"run_id": "synthetic-run"}), encoding="utf-8",
    )
    store = WorkbenchStore(tmp_path / "private" / "workbench.sqlite3")
    assert store.import_manifest(canonical_path, corpus_run_id="synthetic-run") == 3
    selection_root = private_root / "evaluations" / "synthetic-source-set"
    selection_root.mkdir(parents=True)
    selection_path = selection_root / "selected_sources.jsonl"
    selection_path.write_text(
        "".join(
            json.dumps({"source_id": record["source_id"]}) + "\n"
            for record in records[:2]
        ),
        encoding="utf-8",
    )
    selection_sha256 = file_sha256(selection_path)
    (selection_root / "manifest.json").write_text(
        json.dumps({
            "set_id": "synthetic-source-set",
            "counts": {"total": 2},
            "files": {
                "selected_sources.jsonl": {
                    "records": 2,
                    "sha256": selection_sha256,
                },
            },
            "provenance": {
                "corpus_run_id": "synthetic-run",
                "canonical_manifest_sha256": file_sha256(canonical_path),
                "selected_sources_sha256": selection_sha256,
            },
        }),
        encoding="utf-8",
    )
    return WorkbenchService(store, private_root=private_root), store, records[0], private_root


def test_named_source_set_filters_current_corpus_and_survives_resume(tmp_path: Path) -> None:
    service, store, record, private_root = _source_set_fixture(tmp_path)
    assert service.list_source_sets() == [{
        "id": "synthetic-source-set", "name": "Synthetic source set", "count": 2,
    }]
    assert service.list_rows(reviewer_id="reviewer-one", filters={})["total"] == 3
    selected = {"source_set": "synthetic-source-set"}
    assert service.list_rows(
        reviewer_id="reviewer-one", filters=selected,
    )["total"] == 2
    assert service.list_rows(
        reviewer_id="reviewer-one",
        filters={**selected, "pool": "annotation_training"},
    )["total"] == 1
    assert service.list_rows(
        reviewer_id="reviewer-one",
        filters={**selected, "pool": "protected_test"},
    )["total"] == 0
    assert service.list_rows(
        reviewer_id="reviewer-one",
        filters={"source_set": None},
    )["total"] == 3
    saved = service.save_resume(
        reviewer_id="reviewer-one",
        source_id=record["source_id"],
        offset=0,
        filters={**selected, "reviewer_state": "unfinished"},
    )
    reopened = WorkbenchService(
        WorkbenchStore(store.database_path), private_root=private_root,
    )
    assert reopened.load_resume("reviewer-one") == saved
    assert reopened.list_rows(
        reviewer_id="reviewer-one", filters=saved["filters"],
    )["total"] == 2


def test_named_source_set_rejects_unknown_stale_and_protected_membership(
    tmp_path: Path,
) -> None:
    service, _store, _record, private_root = _source_set_fixture(tmp_path)
    with pytest.raises(WorkbenchValidationError, match="source set is unavailable"):
        service.list_rows(
            reviewer_id="reviewer-one", filters={"source_set": "unknown-set"},
        )
    selection_root = private_root / "evaluations" / "synthetic-source-set"
    selection_path = selection_root / "selected_sources.jsonl"
    selection_path.write_text(
        selection_path.read_text(encoding="utf-8")
        + json.dumps({"source_id": "src_" + "d" * 32}) + "\n",
        encoding="utf-8",
    )
    assert service.list_source_sets() == []
    with pytest.raises(PrivateArtifactError, match="selection hash differs"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "synthetic-source-set"},
        )
    manifest_path = selection_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection_path.write_text(
        json.dumps({"source_id": "src_" + "c" * 32}) + "\n",
        encoding="utf-8",
    )
    selection_sha256 = file_sha256(selection_path)
    manifest["counts"]["total"] = 1
    manifest["files"]["selected_sources.jsonl"]["records"] = 1
    manifest["files"]["selected_sources.jsonl"]["sha256"] = selection_sha256
    manifest["provenance"]["selected_sources_sha256"] = selection_sha256
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert service.list_source_sets() == []
    with pytest.raises(PrivateArtifactError, match="protected review rows"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "synthetic-source-set"},
        )
    selection_path.write_text(
        json.dumps({"source_id": "src_" + "d" * 32}) + "\n",
        encoding="utf-8",
    )
    selection_sha256 = file_sha256(selection_path)
    manifest["files"]["selected_sources.jsonl"]["sha256"] = selection_sha256
    manifest["provenance"]["selected_sources_sha256"] = selection_sha256
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert service.list_source_sets() == []
    with pytest.raises(PrivateArtifactError, match="missing from the current corpus"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "synthetic-source-set"},
        )


def test_named_source_set_rejects_changed_current_corpus(tmp_path: Path) -> None:
    service, _store, _record, private_root = _source_set_fixture(tmp_path)
    current_path = private_root / "CURRENT.json"
    current_path.write_text(
        json.dumps({"run_id": "another-synthetic-run"}), encoding="utf-8",
    )
    with pytest.raises(PrivateArtifactError, match="not current"):
        service.list_source_sets()
    current_path.write_text(
        json.dumps({"run_id": "synthetic-run"}), encoding="utf-8",
    )
    canonical_path = (
        private_root / "runs" / "synthetic-run" / "canonical_manifest.jsonl"
    )
    canonical_path.write_text(
        canonical_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    assert service.list_source_sets() == []
    with pytest.raises(PrivateArtifactError, match="stale or incomplete"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "synthetic-source-set"},
        )


def test_unrelated_stale_source_set_does_not_hide_valid_set(tmp_path: Path) -> None:
    service, _store, _record, private_root = _source_set_fixture(tmp_path)
    valid_root = private_root / "evaluations" / "synthetic-source-set"
    stale_root = private_root / "evaluations" / "stale-source-set"
    stale_root.mkdir()
    (stale_root / "selected_sources.jsonl").write_bytes(
        (valid_root / "selected_sources.jsonl").read_bytes()
    )
    stale_manifest = json.loads(
        (valid_root / "manifest.json").read_text(encoding="utf-8")
    )
    stale_manifest["set_id"] = "stale-source-set"
    stale_manifest["provenance"]["canonical_manifest_sha256"] = "0" * 64
    (stale_root / "manifest.json").write_text(
        json.dumps(stale_manifest), encoding="utf-8",
    )
    assert service.list_source_sets() == [{
        "id": "synthetic-source-set", "name": "Synthetic source set", "count": 2,
    }]
    with pytest.raises(PrivateArtifactError, match="stale or incomplete"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "stale-source-set"},
        )
    (stale_root / "manifest.json").write_text("{", encoding="utf-8")
    assert len(service.list_source_sets()) == 1
    with pytest.raises(PrivateArtifactError, match="manifest is invalid"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "stale-source-set"},
        )


def test_source_set_hash_and_ids_use_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _store, _record, private_root = _source_set_fixture(tmp_path)
    selection_path = (
        private_root / "evaluations" / "synthetic-source-set"
        / "selected_sources.jsonl"
    )
    original_read_bytes = Path.read_bytes
    changed = False

    def change_after_read(path: Path) -> bytes:
        nonlocal changed
        snapshot = original_read_bytes(path)
        if path == selection_path and not changed:
            changed = True
            path.write_text(
                json.dumps({"source_id": "src_" + "c" * 32}) + "\n",
                encoding="utf-8",
            )
        return snapshot

    monkeypatch.setattr(Path, "read_bytes", change_after_read)
    assert service.list_rows(
        reviewer_id="reviewer-one",
        filters={"source_set": "synthetic-source-set"},
    )["total"] == 2
    with pytest.raises(PrivateArtifactError, match="selection hash differs"):
        service.list_rows(
            reviewer_id="reviewer-one",
            filters={"source_set": "synthetic-source-set"},
        )


def _custom_manifest_record(
    *,
    source_id: str,
    body: str,
    pool: str = "annotation_training",
    sender: str = "SYNTH-BANK",
    timestamp: str = "2024-03-01T00:00:00Z",
) -> dict:
    analysis = DeterministicSmsAnalyzer(CurrencyContext("INR", ("core-en", "india"))).analyze(
        body, operation_id=source_id, is_outgoing=False
    )
    grouping = build_grouping(b"synthetic-key" * 3, body, sender, timestamp)
    return {
        "contract": "stillcent.corpus-record/1",
        "source_id": source_id,
        "source": {"body": body, "sender": sender},
        "source_metadata": {
            "source_record_id": f"rec-{source_id}",
            "source_row_index": 0,
            "timestamp": timestamp,
            "service": "SMS",
            "is_outgoing": False,
        },
        "analysis": analysis.to_dict(),
        "weak_facets": {
            "disposition": "retain_review",
            "selector_action": "skip",
            "operational_class": "ambiguous",
            "event_state": "unknown",
            "financial_family": None,
            "payment_rail": None,
            "confidence": "low",
            "reason_codes": [],
        },
        "grouping": asdict(grouping),
        "pool": pool,
        "review_state": "unreviewed",
        "provenance": {"corpus_run_id": "synthetic-seg-run"},
    }


def _v2_posted_for_body(
    body: str,
    *,
    amount_text: str,
    amount_value: str,
    direction: str,
    direction_text: str,
    account_text: str,
    account_reference: str,
    counterparty_text: str | None = None,
) -> dict:
    def span(text: str) -> dict:
        start = body.index(text)
        return SourceSpan.from_source(body, start, start + len(text)).to_dict()

    return {
        "contract": "stillcent.canonical-label/2",
        "decision": "posted",
        "operational_class": "posted_candidate",
        "event_state": "posted",
        "financial_family": "bank_transfer",
        "payment_rail": "bank_internal",
        "event": {
            "amount_value": amount_value,
            "currency": "INR",
            "amount_span": span(amount_text),
            "direction": direction,
            "direction_span": span(direction_text),
            "account_reference": account_reference,
            "account_span": span(account_text),
            "existing_account_id": None,
            "counterparty": counterparty_text,
            "counterparty_span": span(counterparty_text) if counterparty_text is not None else None,
        },
        "uncertain": False,
        "notes": "",
    }


def _v2_none_payload() -> dict:
    return {
        "contract": "stillcent.canonical-label/2",
        "decision": "none",
        "operational_class": "non_financial",
        "event_state": "no_event",
        "financial_family": None,
        "payment_rail": None,
        "event": None,
        "uncertain": False,
        "notes": "",
    }


def test_segregation_buckets_pipeline_health_and_blind_pool_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_body = "INR 120.50 was debited from account **1234 at SYNTH MART."
    false_excl_body = "Reported your fund balance INR 500 debited from account **5678 at SYNTH BROKER."
    otp_body = "Your OTP is 445566 for login."
    pass_none_body = "Your account **1234 balance is INR 500."
    no_digits_body = "Welcome to synthetic alerts."
    disagreed_body = "INR 75.00 was credited to account **2222 from FRIEND."
    blind_test_body = "INR 999 was debited from account **4321 at BLIND SHOP."
    blind_holdout_body = "Your OTP is 987654 for login."

    records = [
        _custom_manifest_record(source_id="src_" + "1" * 32, body=tx_body),
        _custom_manifest_record(source_id="src_" + "2" * 32, body=false_excl_body),
        _custom_manifest_record(source_id="src_" + "3" * 32, body=otp_body),
        _custom_manifest_record(source_id="src_" + "4" * 32, body=pass_none_body),
        _custom_manifest_record(source_id="src_" + "5" * 32, body=no_digits_body),
        _custom_manifest_record(source_id="src_" + "6" * 32, body=disagreed_body),
        _custom_manifest_record(
            source_id="src_" + "7" * 32, body=blind_test_body, pool="protected_test"
        ),
        _custom_manifest_record(
            source_id="src_" + "8" * 32, body=blind_holdout_body, pool="later_time_holdout"
        ),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    store = WorkbenchStore(tmp_path / "private" / "workbench.sqlite3")
    assert store.import_manifest(manifest, corpus_run_id="synthetic-seg-run") == 8

    prefilter_calls = 0
    import stillcent_sms.workbench.service as service_module

    real_prefilter = service_module.prefilter

    def counted_prefilter(body: str):
        nonlocal prefilter_calls
        prefilter_calls += 1
        return real_prefilter(body)

    monkeypatch.setattr(service_module, "prefilter", counted_prefilter)
    service = WorkbenchService(store)

    # Submit labels on non-blind rows.
    service.submit(
        source_id=records[0]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_posted_for_body(
            tx_body,
            amount_text="INR 120.50",
            amount_value="120.50",
            direction="debit",
            direction_text="debited",
            account_text="**1234",
            account_reference="**1234",
            counterparty_text="SYNTH MART",
        ),
    )
    # Unanimous second reviewer on row 0 (different label_id/notes, identical semantics).
    second_tx = _v2_posted_for_body(
        tx_body,
        amount_text="INR 120.50",
        amount_value="120.50",
        direction="debit",
        direction_text="debited",
        account_text="**1234",
        account_reference="**1234",
        counterparty_text="SYNTH MART",
    )
    second_tx["notes"] = "unanimous confirmation"
    service.submit(
        source_id=records[0]["source_id"],
        reviewer_id="reviewer-b",
        expected_revision=0,
        payload=second_tx,
    )
    # False exclusion: brokerage_eod_report excluded by prefilter, but labeled posted.
    service.submit(
        source_id=records[1]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_posted_for_body(
            false_excl_body,
            amount_text="INR 500",
            amount_value="500",
            direction="debit",
            direction_text="debited",
            account_text="**5678",
            account_reference="**5678",
            counterparty_text="SYNTH BROKER",
        ),
    )
    # Excluded non-transaction -> avoided_calls.
    service.submit(
        source_id=records[2]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_none_payload(),
    )
    # Passed non-transaction -> passed_non_transactions.
    service.submit(
        source_id=records[3]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_none_payload(),
    )
    # Disagreed row (not adjudicated yet -> excluded from committed pipeline_health).
    service.submit(
        source_id=records[5]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_posted_for_body(
            disagreed_body,
            amount_text="INR 75.00",
            amount_value="75.00",
            direction="credit",
            direction_text="credited",
            account_text="**2222",
            account_reference="**2222",
            counterparty_text="FRIEND",
        ),
    )
    service.submit(
        source_id=records[5]["source_id"],
        reviewer_id="reviewer-b",
        expected_revision=0,
        payload=_v2_none_payload(),
    )
    # Submit on blind row WITHOUT revealing -> must still remain blind-locked!
    service.submit(
        source_id=records[6]["source_id"],
        reviewer_id="reviewer-a",
        expected_revision=0,
        payload=_v2_posted_for_body(
            blind_test_body,
            amount_text="INR 999",
            amount_value="999",
            direction="debit",
            direction_text="debited",
            account_text="**4321",
            account_reference="**4321",
            counterparty_text="BLIND SHOP",
        ),
    )

    seg = service.segregation("reviewer-a")
    assert prefilter_calls == 8
    # Calling again uses cache without re-running prefilter().
    seg_cached = service.segregation("reviewer-a")
    assert seg_cached == seg
    assert prefilter_calls == 8

    assert seg["policy_id"] == "stillcent.alert-prefilter/2"
    assert seg["analysis_contract"] == "stillcent.sms-analysis/2"
    assert seg["total_rows"] == 8
    assert seg["blind_locked_total"] == 2
    assert seg["non_blind_total"] == 6
    assert seg["blind_pools"] == {"protected_test": 1, "later_time_holdout": 1}
    assert seg["annotated_total"] == 6
    assert sum(bucket["count"] for bucket in seg["buckets"]) == seg["non_blind_total"]
    assert seg["buckets"][0]["decision"] == "pass"
    assert seg["buckets"][0]["reason"] == "eligible"
    assert seg["buckets"][0]["count"] == 3
    assert seg["buckets"][0]["reviewed_count"] == 3
    assert seg["buckets"][0]["submitted_posted"] == 1
    assert seg["buckets"][0]["submitted_none"] == 1
    assert len(seg["buckets"]) == 9

    health = seg["pipeline_health"]
    assert health["annotated_non_blind_total"] == 4
    assert health["annotated_posted_total"] == 2
    assert health["annotated_none_total"] == 2
    assert health["annotated_abstain_total"] == 0
    assert health["prefilter"]["false_exclusions"] == 1
    assert health["prefilter"]["false_exclusion_source_ids"] == [records[1]["source_id"]]
    assert health["prefilter"]["avoided_calls"] == 1
    assert health["prefilter"]["passed_non_transactions"] == 1
    assert health["prefilter"]["passed_transactions"] == 1
    assert health["analyzer"]["evaluated_posted_count"] == 2
    assert health["analyzer"]["fields"]["amount"] == {
        "exact_span_hits": 2, "value_hits": 2, "total": 2,
    }
    assert health["analyzer"]["fields"]["direction"] == {
        "exact_span_hits": 1, "value_hits": 2, "total": 2,
    }
    assert health["analyzer"]["fields"]["account"]["value_hits"] == 2
    assert health["analyzer"]["fields"]["account"]["total"] == 2
    assert health["analyzer"]["fields"]["counterparty"]["total"] == 2

    # Blind-locked rows must have prefilter=None and live_suggestions=None,
    # and must never show up in prefilter-filtered /api/rows.
    blind_detail = service.view_row(records[6]["source_id"], "reviewer-a")
    assert blind_detail["blind_locked"] is True
    assert blind_detail["prefilter"] is None
    assert blind_detail["live_suggestions"] is None

    blind_list = service.list_rows(
        reviewer_id="reviewer-a", filters={"pool": "protected_test"},
    )
    assert blind_list["rows"][0]["prefilter_decision"] is None
    assert blind_list["rows"][0]["prefilter_reason"] is None

    assert service.list_rows(
        reviewer_id="reviewer-a",
        filters={"pool": "protected_test", "prefilter_decision": "pass"},
    )["total"] == 0
    assert service.list_rows(
        reviewer_id="reviewer-a",
        filters={"prefilter_decision": "pass"},
    )["total"] == 3
    assert service.list_rows(
        reviewer_id="reviewer-a",
        filters={"prefilter_false_exclusion": "yes"},
    )["rows"][0]["source_id"] == records[1]["source_id"]

    # After reveal, reviewer-a unlocks prefilter & live_suggestions on that row.
    revealed = service.reveal(records[6]["source_id"], "reviewer-a")
    assert revealed["blind_locked"] is False
    assert revealed["prefilter"] == {
        "policy_id": "stillcent.alert-prefilter/2",
        "decision": "pass",
        "reason": "eligible",
    }
    assert revealed["live_suggestions"]["analysis_contract"] == "stillcent.sms-analysis/2"
    assert revealed["live_suggestions"]["amount"][0]["amount_value"] == "999"
    assert revealed["live_suggestions"]["amount"][0]["currency"] == "INR"
    assert revealed["live_suggestions"]["direction"][0]["direction"] == "debit"
    assert revealed["live_suggestions"]["account"][0]["account_reference"] == "4321"
    assert revealed["live_suggestions"]["counterparty"][0]["counterparty"] == "BLIND SHOP"


def test_live_suggestions_formatting_prefilter_filters_and_resume(tmp_path: Path) -> None:
    body = "INR 15.50 was debited from account **1234 at SYNTH STORE."
    otp_body = "Use OTP 123456 to sign in."
    records = [
        _custom_manifest_record(source_id="src_" + "a" * 32, body=body),
        _custom_manifest_record(source_id="src_" + "b" * 32, body=otp_body),
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    store = WorkbenchStore(tmp_path / "private" / "workbench.sqlite3")
    store.import_manifest(manifest, corpus_run_id="synthetic-seg-run")
    service = WorkbenchService(store)

    row = service.view_row(records[0]["source_id"], "reviewer-one")
    assert row["prefilter"] == {
        "policy_id": "stillcent.alert-prefilter/2",
        "decision": "pass",
        "reason": "eligible",
    }
    suggestions = row["live_suggestions"]
    assert suggestions["analysis_contract"] == "stillcent.sms-analysis/2"
    assert suggestions["amount"] == [
        {
            "text": "INR 15.50",
            "start_scalar": 0,
            "end_scalar": 9,
            "amount_value": "15.5",
            "currency": "INR",
            "currency_source": "explicit_code",
            "minor_units": 1550,
        }
    ]
    assert suggestions["direction"] == [
        {
            "text": "was debited",
            "start_scalar": body.index("was debited"),
            "end_scalar": body.index("was debited") + len("was debited"),
            "direction": "debit",
        }
    ]
    assert suggestions["account"][0]["account_reference"] == "1234"
    assert suggestions["counterparty"][0]["counterparty"] == "SYNTH STORE"

    excluded = service.list_rows(
        reviewer_id="reviewer-one",
        filters={"prefilter_decision": "exclude", "prefilter_reason": "otp_verification"},
    )
    assert excluded["total"] == 1
    assert excluded["rows"][0]["source_id"] == records[1]["source_id"]
    assert excluded["rows"][0]["prefilter_decision"] == "exclude"
    assert excluded["rows"][0]["prefilter_reason"] == "otp_verification"

    saved = service.save_resume(
        reviewer_id="reviewer-one",
        source_id=records[1]["source_id"],
        offset=0,
        filters={"prefilter_decision": "exclude", "prefilter_reason": "otp_verification"},
    )
    assert service.load_resume("reviewer-one") == saved

    with pytest.raises(WorkbenchValidationError, match="prefilter decision"):
        service.list_rows(reviewer_id="reviewer-one", filters={"prefilter_decision": "maybe"})
    with pytest.raises(WorkbenchValidationError, match="prefilter false exclusion"):
        service.list_rows(
            reviewer_id="reviewer-one", filters={"prefilter_false_exclusion": "no"}
        )

    # Refresh cache automatically when corpus row count changes.
    extra = _custom_manifest_record(
        source_id="src_" + "c" * 32, body="Your recharge pack has expired on 9876."
    )
    manifest.write_text(
        "".join(json.dumps(r) + "\n" for r in [*records, extra]), encoding="utf-8"
    )
    assert store.import_manifest(manifest, corpus_run_id="synthetic-seg-run") == 3
    seg_after = service.segregation("reviewer-one")
    assert seg_after["total_rows"] == 3
    assert seg_after["non_blind_total"] == 3
