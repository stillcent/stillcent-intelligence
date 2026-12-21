"""Crash-safe SQLite storage for local corpus review."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..provenance import (
    PrivateArtifactError,
    atomic_write_json,
    atomic_write_jsonl,
    ensure_private_directory,
    file_sha256,
    fsync_directory,
    object_sha256,
)
from ..types import Analysis


SCHEMA_VERSION = 1


class WorkbenchConflict(RuntimeError):
    """Optimistic revision conflict with no private values in its message."""


class WorkbenchStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.resolve()
        ensure_private_directory(self.database_path.parent)
        if not self.database_path.exists():
            try:
                descriptor = os.open(
                    self.database_path,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                    0o600,
                )
                os.close(descriptor)
            except FileExistsError:
                pass
        os.chmod(self.database_path, 0o600)
        self._initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.create_function(
            "source_ref_sha256", 1,
            lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
            deterministic=True,
        )
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = FULL")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def import_manifest(self, manifest_path: Path, *, corpus_run_id: str) -> int:
        rows = _read_jsonl(manifest_path)
        with self.transaction() as connection:
            existing_run = connection.execute(
                "SELECT value FROM meta WHERE key = 'corpus_run_id'"
            ).fetchone()
            if existing_run and existing_run[0] != corpus_run_id:
                raise PrivateArtifactError("workbench database is bound to a different corpus run")
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('corpus_run_id', ?)",
                (corpus_run_id,),
            )
            for record in rows:
                _validate_manifest_record(record, corpus_run_id)
                grouping = record["grouping"]
                weak = record["weak_facets"]
                metadata = record["source_metadata"]
                connection.execute(
                    """
                    INSERT INTO corpus_rows(
                        source_id, record_json, pool, operational_class, event_state,
                        financial_family, payment_rail, sender_template_group, time_group,
                        disposition, selector_action, timestamp, review_state
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed')
                    ON CONFLICT(source_id) DO UPDATE SET
                        record_json = excluded.record_json,
                        pool = excluded.pool,
                        operational_class = excluded.operational_class,
                        event_state = excluded.event_state,
                        financial_family = excluded.financial_family,
                        payment_rail = excluded.payment_rail,
                        sender_template_group = excluded.sender_template_group,
                        time_group = excluded.time_group,
                        disposition = excluded.disposition,
                        selector_action = excluded.selector_action,
                        timestamp = excluded.timestamp
                    """,
                    (
                        record["source_id"],
                        _json(record),
                        record["pool"],
                        weak["operational_class"],
                        weak["event_state"],
                        weak.get("financial_family"),
                        weak.get("payment_rail"),
                        grouping["sender_template_group_hash"],
                        grouping["time_group"],
                        weak["disposition"],
                        weak["selector_action"],
                        metadata.get("timestamp"),
                    ),
                )
            count = connection.execute("SELECT COUNT(*) FROM corpus_rows").fetchone()[0]
            if count != len(rows):
                raise PrivateArtifactError("workbench import did not preserve manifest row count")
        os.chmod(self.database_path, 0o600)
        return len(rows)

    def save_resume(self, reviewer_id: str, state: dict[str, Any]) -> None:
        """Keep private queue position in the workbench database, not browser storage."""

        key = "resume:" + object_sha256({"reviewer_id": reviewer_id})
        with self.transaction() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                (key, _json(state)),
            )

    def load_resume(self, reviewer_id: str) -> dict[str, Any] | None:
        key = "resume:" + object_sha256({"reviewer_id": reviewer_id})
        with self.connect() as connection:
            row = connection.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row is not None else None

    def get_record(self, source_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT record_json, review_state FROM corpus_rows WHERE source_id = ?",
                (source_id,),
            ).fetchone()
        if row is None:
            return None
        record = json.loads(row["record_json"])
        record["review_state"] = row["review_state"]
        return record

    def corpus_run_id(self) -> str | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT value FROM meta WHERE key = 'corpus_run_id'"
            ).fetchone()
        return row[0] if row is not None else None

    def source_set_pool_counts(self, source_ids: tuple[str, ...]) -> dict[str, int]:
        """Count matching corpus rows without exposing source identifiers."""

        with self.connect() as connection:
            rows = connection.execute(
                "SELECT pool, COUNT(*) AS row_count FROM corpus_rows "
                "WHERE source_id IN (SELECT value FROM json_each(?)) GROUP BY pool",
                (json.dumps(source_ids),),
            ).fetchall()
        return {row["pool"]: row["row_count"] for row in rows}

    def corpus_row_count(self) -> int:
        with self.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM corpus_rows").fetchone()[0])

    def list_segregation_metadata(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT source_id, pool, review_state FROM corpus_rows"
            ).fetchall()
        return [dict(row) for row in rows]

    def list_corpus_bodies(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT source_id, pool, review_state, "
                "json_extract(record_json, '$.source.body') AS body "
                "FROM corpus_rows"
            ).fetchall()
        return [dict(row) for row in rows]

    def revealed_source_ids(self, reviewer_id: str) -> set[str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT source_id FROM reveal_events WHERE reviewer_id = ?",
                (reviewer_id,),
            ).fetchall()
        return {str(row["source_id"]) for row in rows}

    def committed_annotations_by_source(self) -> dict[str, list[dict[str, Any]]]:
        """Return latest committed annotation per (source_id, reviewer_id) grouped by source_id."""

        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    a.source_id,
                    a.reviewer_id,
                    a.revision,
                    a.status,
                    a.canonical_label_json,
                    a.created_at_epoch_ms,
                    c.pool,
                    json_extract(c.record_json, '$.source.body') AS body,
                    json_extract(c.record_json, '$.source_metadata.is_outgoing') AS is_outgoing,
                    json_extract(c.record_json, '$.analysis.primary_currency') AS primary_currency
                FROM annotation_revisions a
                JOIN (
                    SELECT source_id, reviewer_id, MAX(revision) AS revision
                    FROM annotation_revisions
                    WHERE status IN ('submitted', 'adjudicated')
                    GROUP BY source_id, reviewer_id
                ) latest
                  ON a.source_id = latest.source_id
                 AND a.reviewer_id = latest.reviewer_id
                 AND a.revision = latest.revision
                JOIN corpus_rows c ON c.source_id = a.source_id
                ORDER BY a.source_id, a.reviewer_id
                """
            ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            canonical = (
                json.loads(row["canonical_label_json"])
                if row["canonical_label_json"] is not None
                else None
            )
            grouped.setdefault(str(row["source_id"]), []).append(
                {
                    "source_id": str(row["source_id"]),
                    "reviewer_id": str(row["reviewer_id"]),
                    "revision": int(row["revision"]),
                    "status": str(row["status"]),
                    "canonical_label": canonical,
                    "created_at_epoch_ms": int(row["created_at_epoch_ms"]),
                    "pool": str(row["pool"]),
                    "body": row["body"],
                    "is_outgoing": (
                        bool(row["is_outgoing"]) if row["is_outgoing"] is not None else None
                    ),
                    "primary_currency": row["primary_currency"],
                }
            )
        return grouped

    def list_rows(
        self,
        *,
        filters: dict[str, str | None],
        search: str | None,
        sort: str,
        descending: bool,
        limit: int,
        offset: int,
        reviewer_id: str | None = None,
        source_ids: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        filter_expressions = {
            "pool": "pool",
            "operational_class": "operational_class",
            "event_state": "event_state",
            "financial_family": "financial_family",
            "payment_rail": "payment_rail",
            "sender_template_group": "sender_template_group",
            "sender_family_group": "json_extract(record_json, '$.grouping.sender_family_hash')",
            "normalized_template_group": (
                "json_extract(record_json, '$.grouping.normalized_template_hash')"
            ),
            "time_group": "time_group",
            "disposition": "disposition",
            "selector_action": "selector_action",
            "review_state": "review_state",
        }
        clauses: list[str] = []
        values: list[Any] = []
        if source_ids is not None:
            clauses.append("corpus_rows.source_id IN (SELECT value FROM json_each(?))")
            values.append(json.dumps(source_ids))
        for name, value in filters.items():
            if name == "candidate_coverage":
                if not value:
                    continue
                if value not in {"core_complete", "core_missing"}:
                    raise ValueError("candidate coverage filter is invalid")
                complete = (
                    "EXISTS (SELECT 1 FROM json_each(record_json, '$.analysis.candidates') a "
                    "JOIN json_each(record_json, '$.analysis.candidates') d "
                    "ON json_extract(a.value, '$.clause_id') = "
                    "json_extract(d.value, '$.clause_id') "
                    "WHERE json_extract(a.value, '$.kind') = 'amount' "
                    "AND json_extract(d.value, '$.kind') = 'direction' "
                    "AND json_extract(a.value, '$.clause_id') IS NOT NULL "
                    "AND COALESCE(json_extract(a.value, '$.explicit_absence'), 0) = 0 "
                    "AND COALESCE(json_extract(d.value, '$.explicit_absence'), 0) = 0)"
                )
                clauses.append(complete if value == "core_complete" else "NOT " + complete)
                continue
            if name == "disagreement":
                if not value:
                    continue
                if value != "yes":
                    raise ValueError("disagreement filter is invalid")
                clauses.append(
                    """(SELECT COUNT(DISTINCT json_remove(
                        a.canonical_label_json,
                        '$.label_id', '$.source_id', '$.reviewer_id', '$.revision',
                        '$.status', '$.created_at_epoch_ms', '$.supersedes_revision',
                        '$.notes'
                    )) """
                    "FROM annotation_revisions a JOIN ("
                    "SELECT reviewer_id, MAX(revision) AS revision "
                    "FROM annotation_revisions "
                    "WHERE source_id = corpus_rows.source_id "
                    "AND status IN ('submitted', 'adjudicated') "
                    "GROUP BY reviewer_id) latest "
                    "ON a.source_id = corpus_rows.source_id "
                    "AND a.reviewer_id = latest.reviewer_id "
                    "AND a.revision = latest.revision) > 1"
                )
                continue
            if name == "imported_feedback":
                if not value:
                    continue
                if value not in {"available", "correction"}:
                    raise ValueError("imported feedback filter is invalid")
                correction = (
                    " AND EXISTS (SELECT 1 FROM json_each(n.record_json, '$.native_feedback') f "
                    "WHERE COALESCE(json_array_length(json_extract(f.value, '$.field_corrections')), "
                    "json_array_length(json_extract(f.value, '$.corrections')), 0) > 0)"
                    if value == "correction" else ""
                )
                clauses.append(
                    "EXISTS (SELECT 1 FROM native_trace_records n "
                    "WHERE n.source_ref_hash = source_ref_sha256(corpus_rows.source_id)"
                    + correction + ")"
                )
                continue
            if name == "reviewer_state":
                if value:
                    if not reviewer_id or value not in {"unfinished", "completed"}:
                        raise ValueError("reviewer state filter is invalid")
                    state_expression = (
                        "COALESCE((SELECT status FROM annotation_revisions "
                        "WHERE source_id = corpus_rows.source_id AND reviewer_id = ? "
                        "ORDER BY revision DESC LIMIT 1), 'unreviewed')"
                    )
                    clauses.append(
                        state_expression
                        + (" IN ('unreviewed', 'draft')" if value == "unfinished"
                           else " IN ('submitted', 'adjudicated')")
                    )
                    values.append(reviewer_id)
                continue
            if name == "exclude_protected":
                if value == "true":
                    clauses.append("pool NOT IN ('protected_test', 'later_time_holdout')")
                continue
            if name == "time_from":
                if value:
                    clauses.append("date(timestamp) >= date(?)")
                    values.append(value)
                continue
            if name == "time_to":
                if value:
                    clauses.append("date(timestamp) <= date(?)")
                    values.append(value)
                continue
            if name not in filter_expressions:
                raise ValueError("workbench filter is unsupported")
            if value:
                clauses.append(f"{filter_expressions[name]} = ?")
                values.append(value)
        if search:
            clauses.append(
                "(json_extract(record_json, '$.source.body') LIKE ? ESCAPE '\\' "
                "OR json_extract(record_json, '$.source.sender') LIKE ? ESCAPE '\\')"
            )
            escaped = (
                "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            )
            values.extend((escaped, escaped))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        sort_columns = {
            "timestamp": "timestamp",
            "source_id": "source_id",
            "pool": "pool",
            "review_state": "review_state",
            "operational_class": "operational_class",
            "payment_rail": "payment_rail",
            "time_group": "time_group",
            "sender_template_group": "sender_template_group",
        }
        if sort not in sort_columns:
            raise ValueError("workbench sort is unsupported")
        direction = "DESC" if descending else "ASC"
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        with self.connect() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM corpus_rows{where}",
                values,  # noqa: S608
            ).fetchone()[0]
            rows = connection.execute(
                f"""SELECT source_id, pool, operational_class, event_state,
                           financial_family, payment_rail, sender_template_group,
                           json_extract(record_json, '$.grouping.sender_family_hash')
                               AS sender_family_group,
                           json_extract(record_json, '$.grouping.normalized_template_hash')
                               AS normalized_template_group,
                           time_group, disposition,
                           selector_action, timestamp, review_state,
                           json_extract(record_json, '$.source.body') AS body,
                           json_extract(record_json, '$.source.sender') AS sender
                    FROM corpus_rows{where}
                    ORDER BY {sort_columns[sort]} {direction}, source_id ASC
                    LIMIT ? OFFSET ?""",  # noqa: S608
                (*values, limit, offset),
            ).fetchall()
        return {"total": total, "rows": [dict(row) for row in rows]}

    def append_annotation_revision(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        status: str,
        payload: dict[str, Any],
        canonical_label: dict[str, Any] | None,
        created_at_epoch_ms: int,
    ) -> dict[str, Any]:
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise ValueError("expected annotation revision must be a non-negative integer")
        with self.transaction() as connection:
            current = int(
                connection.execute(
                    "SELECT COALESCE(MAX(revision), 0) FROM annotation_revisions "
                    "WHERE source_id = ? AND reviewer_id = ?",
                    (source_id, reviewer_id),
                ).fetchone()[0]
            )
            if current != expected_revision:
                raise WorkbenchConflict("annotation revision changed; reload before saving")
            previous = connection.execute(
                "SELECT revision_hash FROM annotation_revisions "
                "WHERE source_id = ? AND reviewer_id = ? ORDER BY revision DESC LIMIT 1",
                (source_id, reviewer_id),
            ).fetchone()
            previous_hash = previous[0] if previous else None
            revision = current + 1
            revision_body = {
                "source_id": source_id,
                "reviewer_id": reviewer_id,
                "revision": revision,
                "status": status,
                "payload": payload,
                "canonical_label": canonical_label,
                "created_at_epoch_ms": created_at_epoch_ms,
                "previous_hash": previous_hash,
            }
            revision_hash = object_sha256(revision_body)
            connection.execute(
                """
                INSERT INTO annotation_revisions(
                    source_id, reviewer_id, revision, status, payload_json,
                    canonical_label_json, created_at_epoch_ms, previous_hash, revision_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    reviewer_id,
                    revision,
                    status,
                    _json(payload),
                    _json(canonical_label) if canonical_label is not None else None,
                    created_at_epoch_ms,
                    previous_hash,
                    revision_hash,
                ),
            )
            next_state = "draft" if status == "draft" else status
            connection.execute(
                """
                UPDATE corpus_rows
                SET review_state = CASE
                    WHEN CASE ?
                        WHEN 'adjudicated' THEN 3 WHEN 'submitted' THEN 2
                        WHEN 'draft' THEN 1 ELSE 0 END
                      > CASE review_state
                        WHEN 'adjudicated' THEN 3 WHEN 'submitted' THEN 2
                        WHEN 'draft' THEN 1 ELSE 0 END
                    THEN ? ELSE review_state END
                WHERE source_id = ?
                """,
                (next_state, next_state, source_id),
            )
        return {"revision": revision, "revision_hash": revision_hash, "status": status}

    def latest_annotation(self, source_id: str, reviewer_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM annotation_revisions WHERE source_id = ? AND reviewer_id = ? "
                "ORDER BY revision DESC LIMIT 1",
                (source_id, reviewer_id),
            ).fetchone()
        return _annotation_row(row) if row else None

    def annotation_history(self, source_id: str, reviewer_id: str) -> list[dict[str, Any]]:
        """Return one reviewer's append-only history without exposing other reviewers."""

        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM annotation_revisions WHERE source_id = ? AND reviewer_id = ? "
                "ORDER BY revision",
                (source_id, reviewer_id),
            ).fetchall()
        return [_annotation_row(row) for row in rows]

    def submitted_annotations(self, source_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT a.* FROM annotation_revisions a
                JOIN (
                    SELECT source_id, reviewer_id, MAX(revision) AS revision
                    FROM annotation_revisions
                    WHERE source_id = ? AND status IN ('submitted', 'adjudicated')
                    GROUP BY source_id, reviewer_id
                ) latest
                  ON a.source_id = latest.source_id
                 AND a.reviewer_id = latest.reviewer_id
                 AND a.revision = latest.revision
                ORDER BY a.reviewer_id
                """,
                (source_id,),
            ).fetchall()
        return [_annotation_row(row) for row in rows]

    def has_initial_submission(self, source_id: str, reviewer_id: str) -> bool:
        with self.connect() as connection:
            value = connection.execute(
                "SELECT 1 FROM annotation_revisions WHERE source_id = ? AND reviewer_id = ? "
                "AND status IN ('submitted', 'adjudicated') LIMIT 1",
                (source_id, reviewer_id),
            ).fetchone()
        return value is not None

    def reveal(self, source_id: str, reviewer_id: str, created_at_epoch_ms: int) -> None:
        if not self.has_initial_submission(source_id, reviewer_id):
            raise WorkbenchConflict("blind review must be submitted before reveal")
        with self.transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO reveal_events(source_id, reviewer_id, created_at_epoch_ms) "
                "VALUES (?, ?, ?)",
                (source_id, reviewer_id, created_at_epoch_ms),
            )

    def is_revealed(self, source_id: str, reviewer_id: str) -> bool:
        with self.connect() as connection:
            value = connection.execute(
                "SELECT 1 FROM reveal_events WHERE source_id = ? AND reviewer_id = ?",
                (source_id, reviewer_id),
            ).fetchone()
        return value is not None

    def append_weak_correction(
        self,
        *,
        source_id: str,
        reviewer_id: str,
        expected_revision: int,
        facets: dict[str, Any],
        created_at_epoch_ms: int,
    ) -> dict[str, Any]:
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise ValueError("expected segregation revision must be a non-negative integer")
        with self.transaction() as connection:
            current = int(
                connection.execute(
                    "SELECT COALESCE(MAX(revision), 0) FROM segregation_corrections "
                    "WHERE source_id = ?",
                    (source_id,),
                ).fetchone()[0]
            )
            if current != expected_revision:
                raise WorkbenchConflict("segregation revision changed; reload before saving")
            revision = current + 1
            previous = connection.execute(
                "SELECT correction_hash FROM segregation_corrections WHERE source_id = ? "
                "ORDER BY revision DESC LIMIT 1",
                (source_id,),
            ).fetchone()
            previous_hash = previous[0] if previous else None
            body = {
                "source_id": source_id,
                "revision": revision,
                "reviewer_id": reviewer_id,
                "facets": facets,
                "created_at_epoch_ms": created_at_epoch_ms,
                "previous_hash": previous_hash,
            }
            correction_hash = object_sha256(body)
            connection.execute(
                "INSERT INTO segregation_corrections VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    source_id,
                    revision,
                    reviewer_id,
                    _json(facets),
                    created_at_epoch_ms,
                    previous_hash,
                    correction_hash,
                ),
            )
        return {"revision": revision, "correction_hash": correction_hash}

    def latest_weak_correction(self, source_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM segregation_corrections WHERE source_id = ? "
                "ORDER BY revision DESC LIMIT 1",
                (source_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "source_id": row["source_id"],
            "revision": row["revision"],
            "reviewer_id": row["reviewer_id"],
            "facets": json.loads(row["facets_json"]),
            "created_at_epoch_ms": row["created_at_epoch_ms"],
            "previous_hash": row["previous_hash"],
            "correction_hash": row["correction_hash"],
        }

    def record_validation_failure(self) -> None:
        """Count rejected submissions without storing private values or error text."""

        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO meta(key, value) VALUES('metric:validation_failures', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1
                """
            )

    def progress(self, reviewer_id: str | None = None) -> dict[str, Any]:
        with self.connect() as connection:
            total = connection.execute("SELECT COUNT(*) FROM corpus_rows").fetchone()[0]
            states = dict(
                connection.execute(
                    "SELECT review_state, COUNT(*) FROM corpus_rows GROUP BY review_state"
                ).fetchall()
            )
            pools = dict(
                connection.execute(
                    "SELECT pool, COUNT(*) FROM corpus_rows GROUP BY pool"
                ).fetchall()
            )
            classes = dict(
                connection.execute(
                    "SELECT operational_class, COUNT(*) FROM corpus_rows "
                    "WHERE pool NOT IN ('protected_test', 'later_time_holdout') "
                    "GROUP BY operational_class"
                ).fetchall()
            )
            pool_coverage = _coverage_rows(
                connection.execute(
                    "SELECT pool, review_state, COUNT(*) FROM corpus_rows "
                    "GROUP BY pool, review_state"
                ).fetchall()
            )
            class_coverage = _coverage_rows(
                connection.execute(
                    "SELECT operational_class, review_state, COUNT(*) FROM corpus_rows "
                    "WHERE pool NOT IN ('protected_test', 'later_time_holdout') "
                    "GROUP BY operational_class, review_state"
                ).fetchall()
            )
            families = dict(
                connection.execute(
                    "SELECT COALESCE(financial_family, 'none'), COUNT(*) FROM corpus_rows "
                    "WHERE pool NOT IN ('protected_test', 'later_time_holdout') "
                    "GROUP BY COALESCE(financial_family, 'none')"
                ).fetchall()
            )
            rails = dict(
                connection.execute(
                    "SELECT COALESCE(payment_rail, 'none'), COUNT(*) FROM corpus_rows "
                    "WHERE pool NOT IN ('protected_test', 'later_time_holdout') "
                    "GROUP BY COALESCE(payment_rail, 'none')"
                ).fetchall()
            )
            validation_row = connection.execute(
                "SELECT value FROM meta WHERE key = 'metric:validation_failures'"
            ).fetchone()
            now_ms = time.time_ns() // 1_000_000
            recent_submissions = connection.execute(
                """
                SELECT
                    SUM(CASE WHEN created_at_epoch_ms >= ? THEN 1 ELSE 0 END),
                    SUM(CASE WHEN created_at_epoch_ms >= ? THEN 1 ELSE 0 END)
                FROM annotation_revisions
                WHERE status IN ('submitted', 'adjudicated')
                """,
                (now_ms - 3_600_000, now_ms - 86_400_000),
            ).fetchone()
            disagreement_count = connection.execute(
                """
                SELECT COUNT(*) FROM (
                    SELECT a.source_id
                    FROM annotation_revisions a
                    JOIN corpus_rows c ON c.source_id = a.source_id
                    JOIN (
                        SELECT source_id, reviewer_id, MAX(revision) AS revision
                        FROM annotation_revisions
                        WHERE status IN ('submitted', 'adjudicated')
                        GROUP BY source_id, reviewer_id
                    ) latest ON latest.source_id = a.source_id
                        AND latest.reviewer_id = a.reviewer_id
                        AND latest.revision = a.revision
                    WHERE c.pool NOT IN ('protected_test', 'later_time_holdout')
                    GROUP BY a.source_id
                    HAVING COUNT(DISTINCT json_remove(
                        a.canonical_label_json,
                        '$.label_id', '$.source_id', '$.reviewer_id', '$.revision',
                        '$.status', '$.created_at_epoch_ms', '$.supersedes_revision',
                        '$.notes'
                    )) > 1
                )
                """
            ).fetchone()[0]
            my_remaining = None
            if reviewer_id:
                my_remaining = connection.execute(
                    """
                    SELECT COUNT(*) FROM corpus_rows c
                    WHERE COALESCE(
                        (SELECT status FROM annotation_revisions
                         WHERE source_id = c.source_id AND reviewer_id = ?
                         ORDER BY revision DESC LIMIT 1),
                        'unreviewed'
                    ) IN ('unreviewed', 'draft')
                    """,
                    (reviewer_id,),
                ).fetchone()[0]
        return {
            "total": total,
            "review_states": states,
            "pools": pools,
            "classes": classes,
            "families": families,
            "rails": rails,
            "pool_coverage": pool_coverage,
            "class_coverage": class_coverage,
            "validation_failures": int(validation_row[0]) if validation_row else 0,
            "disagreements": disagreement_count,
            "submitted_last_hour": recent_submissions[0] or 0,
            "submitted_last_day": recent_submissions[1] or 0,
            "my_remaining": my_remaining,
        }

    def verify_revision_chains(self) -> None:
        with self.connect() as connection:
            annotations = connection.execute(
                "SELECT * FROM annotation_revisions ORDER BY source_id, reviewer_id, revision"
            ).fetchall()
            corrections = connection.execute(
                "SELECT * FROM segregation_corrections ORDER BY source_id, revision"
            ).fetchall()
        _verify_revision_rows(annotations, corrections)

    def create_backup(self, backup_root: Path) -> dict[str, Any]:
        self.verify_revision_chains()
        ensure_private_directory(backup_root)
        stamp = time.time_ns()
        temporary = backup_root / f".workbench-{stamp}.sqlite3.tmp"
        destination = backup_root / f"workbench-{stamp}.sqlite3"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        try:
            with self.connect() as source, sqlite3.connect(temporary) as target:
                run_row = source.execute(
                    "SELECT value FROM meta WHERE key = 'corpus_run_id'"
                ).fetchone()
                if run_row is None:
                    raise PrivateArtifactError("workbench backup requires an imported corpus run")
                corpus_run_id = run_row[0]
                source.backup(target)
            os.chmod(temporary, 0o600)
            _verify_database_snapshot(temporary, expected_corpus_run_id=corpus_run_id)
            os.replace(temporary, destination)
            fsync_directory(destination.parent)
        finally:
            temporary.unlink(missing_ok=True)
            Path(f"{temporary}-wal").unlink(missing_ok=True)
            Path(f"{temporary}-shm").unlink(missing_ok=True)
        digest = file_sha256(destination)
        manifest = {
            "backup": destination.name,
            "sha256": digest,
            "schema_version": SCHEMA_VERSION,
            "corpus_run_id": corpus_run_id,
        }
        atomic_write_json(destination.with_suffix(".manifest.json"), manifest)
        return manifest

    def integrity_check(self) -> bool:
        with self.connect() as connection:
            return connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    def selected_labels(self, selected_revisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Resolve an explicit, hash-bound selection without silently widening it."""

        if (
            not isinstance(selected_revisions, list)
            or not 1 <= len(selected_revisions) <= 10_000
        ):
            raise PrivateArtifactError("export requires an explicit nonempty revision selection")
        seen: set[tuple[str, str, int]] = set()
        labels: list[dict[str, Any]] = []
        with self.connect() as connection:
            for selected in selected_revisions:
                if not isinstance(selected, dict) or set(selected) != {
                    "source_id", "reviewer_id", "revision", "revision_hash"
                }:
                    raise PrivateArtifactError("export revision selection is invalid")
                source_id = selected["source_id"]
                reviewer_id = selected["reviewer_id"]
                revision = selected["revision"]
                revision_hash = selected["revision_hash"]
                if (
                    not isinstance(source_id, str) or not source_id
                    or not isinstance(reviewer_id, str) or not reviewer_id
                    or isinstance(revision, bool) or not isinstance(revision, int)
                    or revision < 1 or not isinstance(revision_hash, str)
                    or len(revision_hash) != 64
                    or any(char not in "0123456789abcdef" for char in revision_hash)
                ):
                    raise PrivateArtifactError("export revision selection is invalid")
                identity = (source_id, reviewer_id, revision)
                if identity in seen:
                    raise PrivateArtifactError("export revision selection contains duplicates")
                seen.add(identity)
                row = connection.execute(
                    """
                    SELECT source_id, reviewer_id, revision, status,
                           canonical_label_json, revision_hash
                    FROM annotation_revisions
                    WHERE source_id = ? AND reviewer_id = ? AND revision = ?
                    """,
                    identity,
                ).fetchone()
                if (
                    row is None or row["revision_hash"] != revision_hash
                    or row["status"] not in {"submitted", "adjudicated"}
                    or row["canonical_label_json"] is None
                ):
                    raise PrivateArtifactError(
                        "selected annotation revision is missing or changed"
                    )
                labels.append({
                    "source_id": source_id,
                    "reviewer_id": reviewer_id,
                    "revision": revision,
                    "status": row["status"],
                    "canonical_label": json.loads(row["canonical_label_json"]),
                    "revision_hash": revision_hash,
                })
        return sorted(labels, key=lambda value: (
            value["source_id"], value["reviewer_id"], value["revision"]
        ))

    def export_labels(
        self,
        output_root: Path,
        *,
        explicit_consent: bool = False,
        selected_revisions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not explicit_consent:
            raise PrivateArtifactError("workbench export requires explicit consent")
        self.verify_revision_chains()
        ensure_private_directory(output_root)
        with self.connect() as connection:
            run_row = connection.execute(
                "SELECT value FROM meta WHERE key = 'corpus_run_id'"
            ).fetchone()
            if run_row is None:
                raise PrivateArtifactError("workbench export requires an imported corpus run")
            run_id = run_row[0]
        values = self.selected_labels(selected_revisions)
        binding = {
            "corpus_run_id": run_id,
            "labels": values,
            "export_contract": "stillcent.workbench-export/1",
            "workbench_schema_version": SCHEMA_VERSION,
        }
        export_id = object_sha256(binding)[:20]
        export_dir = output_root / export_id
        ensure_private_directory(export_dir)
        labels_path = export_dir / "canonical_labels.jsonl"
        atomic_write_jsonl(labels_path, values)
        manifest = {
            "contract": "stillcent.workbench-export/1",
            "export_id": export_id,
            "corpus_run_id": run_id,
            "workbench_schema_version": SCHEMA_VERSION,
            "label_count": len(values),
            "labels_sha256": file_sha256(labels_path),
        }
        atomic_write_json(export_dir / "manifest.json", manifest)
        return manifest

    def _initialize(self) -> None:
        with self.connect() as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            version_row = connection.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if version_row is not None and version_row[0] != str(SCHEMA_VERSION):
                raise PrivateArtifactError(
                    "workbench schema version requires an explicit migration"
                )
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS corpus_rows(
                    source_id TEXT PRIMARY KEY,
                    record_json TEXT NOT NULL,
                    pool TEXT NOT NULL,
                    operational_class TEXT NOT NULL,
                    event_state TEXT NOT NULL,
                    financial_family TEXT,
                    payment_rail TEXT,
                    sender_template_group TEXT NOT NULL,
                    time_group TEXT NOT NULL,
                    disposition TEXT NOT NULL,
                    selector_action TEXT NOT NULL,
                    timestamp TEXT,
                    review_state TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS corpus_filter_idx
                    ON corpus_rows(pool, operational_class, event_state, review_state);
                CREATE INDEX IF NOT EXISTS corpus_group_idx
                    ON corpus_rows(sender_template_group, time_group);
                CREATE TABLE IF NOT EXISTS annotation_revisions(
                    source_id TEXT NOT NULL REFERENCES corpus_rows(source_id),
                    reviewer_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    canonical_label_json TEXT,
                    created_at_epoch_ms INTEGER NOT NULL,
                    previous_hash TEXT,
                    revision_hash TEXT NOT NULL,
                    PRIMARY KEY(source_id, reviewer_id, revision)
                );
                CREATE TABLE IF NOT EXISTS reveal_events(
                    source_id TEXT NOT NULL REFERENCES corpus_rows(source_id),
                    reviewer_id TEXT NOT NULL,
                    created_at_epoch_ms INTEGER NOT NULL,
                    PRIMARY KEY(source_id, reviewer_id)
                );
                CREATE TABLE IF NOT EXISTS segregation_corrections(
                    source_id TEXT NOT NULL REFERENCES corpus_rows(source_id),
                    revision INTEGER NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    facets_json TEXT NOT NULL,
                    created_at_epoch_ms INTEGER NOT NULL,
                    previous_hash TEXT,
                    correction_hash TEXT NOT NULL,
                    PRIMARY KEY(source_id, revision)
                );
                """
            )
            if version_row is None:
                connection.execute(
                    "INSERT INTO meta(key, value) VALUES('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
        os.chmod(self.database_path, 0o600)


def _verify_revision_rows(annotations: list[sqlite3.Row], corrections: list[sqlite3.Row]) -> None:
    annotation_heads: dict[tuple[str, str], str] = {}
    annotation_revisions: dict[tuple[str, str], int] = {}
    for row in annotations:
        key = (row["source_id"], row["reviewer_id"])
        expected_revision = annotation_revisions.get(key, 0) + 1
        previous_hash = annotation_heads.get(key)
        body = {
            "source_id": row["source_id"],
            "reviewer_id": row["reviewer_id"],
            "revision": row["revision"],
            "status": row["status"],
            "payload": _stored_json(row["payload_json"]),
            "canonical_label": (
                _stored_json(row["canonical_label_json"])
                if row["canonical_label_json"] is not None
                else None
            ),
            "created_at_epoch_ms": row["created_at_epoch_ms"],
            "previous_hash": row["previous_hash"],
        }
        if (
            row["revision"] != expected_revision
            or row["previous_hash"] != previous_hash
            or row["revision_hash"] != object_sha256(body)
        ):
            raise PrivateArtifactError("workbench annotation revision chain is invalid")
        annotation_revisions[key] = row["revision"]
        annotation_heads[key] = row["revision_hash"]

    correction_heads: dict[str, str] = {}
    correction_revisions: dict[str, int] = {}
    for row in corrections:
        source_id = row["source_id"]
        expected_revision = correction_revisions.get(source_id, 0) + 1
        previous_hash = correction_heads.get(source_id)
        body = {
            "source_id": source_id,
            "revision": row["revision"],
            "reviewer_id": row["reviewer_id"],
            "facets": _stored_json(row["facets_json"]),
            "created_at_epoch_ms": row["created_at_epoch_ms"],
            "previous_hash": row["previous_hash"],
        }
        if (
            row["revision"] != expected_revision
            or row["previous_hash"] != previous_hash
            or row["correction_hash"] != object_sha256(body)
        ):
            raise PrivateArtifactError("workbench segregation revision chain is invalid")
        correction_revisions[source_id] = row["revision"]
        correction_heads[source_id] = row["correction_hash"]


def _verify_database_snapshot(path: Path, *, expected_corpus_run_id: str) -> None:
    uri = f"{path.resolve().as_uri()}?mode=ro&immutable=1"
    try:
        with sqlite3.connect(uri, uri=True) as connection:
            connection.row_factory = sqlite3.Row
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise PrivateArtifactError("workbench backup failed integrity validation")
            metadata = dict(connection.execute("SELECT key, value FROM meta").fetchall())
            if metadata.get("schema_version") != str(SCHEMA_VERSION):
                raise PrivateArtifactError("workbench backup schema version is unsupported")
            if metadata.get("corpus_run_id") != expected_corpus_run_id:
                raise PrivateArtifactError("workbench backup belongs to a different corpus run")
            annotations = connection.execute(
                "SELECT * FROM annotation_revisions ORDER BY source_id, reviewer_id, revision"
            ).fetchall()
            corrections = connection.execute(
                "SELECT * FROM segregation_corrections ORDER BY source_id, revision"
            ).fetchall()
    except sqlite3.DatabaseError as exc:
        raise PrivateArtifactError("workbench backup database is invalid") from exc
    _verify_revision_rows(annotations, corrections)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _stored_json(value: str) -> Any:
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise PrivateArtifactError("workbench stored JSON is invalid") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PrivateArtifactError(
            "canonical manifest could not be read for workbench import"
        ) from exc
    if not all(isinstance(row, dict) for row in rows):
        raise PrivateArtifactError("canonical manifest contains a non-object row")
    return rows


def _validate_manifest_record(record: dict[str, Any], corpus_run_id: str) -> None:
    required = {
        "source_id",
        "source",
        "source_metadata",
        "analysis",
        "weak_facets",
        "grouping",
        "pool",
        "provenance",
    }
    if not required <= set(record):
        raise PrivateArtifactError("canonical manifest record is incomplete")
    if record.get("contract") != "stillcent.corpus-record/1":
        raise PrivateArtifactError("canonical manifest record contract is unsupported")
    if (
        not isinstance(record["provenance"], dict)
        or record["provenance"].get("corpus_run_id") != corpus_run_id
    ):
        raise PrivateArtifactError("canonical manifest record has the wrong corpus run")
    source = record.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("body"), str):
        raise PrivateArtifactError("canonical manifest source is invalid")
    grouping = record.get("grouping")
    if not isinstance(grouping, dict) or not {
        "sender_template_group_hash",
        "sender_family_hash",
        "normalized_template_hash",
        "time_group",
    } <= set(grouping):
        raise PrivateArtifactError("canonical manifest grouping is invalid")
    weak = record.get("weak_facets")
    if not isinstance(weak, dict) or not {
        "operational_class",
        "event_state",
        "disposition",
        "selector_action",
    } <= set(weak):
        raise PrivateArtifactError("canonical manifest weak facets are invalid")
    if not isinstance(record.get("source_metadata"), dict):
        raise PrivateArtifactError("canonical manifest source metadata is invalid")
    try:
        Analysis.from_dict(record["analysis"], source=source["body"])
    except (TypeError, ValueError) as exc:
        raise PrivateArtifactError("canonical manifest analysis is invalid") from exc


def _annotation_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "source_id": row["source_id"],
        "reviewer_id": row["reviewer_id"],
        "revision": row["revision"],
        "status": row["status"],
        "payload": json.loads(row["payload_json"]),
        "canonical_label": (
            json.loads(row["canonical_label_json"]) if row["canonical_label_json"] else None
        ),
        "created_at_epoch_ms": row["created_at_epoch_ms"],
        "previous_hash": row["previous_hash"],
        "revision_hash": row["revision_hash"],
    }


def _coverage_rows(rows: list[sqlite3.Row]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for category, state, count in rows:
        item = result.setdefault(category, {"total": 0, "reviewed": 0})
        item["total"] += count
        if state in {"submitted", "adjudicated"}:
            item["reviewed"] += count
    return result
