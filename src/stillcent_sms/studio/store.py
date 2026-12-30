"""Plain local SQLite storage for StillCent Dataset Studio."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..corpus.grouping import canonical_exact_body, normalized_template, sender_family
from ..prefilter import prefilter
from ..provenance import ensure_private_directory, require_private_output
from .categorizer import CATEGORY_SPECS, MACRO_GROUPS, categorize_template
from .tokenizer import validate_extractor_target

STUDIO_SCHEMA_VERSION = "stillcent.dataset-studio-sqlite/1"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    external_id TEXT,
    dataset_origin TEXT NOT NULL DEFAULT 'real_sms',
    source_channel TEXT NOT NULL DEFAULT 'sms',
    source_app_id TEXT,
    source_app_display_name TEXT,
    sender TEXT NOT NULL DEFAULT '',
    sender_family TEXT NOT NULL DEFAULT 'unknown',
    primary_currency TEXT NOT NULL DEFAULT 'INR',
    received_at_iso TEXT NOT NULL DEFAULT '',
    received_month TEXT NOT NULL DEFAULT 'unknown',
    is_from_me INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    canonical_exact_body TEXT NOT NULL,
    normalized_template TEXT NOT NULL,
    template_id TEXT NOT NULL,
    category TEXT NOT NULL,
    macro_group TEXT NOT NULL,
    prefilter_decision TEXT NOT NULL,
    prefilter_reason TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT 'unassigned',
    is_template_representative INTEGER NOT NULL DEFAULT 0,
    archetype TEXT,
    created_at_iso TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS labels (
    source_id TEXT PRIMARY KEY REFERENCES sources(source_id) ON DELETE CASCADE,
    decision TEXT NOT NULL,
    target_json TEXT NOT NULL,
    label_origin TEXT NOT NULL DEFAULT 'human',
    notes TEXT NOT NULL DEFAULT '',
    used_analyzer_prefill INTEGER NOT NULL DEFAULT 0,
    labeled_at_iso TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS label_history (
    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    action TEXT NOT NULL,
    decision TEXT,
    target_json TEXT,
    label_origin TEXT NOT NULL DEFAULT 'human',
    notes TEXT NOT NULL DEFAULT '',
    used_analyzer_prefill INTEGER NOT NULL DEFAULT 0,
    recorded_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    run_id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_path TEXT,
    gguf_sha256 TEXT,
    gguf_size_mb REAL,
    grounding_format TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    split TEXT,
    status TEXT NOT NULL DEFAULT 'completed',
    row_count INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT NOT NULL,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at_iso TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
    row_id TEXT NOT NULL,
    source_id TEXT,
    source_channel TEXT NOT NULL DEFAULT 'sms',
    category TEXT,
    macro_group TEXT,
    gold_decision TEXT,
    predicted_decision TEXT,
    gold_json TEXT,
    predicted_json TEXT,
    raw_output TEXT,
    is_exact_match INTEGER NOT NULL DEFAULT 0,
    is_strict_coord_match INTEGER NOT NULL DEFAULT 0,
    span_offset_error INTEGER NOT NULL DEFAULT 0,
    error_type TEXT,
    reason_code TEXT,
    latency_ms REAL,
    completion_tokens INTEGER,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS studio_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at_iso TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sources_template_id ON sources(template_id);
CREATE INDEX IF NOT EXISTS idx_sources_category ON sources(category);
CREATE INDEX IF NOT EXISTS idx_sources_macro_group ON sources(macro_group);
CREATE INDEX IF NOT EXISTS idx_sources_prefilter_decision ON sources(prefilter_decision);
CREATE INDEX IF NOT EXISTS idx_sources_split ON sources(split);
CREATE INDEX IF NOT EXISTS idx_sources_source_channel ON sources(source_channel);
CREATE INDEX IF NOT EXISTS idx_sources_sender_family ON sources(sender_family);
CREATE INDEX IF NOT EXISTS idx_sources_received_month ON sources(received_month);
CREATE INDEX IF NOT EXISTS idx_sources_dataset_origin ON sources(dataset_origin);
CREATE INDEX IF NOT EXISTS idx_sources_canonical_exact_body ON sources(canonical_exact_body);
CREATE INDEX IF NOT EXISTS idx_labels_decision ON labels(decision);
CREATE INDEX IF NOT EXISTS idx_label_history_source_id ON label_history(source_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_predictions_run_id ON benchmark_predictions(run_id);
CREATE INDEX IF NOT EXISTS idx_benchmark_predictions_error_type
    ON benchmark_predictions(run_id, error_type);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _extract_received_month(timestamp: str) -> str:
    if not timestamp:
        return "unknown"
    text = str(timestamp).strip()
    if not text:
        return "unknown"
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
        return f"{parsed.year:04d}-{parsed.month:02d}"
    except ValueError:
        pass
    if len(text) >= 7 and text[4] == "-" and text[:4].isdigit() and text[5:7].isdigit():
        return text[:7]
    return "unknown"


def _to_optional_json(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _parse_optional_json(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _coerce_optional_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "labeled"}:
            return True
        if lowered in {"false", "0", "no", "unlabeled"}:
            return False
    raise ValueError(f"invalid boolean filter value: {value!r}")


def default_studio_db_path(repo_root: Path) -> Path:
    """Return the default private SQLite path enforced under PRIVATE_DATA/sms_processing/."""
    return require_private_output(
        repo_root,
        repo_root / "PRIVATE_DATA" / "sms_processing" / "studio" / "dataset_studio.sqlite3",
    )


class StudioStore:
    """Plain standard-library SQLite store for Dataset Studio (WAL, FK ON, 0700/0600 perms)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        ensure_private_directory(self.db_path.parent)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._apply_pragmas_and_schema()
        self._enforce_file_permissions()

    def __enter__(self) -> StudioStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                self._conn.close()
                self._enforce_file_permissions()

    def _apply_pragmas_and_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            now = _utc_now_iso()
            self._conn.execute(
                """
                INSERT INTO studio_meta(key, value, updated_at_iso)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO NOTHING
                """,
                ("schema_version", STUDIO_SCHEMA_VERSION, now),
            )
            self._conn.commit()

    def _enforce_file_permissions(self) -> None:
        for candidate in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            if candidate.exists():
                os.chmod(candidate, 0o600)

    def set_meta(self, key: str, value: str) -> None:
        now = _utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO studio_meta(key, value, updated_at_iso)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at_iso = excluded.updated_at_iso
                """,
                (key, value, now),
            )
            self._conn.commit()

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM studio_meta WHERE key = ?",
                (key,),
            ).fetchone()
            return str(row["value"]) if row is not None else None

    def upsert_sources(self, records: Iterable[dict[str, Any]]) -> dict[str, int]:
        """Idempotently insert or update source rows without ever wiping existing labels."""
        now = _utc_now_iso()
        prepared: list[tuple[Any, ...]] = []
        source_ids: list[str] = []

        for rec in records:
            source_id = str(rec["source_id"])
            source_ids.append(source_id)
            text = str(rec.get("text") or "")
            is_from_me = 1 if rec.get("is_from_me") else 0
            source_channel = str(rec.get("source_channel") or "sms")
            sender = str(rec.get("sender") or "")
            s_family = str(rec.get("sender_family") or sender_family(sender))
            received_at_iso = str(rec.get("received_at_iso") or "")
            received_month = str(
                rec.get("received_month") or _extract_received_month(received_at_iso)
            )
            exact_body = str(rec.get("canonical_exact_body") or canonical_exact_body(text))
            norm_tmpl = str(rec.get("normalized_template") or normalized_template(text))
            tmpl_id = str(
                rec.get("template_id")
                or hashlib.sha256(norm_tmpl.encode("utf-8")).hexdigest()[:12]
            )

            if "category" in rec and "macro_group" in rec and rec["category"] and rec["macro_group"]:
                category = str(rec["category"])
                macro_group = str(rec["macro_group"])
            else:
                category, macro_group = categorize_template(
                    norm_tmpl, source_channel=source_channel, raw_text=text
                )

            if "prefilter_decision" in rec and "prefilter_reason" in rec:
                pf_decision = str(rec["prefilter_decision"])
                pf_reason = str(rec["prefilter_reason"])
            elif is_from_me:
                pf_decision = "exclude"
                pf_reason = "outgoing"
            else:
                pf = prefilter(text)
                pf_decision = pf.decision
                pf_reason = pf.reason

            default_split = "excluded_outgoing" if is_from_me else "unassigned"
            split = str(rec.get("split") or default_split)
            if is_from_me:
                split = "excluded_outgoing"

            prepared.append(
                (
                    source_id,
                    rec.get("external_id"),
                    str(rec.get("dataset_origin") or "real_sms"),
                    source_channel,
                    rec.get("source_app_id"),
                    rec.get("source_app_display_name"),
                    sender,
                    s_family,
                    str(rec.get("primary_currency") or "INR").upper(),
                    received_at_iso,
                    received_month,
                    is_from_me,
                    text,
                    exact_body,
                    norm_tmpl,
                    tmpl_id,
                    category,
                    macro_group,
                    pf_decision,
                    pf_reason,
                    split,
                    1 if rec.get("is_template_representative") else 0,
                    rec.get("archetype"),
                    now,
                    now,
                )
            )

        if not prepared:
            return {"inserted": 0, "updated": 0, "total": 0}

        with self._lock:
            existing: set[str] = set()
            chunk_size = 500
            for idx in range(0, len(source_ids), chunk_size):
                chunk = source_ids[idx : idx + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = self._conn.execute(
                    f"SELECT source_id FROM sources WHERE source_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                existing.update(str(r["source_id"]) for r in rows)

            inserted = sum(1 for sid in set(source_ids) if sid not in existing)
            updated = sum(1 for sid in set(source_ids) if sid in existing)

            self._conn.executemany(
                """
                INSERT INTO sources (
                    source_id, external_id, dataset_origin, source_channel,
                    source_app_id, source_app_display_name, sender, sender_family,
                    primary_currency, received_at_iso, received_month, is_from_me,
                    text, canonical_exact_body, normalized_template, template_id,
                    category, macro_group, prefilter_decision, prefilter_reason,
                    split, is_template_representative, archetype,
                    created_at_iso, updated_at_iso
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                ON CONFLICT(source_id) DO UPDATE SET
                    external_id = excluded.external_id,
                    dataset_origin = excluded.dataset_origin,
                    source_channel = excluded.source_channel,
                    source_app_id = excluded.source_app_id,
                    source_app_display_name = excluded.source_app_display_name,
                    sender = excluded.sender,
                    sender_family = excluded.sender_family,
                    primary_currency = excluded.primary_currency,
                    received_at_iso = excluded.received_at_iso,
                    received_month = excluded.received_month,
                    is_from_me = excluded.is_from_me,
                    text = excluded.text,
                    canonical_exact_body = excluded.canonical_exact_body,
                    normalized_template = excluded.normalized_template,
                    template_id = excluded.template_id,
                    category = excluded.category,
                    macro_group = excluded.macro_group,
                    prefilter_decision = excluded.prefilter_decision,
                    prefilter_reason = excluded.prefilter_reason,
                    split = CASE
                        WHEN excluded.is_from_me = 1 THEN 'excluded_outgoing'
                        WHEN sources.split IN ('train', 'val', 'test') THEN sources.split
                        ELSE excluded.split
                    END,
                    archetype = excluded.archetype,
                    updated_at_iso = excluded.updated_at_iso
                """,
                prepared,
            )
            self._refresh_template_representatives_locked()
            self._conn.commit()
            self._enforce_file_permissions()

        return {"inserted": inserted, "updated": updated, "total": len(prepared)}

    def refresh_template_representatives(self) -> None:
        """Ensure exactly one representative row is marked per incoming template_id."""
        with self._lock:
            self._refresh_template_representatives_locked()
            self._conn.commit()

    def _refresh_template_representatives_locked(self) -> None:
        self._conn.execute("UPDATE sources SET is_template_representative = 0")
        self._conn.execute(
            """
            WITH ranked AS (
                SELECT
                    source_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY template_id
                        ORDER BY
                            CASE WHEN prefilter_decision = 'pass' THEN 0 ELSE 1 END,
                            source_id ASC
                    ) AS rn
                FROM sources
                WHERE is_from_me = 0
            )
            UPDATE sources
            SET is_template_representative = 1
            WHERE source_id IN (SELECT source_id FROM ranked WHERE rn = 1)
            """
        )

    def save_label(
        self,
        source_id: str,
        target: dict[str, Any],
        *,
        label_origin: str = "human",
        notes: str = "",
        used_analyzer_prefill: bool = False,
    ) -> dict[str, Any]:
        """Strictly validate and persist a grounded ``stillcent.alert-extractor/2`` label."""
        with self._lock:
            row = self._conn.execute(
                "SELECT source_id, text, primary_currency FROM sources WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown source_id: {source_id}")

            validate_extractor_target(
                target,
                str(row["text"]),
                primary_currency=str(row["primary_currency"] or "INR"),
                enabled_profile_ids=("core-en", "india"),
            )

            decision = str(target["decision"])
            target_json = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            now = _utc_now_iso()
            prefill_int = 1 if used_analyzer_prefill else 0

            existing = self._conn.execute(
                "SELECT labeled_at_iso FROM labels WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            labeled_at = str(existing["labeled_at_iso"]) if existing is not None else now

            self._conn.execute(
                """
                INSERT INTO labels (
                    source_id, decision, target_json, label_origin,
                    notes, used_analyzer_prefill, labeled_at_iso, updated_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    decision = excluded.decision,
                    target_json = excluded.target_json,
                    label_origin = excluded.label_origin,
                    notes = excluded.notes,
                    used_analyzer_prefill = excluded.used_analyzer_prefill,
                    updated_at_iso = excluded.updated_at_iso
                """,
                (
                    source_id,
                    decision,
                    target_json,
                    label_origin,
                    notes,
                    prefill_int,
                    labeled_at,
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO label_history (
                    source_id, action, decision, target_json, label_origin,
                    notes, used_analyzer_prefill, recorded_at_iso
                ) VALUES (?, 'save', ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    decision,
                    target_json,
                    label_origin,
                    notes,
                    prefill_int,
                    now,
                ),
            )
            self._conn.commit()

        return {
            "source_id": source_id,
            "decision": decision,
            "target": json.loads(target_json),
            "label_origin": label_origin,
            "notes": notes,
            "used_analyzer_prefill": bool(used_analyzer_prefill),
            "labeled_at_iso": labeled_at,
            "updated_at_iso": now,
        }

    def delete_label(self, source_id: str) -> bool:
        """Delete a label if present and record the deletion in ``label_history``."""
        with self._lock:
            existing = self._conn.execute(
                "SELECT decision, target_json, label_origin FROM labels WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            if existing is None:
                return False
            now = _utc_now_iso()
            self._conn.execute("DELETE FROM labels WHERE source_id = ?", (source_id,))
            self._conn.execute(
                """
                INSERT INTO label_history (
                    source_id, action, decision, target_json, label_origin,
                    notes, used_analyzer_prefill, recorded_at_iso
                ) VALUES (?, 'delete', ?, ?, ?, '', 0, ?)
                """,
                (
                    source_id,
                    existing["decision"],
                    existing["target_json"],
                    existing["label_origin"],
                    now,
                ),
            )
            self._conn.commit()
            return True

    def get_source(self, source_id: str) -> dict[str, Any] | None:
        """Fetch one source row including its current label and template leverage counts."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    s.*,
                    l.decision AS label_decision,
                    l.target_json AS label_target_json,
                    l.label_origin AS label_origin,
                    l.notes AS label_notes,
                    l.used_analyzer_prefill AS label_used_analyzer_prefill,
                    l.labeled_at_iso AS label_labeled_at_iso,
                    l.updated_at_iso AS label_updated_at_iso,
                    (
                        SELECT COUNT(*) FROM sources s2
                        WHERE s2.template_id = s.template_id AND s2.is_from_me = s.is_from_me
                    ) AS template_row_count,
                    (
                        SELECT COUNT(*) FROM sources s3
                        WHERE s3.template_id = s.template_id
                          AND s3.is_from_me = 0
                          AND s3.prefilter_decision = 'pass'
                    ) AS template_slm_count
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.source_id = ?
                """,
                (source_id,),
            ).fetchone()
            if row is None:
                return None

            label_obj: dict[str, Any] | None = None
            if row["label_target_json"] is not None:
                label_obj = {
                    "source_id": str(row["source_id"]),
                    "decision": str(row["label_decision"]),
                    "target": json.loads(row["label_target_json"]),
                    "label_origin": str(row["label_origin"]),
                    "notes": str(row["label_notes"] or ""),
                    "used_analyzer_prefill": bool(row["label_used_analyzer_prefill"]),
                    "labeled_at_iso": str(row["label_labeled_at_iso"]),
                    "updated_at_iso": str(row["label_updated_at_iso"]),
                }

            return {
                "source_id": str(row["source_id"]),
                "external_id": row["external_id"],
                "dataset_origin": str(row["dataset_origin"]),
                "source_channel": str(row["source_channel"]),
                "source_app_id": row["source_app_id"],
                "source_app_display_name": row["source_app_display_name"],
                "sender": str(row["sender"]),
                "sender_family": str(row["sender_family"]),
                "primary_currency": str(row["primary_currency"]),
                "received_at_iso": str(row["received_at_iso"]),
                "received_month": str(row["received_month"]),
                "is_from_me": bool(row["is_from_me"]),
                "text": str(row["text"]),
                "canonical_exact_body": str(row["canonical_exact_body"]),
                "normalized_template": str(row["normalized_template"]),
                "template_id": str(row["template_id"]),
                "category": str(row["category"]),
                "macro_group": str(row["macro_group"]),
                "prefilter_decision": str(row["prefilter_decision"]),
                "prefilter_reason": str(row["prefilter_reason"]),
                "split": str(row["split"]),
                "is_template_representative": bool(row["is_template_representative"]),
                "archetype": row["archetype"],
                "template_row_count": int(row["template_row_count"]),
                "template_slm_count": int(row["template_slm_count"]),
                "labeled": label_obj is not None,
                "label": label_obj,
            }

    def split_isolation_report(self) -> dict[str, Any]:
        """Verify zero template_id and canonical_exact_body leakage across train/val/test."""
        with self._lock:
            template_overlaps = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT template_id
                        FROM sources
                        WHERE split IN ('train', 'val', 'test')
                        GROUP BY template_id
                        HAVING COUNT(DISTINCT split) > 1
                    )
                    """
                ).fetchone()[0]
            )
            exact_body_overlaps = int(
                self._conn.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT canonical_exact_body
                        FROM sources
                        WHERE split IN ('train', 'val', 'test')
                        GROUP BY canonical_exact_body
                        HAVING COUNT(DISTINCT split) > 1
                    )
                    """
                ).fetchone()[0]
            )
            split_rows = self._conn.execute(
                "SELECT split, COUNT(*) AS cnt FROM sources GROUP BY split"
            ).fetchall()
            counts: dict[str, int] = {
                "train": 0,
                "val": 0,
                "test": 0,
                "unassigned": 0,
                "excluded_outgoing": 0,
            }
            for row in split_rows:
                counts[str(row["split"])] = int(row["cnt"])

        return {
            "ok": template_overlaps == 0 and exact_body_overlaps == 0,
            "template_overlaps": template_overlaps,
            "exact_body_overlaps": exact_body_overlaps,
            "counts": counts,
        }

    def overview_stats(self) -> dict[str, Any]:
        """Compute aggregate-safe Dataset Studio overview KPIs, charts, funnel, and Pareto data."""
        with self._lock:
            kpi_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    SUM(CASE WHEN s.is_from_me = 0 THEN 1 ELSE 0 END) AS incoming_rows,
                    SUM(CASE WHEN s.is_from_me = 1 THEN 1 ELSE 0 END) AS outgoing_rows,
                    COUNT(DISTINCT CASE WHEN s.is_from_me = 0 THEN s.template_id END) AS unique_templates,
                    SUM(CASE WHEN s.is_from_me = 0 AND s.prefilter_decision = 'pass' THEN 1 ELSE 0 END)
                        AS reaches_slm_rows,
                    COUNT(DISTINCT CASE
                        WHEN s.is_from_me = 0 AND s.prefilter_decision = 'pass' THEN s.template_id
                    END) AS reaches_slm_templates,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows,
                    SUM(CASE
                        WHEN l.source_id IS NOT NULL AND s.is_from_me = 0 AND s.prefilter_decision = 'pass'
                        THEN 1 ELSE 0
                    END) AS labeled_slm_rows,
                    COUNT(DISTINCT CASE WHEN l.source_id IS NOT NULL THEN s.template_id END)
                        AS labeled_templates
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                """
            ).fetchone()

            total_rows = int(kpi_row["total_rows"] or 0)
            incoming_rows = int(kpi_row["incoming_rows"] or 0)
            outgoing_rows = int(kpi_row["outgoing_rows"] or 0)
            unique_templates = int(kpi_row["unique_templates"] or 0)
            reaches_slm_rows = int(kpi_row["reaches_slm_rows"] or 0)
            reaches_slm_templates = int(kpi_row["reaches_slm_templates"] or 0)
            labeled_rows = int(kpi_row["labeled_rows"] or 0)
            labeled_slm_rows = int(kpi_row["labeled_slm_rows"] or 0)
            labeled_templates = int(kpi_row["labeled_templates"] or 0)
            dropped_prefilter_rows = max(0, incoming_rows - reaches_slm_rows)
            labeled_coverage_pct = (
                round(100.0 * labeled_slm_rows / reaches_slm_rows, 2) if reaches_slm_rows else 0.0
            )

            # Macro composition (incoming rows)
            macro_rows = self._conn.execute(
                """
                SELECT
                    s.macro_group,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT s.template_id) AS unique_templates,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    COUNT(DISTINCT CASE WHEN s.prefilter_decision = 'pass' THEN s.template_id END)
                        AS reaches_slm_templates,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0
                GROUP BY s.macro_group
                """
            ).fetchall()
            macro_map = {str(r["macro_group"]): r for r in macro_rows}
            macro_composition: list[dict[str, Any]] = []
            for group_id, meta in MACRO_GROUPS.items():
                r = macro_map.get(group_id)
                macro_composition.append(
                    {
                        "macro_group": group_id,
                        "label": meta["label"],
                        "color": meta["color"],
                        "row_count": int(r["row_count"]) if r else 0,
                        "unique_templates": int(r["unique_templates"]) if r else 0,
                        "reaches_slm_rows": int(r["reaches_slm_rows"] or 0) if r else 0,
                        "reaches_slm_templates": int(r["reaches_slm_templates"] or 0) if r else 0,
                        "labeled_rows": int(r["labeled_rows"] or 0) if r else 0,
                    }
                )

            # Category composition (incoming rows)
            cat_rows = self._conn.execute(
                """
                SELECT
                    s.category,
                    s.macro_group,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT s.template_id) AS unique_templates,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    COUNT(DISTINCT CASE WHEN s.prefilter_decision = 'pass' THEN s.template_id END)
                        AS reaches_slm_templates,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0
                GROUP BY s.category, s.macro_group
                ORDER BY row_count DESC, s.category ASC
                """
            ).fetchall()
            category_composition: list[dict[str, Any]] = []
            for r in cat_rows:
                cat_id = str(r["category"])
                spec = CATEGORY_SPECS.get(
                    cat_id,
                    {
                        "macro_group": str(r["macro_group"]),
                        "label": cat_id,
                        "color": "#64748B",
                    },
                )
                category_composition.append(
                    {
                        "category": cat_id,
                        "macro_group": str(r["macro_group"]),
                        "label": spec["label"],
                        "color": spec["color"],
                        "row_count": int(r["row_count"]),
                        "unique_templates": int(r["unique_templates"]),
                        "reaches_slm_rows": int(r["reaches_slm_rows"] or 0),
                        "reaches_slm_templates": int(r["reaches_slm_templates"] or 0),
                        "labeled_rows": int(r["labeled_rows"] or 0),
                    }
                )

            # Splits breakdown
            split_rows = self._conn.execute(
                """
                SELECT
                    s.split,
                    COUNT(*) AS total,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' AND s.is_from_me = 0 THEN 1 ELSE 0 END)
                        AS reaches_slm,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled,
                    SUM(CASE
                        WHEN l.source_id IS NOT NULL AND s.prefilter_decision = 'pass' AND s.is_from_me = 0
                        THEN 1 ELSE 0
                    END) AS labeled_slm,
                    COUNT(DISTINCT s.template_id) AS unique_templates
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                GROUP BY s.split
                """
            ).fetchall()
            splits: dict[str, dict[str, int]] = {
                name: {
                    "total": 0,
                    "reaches_slm": 0,
                    "labeled": 0,
                    "labeled_slm": 0,
                    "unique_templates": 0,
                }
                for name in ("train", "val", "test", "unassigned", "excluded_outgoing")
            }
            for r in split_rows:
                splits[str(r["split"])] = {
                    "total": int(r["total"]),
                    "reaches_slm": int(r["reaches_slm"] or 0),
                    "labeled": int(r["labeled"] or 0),
                    "labeled_slm": int(r["labeled_slm"] or 0),
                    "unique_templates": int(r["unique_templates"] or 0),
                }

            # Funnel stages
            unlabeled_slm_rows = max(0, reaches_slm_rows - labeled_slm_rows)
            funnel: list[dict[str, Any]] = [
                {"stage": "total", "label": "All Rows", "count": total_rows, "filter": {}},
                {
                    "stage": "incoming",
                    "label": "Incoming",
                    "count": incoming_rows,
                    "filter": {},
                },
                {
                    "stage": "dropped_prefilter",
                    "label": "Dropped by Prefilter",
                    "count": dropped_prefilter_rows,
                    "filter": {"prefilter_decision": "exclude"},
                },
                {
                    "stage": "reaches_slm",
                    "label": "Reaches SLM",
                    "count": reaches_slm_rows,
                    "filter": {"prefilter_decision": "pass"},
                },
                {
                    "stage": "labeled_train",
                    "label": "Labeled · Train",
                    "count": splits["train"]["labeled"],
                    "filter": {"split": "train", "labeled": "true"},
                },
                {
                    "stage": "labeled_val",
                    "label": "Labeled · Val",
                    "count": splits["val"]["labeled"],
                    "filter": {"split": "val", "labeled": "true"},
                },
                {
                    "stage": "labeled_test",
                    "label": "Labeled · Test",
                    "count": splits["test"]["labeled"],
                    "filter": {"split": "test", "labeled": "true"},
                },
                {
                    "stage": "unlabeled_slm",
                    "label": "Unlabeled (Reaches SLM)",
                    "count": unlabeled_slm_rows,
                    "filter": {"prefilter_decision": "pass", "labeled": "false"},
                },
            ]

            # Template Pareto curve (incoming rows)
            tmpl_counts = self._conn.execute(
                """
                SELECT
                    template_id,
                    COUNT(*) AS row_count,
                    SUM(CASE WHEN prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS slm_count
                FROM sources
                WHERE is_from_me = 0
                GROUP BY template_id
                ORDER BY row_count DESC, template_id ASC
                """
            ).fetchall()
            pareto_points: list[dict[str, Any]] = []
            total_tmpls = len(tmpl_counts)
            if total_tmpls > 0:
                sample_ranks = sorted(
                    {
                        r
                        for r in (
                            1,
                            2,
                            5,
                            10,
                            20,
                            30,
                            50,
                            75,
                            100,
                            150,
                            200,
                            300,
                            500,
                            750,
                            1000,
                            1500,
                            2000,
                            total_tmpls,
                        )
                        if 1 <= r <= total_tmpls
                    }
                )
                cum_rows = 0
                cum_slm = 0
                sample_set = set(sample_ranks)
                for rank_idx, row in enumerate(tmpl_counts, start=1):
                    cum_rows += int(row["row_count"])
                    cum_slm += int(row["slm_count"] or 0)
                    if rank_idx in sample_set:
                        pareto_points.append(
                            {
                                "rank": rank_idx,
                                "templates": rank_idx,
                                "cumulative_rows": cum_rows,
                                "coverage_pct": round(
                                    100.0 * cum_rows / max(1, incoming_rows), 2
                                ),
                                "slm_cumulative_rows": cum_slm,
                                "slm_coverage_pct": round(
                                    100.0 * cum_slm / max(1, reaches_slm_rows), 2
                                )
                                if reaches_slm_rows
                                else 0.0,
                            }
                        )

            per_category_templates = sorted(
                [
                    {
                        "category": item["category"],
                        "macro_group": item["macro_group"],
                        "label": item["label"],
                        "color": item["color"],
                        "unique_templates": item["unique_templates"],
                        "reaches_slm_templates": item["reaches_slm_templates"],
                        "row_count": item["row_count"],
                    }
                    for item in category_composition
                ],
                key=lambda x: (-x["unique_templates"], x["category"]),
            )

            # Channels breakdown
            channel_rows = self._conn.execute(
                """
                SELECT
                    s.source_channel,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT s.template_id) AS unique_templates,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0
                GROUP BY s.source_channel
                ORDER BY row_count DESC, s.source_channel ASC
                """
            ).fetchall()
            channels = [
                {
                    "source_channel": str(r["source_channel"]),
                    "row_count": int(r["row_count"]),
                    "unique_templates": int(r["unique_templates"]),
                    "reaches_slm_rows": int(r["reaches_slm_rows"] or 0),
                    "labeled_rows": int(r["labeled_rows"] or 0),
                }
                for r in channel_rows
            ]

            # Top 15 senders
            sender_rows = self._conn.execute(
                """
                SELECT
                    s.sender_family,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT s.template_id) AS unique_templates,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0
                GROUP BY s.sender_family
                ORDER BY row_count DESC, s.sender_family ASC
                LIMIT 15
                """
            ).fetchall()
            top_senders = [
                {
                    "sender_family": str(r["sender_family"]),
                    "row_count": int(r["row_count"]),
                    "unique_templates": int(r["unique_templates"]),
                    "reaches_slm_rows": int(r["reaches_slm_rows"] or 0),
                    "labeled_rows": int(r["labeled_rows"] or 0),
                }
                for r in sender_rows
            ]

            # Timeline (YYYY-MM)
            timeline_rows = self._conn.execute(
                """
                SELECT
                    s.received_month,
                    COUNT(*) AS row_count,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0 AND s.received_month != 'unknown'
                GROUP BY s.received_month
                ORDER BY s.received_month ASC
                """
            ).fetchall()
            timeline = [
                {
                    "received_month": str(r["received_month"]),
                    "row_count": int(r["row_count"]),
                    "reaches_slm_rows": int(r["reaches_slm_rows"] or 0),
                    "labeled_rows": int(r["labeled_rows"] or 0),
                }
                for r in timeline_rows
            ]

            # Dataset origins breakdown
            origin_rows = self._conn.execute(
                """
                SELECT
                    s.dataset_origin,
                    COUNT(*) AS row_count,
                    COUNT(DISTINCT s.template_id) AS unique_templates,
                    SUM(CASE WHEN s.prefilter_decision = 'pass' THEN 1 ELSE 0 END) AS reaches_slm_rows,
                    SUM(CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                WHERE s.is_from_me = 0
                GROUP BY s.dataset_origin
                ORDER BY row_count DESC, s.dataset_origin ASC
                """
            ).fetchall()
            dataset_origins = [
                {
                    "dataset_origin": str(r["dataset_origin"]),
                    "row_count": int(r["row_count"]),
                    "unique_templates": int(r["unique_templates"]),
                    "reaches_slm_rows": int(r["reaches_slm_rows"] or 0),
                    "labeled_rows": int(r["labeled_rows"] or 0),
                }
                for r in origin_rows
            ]

            split_isolation = self.split_isolation_report()

        kpis = {
            "total_rows": total_rows,
            "incoming_rows": incoming_rows,
            "outgoing_rows": outgoing_rows,
            "unique_templates": unique_templates,
            "reaches_slm_rows": reaches_slm_rows,
            "reaches_slm_templates": reaches_slm_templates,
            "labeled_rows": labeled_rows,
            "labeled_slm_rows": labeled_slm_rows,
            "labeled_templates": labeled_templates,
            "labeled_coverage_pct": labeled_coverage_pct,
        }
        return {
            **kpis,
            "kpis": kpis,
            "macro_composition": macro_composition,
            "category_composition": category_composition,
            "funnel": funnel,
            "template_pareto": {
                "points": pareto_points,
                "per_category_templates": per_category_templates,
            },
            "channels": channels,
            "top_senders": top_senders,
            "timeline": timeline,
            "dataset_origins": dataset_origins,
            "splits": splits,
            "split_isolation": split_isolation,
        }

    def query_sources(
        self,
        *,
        macro_group: str | None = None,
        category: str | None = None,
        prefilter_decision: str | None = None,
        split: str | None = None,
        source_channel: str | None = None,
        sender_family: str | None = None,
        received_month: str | None = None,
        dataset_origin: str | None = None,
        labeled: bool | str | None = None,
        representatives_only: bool | str = False,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Filter and paginate source rows with template leverage counts and label metadata."""
        clauses: list[str] = []
        params: list[Any] = []

        if macro_group:
            clauses.append("s.macro_group = ?")
            params.append(macro_group)
        if category:
            clauses.append("s.category = ?")
            params.append(category)
        if prefilter_decision:
            clauses.append("s.prefilter_decision = ?")
            params.append(prefilter_decision)
        if split:
            clauses.append("s.split = ?")
            params.append(split)
        if source_channel:
            clauses.append("s.source_channel = ?")
            params.append(source_channel)
        if sender_family:
            clauses.append("s.sender_family = ?")
            params.append(sender_family)
        if received_month:
            clauses.append("s.received_month = ?")
            params.append(received_month)
        if dataset_origin:
            clauses.append("s.dataset_origin = ?")
            params.append(dataset_origin)

        labeled_flag = _coerce_optional_bool(labeled)
        if labeled_flag is True:
            clauses.append("l.source_id IS NOT NULL")
        elif labeled_flag is False:
            clauses.append("l.source_id IS NULL")

        rep_flag = _coerce_optional_bool(representatives_only)
        if rep_flag:
            clauses.append("s.is_template_representative = 1")

        if search and search.strip():
            needle = f"%{search.strip()}%"
            clauses.append(
                "(s.text LIKE ? COLLATE NOCASE OR s.sender LIKE ? COLLATE NOCASE "
                "OR s.sender_family LIKE ? COLLATE NOCASE OR s.source_id LIKE ? COLLATE NOCASE "
                "OR s.category LIKE ? COLLATE NOCASE)"
            )
            params.extend([needle, needle, needle, needle, needle])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))

        with self._lock:
            total = int(
                self._conn.execute(
                    f"""
                    SELECT COUNT(*)
                    FROM sources s
                    LEFT JOIN labels l ON l.source_id = s.source_id
                    {where_sql}
                    """,
                    params,
                ).fetchone()[0]
            )

            rows = self._conn.execute(
                f"""
                WITH tmpl_stats AS (
                    SELECT
                        template_id,
                        is_from_me,
                        COUNT(*) AS template_row_count,
                        SUM(CASE WHEN is_from_me = 0 AND prefilter_decision = 'pass' THEN 1 ELSE 0 END)
                            AS template_slm_count
                    FROM sources
                    GROUP BY template_id, is_from_me
                )
                SELECT
                    s.source_id,
                    s.external_id,
                    s.dataset_origin,
                    s.source_channel,
                    s.source_app_id,
                    s.source_app_display_name,
                    s.sender,
                    s.sender_family,
                    s.primary_currency,
                    s.received_at_iso,
                    s.received_month,
                    s.is_from_me,
                    s.text,
                    s.template_id,
                    s.category,
                    s.macro_group,
                    s.prefilter_decision,
                    s.prefilter_reason,
                    s.split,
                    s.is_template_representative,
                    s.archetype,
                    COALESCE(ts.template_row_count, 1) AS template_row_count,
                    COALESCE(ts.template_slm_count, 0) AS template_slm_count,
                    CASE WHEN l.source_id IS NOT NULL THEN 1 ELSE 0 END AS labeled,
                    l.decision AS label_decision,
                    l.label_origin AS label_origin
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                LEFT JOIN tmpl_stats ts
                    ON ts.template_id = s.template_id AND ts.is_from_me = s.is_from_me
                {where_sql}
                ORDER BY template_row_count DESC, s.received_at_iso DESC, s.source_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

        items = [
            {
                "source_id": str(r["source_id"]),
                "external_id": r["external_id"],
                "dataset_origin": str(r["dataset_origin"]),
                "source_channel": str(r["source_channel"]),
                "source_app_id": r["source_app_id"],
                "source_app_display_name": r["source_app_display_name"],
                "sender": str(r["sender"]),
                "sender_family": str(r["sender_family"]),
                "primary_currency": str(r["primary_currency"]),
                "received_at_iso": str(r["received_at_iso"]),
                "received_month": str(r["received_month"]),
                "is_from_me": bool(r["is_from_me"]),
                "text": str(r["text"]),
                "template_id": str(r["template_id"]),
                "category": str(r["category"]),
                "macro_group": str(r["macro_group"]),
                "prefilter_decision": str(r["prefilter_decision"]),
                "prefilter_reason": str(r["prefilter_reason"]),
                "split": str(r["split"]),
                "is_template_representative": bool(r["is_template_representative"]),
                "archetype": r["archetype"],
                "template_row_count": int(r["template_row_count"]),
                "template_slm_count": int(r["template_slm_count"]),
                "labeled": bool(r["labeled"]),
                "label_decision": r["label_decision"],
                "label_origin": r["label_origin"],
            }
            for r in rows
        ]
        return {
            "total": total,
            "items": items,
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def query_slice_rows(
        self,
        *,
        macro_group: str | None = None,
        category: str | None = None,
        split: str | None = None,
        source_channel: str | None = None,
        sender_family: str | None = None,
        received_month: str | None = None,
        dataset_origin: str | None = None,
        labeled: bool | str | None = None,
        representatives_only: bool | str = False,
        search: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Query SLM-eligible rows for a slice while reporting skipped prefilter-excluded rows."""
        base_clauses: list[str] = []
        base_params: list[Any] = []

        if macro_group:
            base_clauses.append("s.macro_group = ?")
            base_params.append(macro_group)
        if category:
            base_clauses.append("s.category = ?")
            base_params.append(category)
        if split:
            base_clauses.append("s.split = ?")
            base_params.append(split)
        if source_channel:
            base_clauses.append("s.source_channel = ?")
            base_params.append(source_channel)
        if sender_family:
            base_clauses.append("s.sender_family = ?")
            base_params.append(sender_family)
        if received_month:
            base_clauses.append("s.received_month = ?")
            base_params.append(received_month)
        if dataset_origin:
            base_clauses.append("s.dataset_origin = ?")
            base_params.append(dataset_origin)

        labeled_flag = _coerce_optional_bool(labeled)
        if labeled_flag is True:
            base_clauses.append("l.source_id IS NOT NULL")
        elif labeled_flag is False:
            base_clauses.append("l.source_id IS NULL")

        rep_flag = _coerce_optional_bool(representatives_only)
        if rep_flag:
            base_clauses.append("s.is_template_representative = 1")

        if search and search.strip():
            needle = f"%{search.strip()}%"
            base_clauses.append(
                "(s.text LIKE ? COLLATE NOCASE OR s.sender LIKE ? COLLATE NOCASE "
                "OR s.sender_family LIKE ? COLLATE NOCASE OR s.source_id LIKE ? COLLATE NOCASE "
                "OR s.category LIKE ? COLLATE NOCASE)"
            )
            base_params.extend([needle, needle, needle, needle, needle])

        base_where = f"WHERE {' AND '.join(base_clauses)}" if base_clauses else ""
        eligible_clauses = [*base_clauses, "s.is_from_me = 0", "s.prefilter_decision = 'pass'"]
        eligible_where = f"WHERE {' AND '.join(eligible_clauses)}"

        limit_sql = ""
        query_params = list(base_params)
        if limit is not None:
            safe_limit = max(1, int(limit))
            limit_sql = "LIMIT ?"
            query_params.append(safe_limit)

        with self._lock:
            counts_row = self._conn.execute(
                f"""
                SELECT
                    COUNT(*) AS matched_total,
                    SUM(CASE WHEN s.is_from_me = 0 AND s.prefilter_decision = 'pass' THEN 1 ELSE 0 END)
                        AS eligible_count
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                {base_where}
                """,
                base_params,
            ).fetchone()
            matched_total = int(counts_row["matched_total"] or 0)
            eligible_count = int(counts_row["eligible_count"] or 0)
            skipped_excluded_count = max(0, matched_total - eligible_count)

            rows = self._conn.execute(
                f"""
                WITH tmpl_stats AS (
                    SELECT
                        template_id,
                        is_from_me,
                        COUNT(*) AS template_row_count
                    FROM sources
                    GROUP BY template_id, is_from_me
                )
                SELECT
                    s.source_id,
                    s.external_id,
                    s.dataset_origin,
                    s.source_channel,
                    s.source_app_id,
                    s.source_app_display_name,
                    s.sender,
                    s.sender_family,
                    s.primary_currency,
                    s.received_at_iso,
                    s.received_month,
                    s.is_from_me,
                    s.text,
                    s.template_id,
                    s.category,
                    s.macro_group,
                    s.prefilter_decision,
                    s.prefilter_reason,
                    s.split,
                    s.is_template_representative,
                    s.archetype,
                    COALESCE(ts.template_row_count, 1) AS template_row_count,
                    l.decision AS label_decision,
                    l.target_json AS label_target_json,
                    l.label_origin AS label_origin
                FROM sources s
                LEFT JOIN labels l ON l.source_id = s.source_id
                LEFT JOIN tmpl_stats ts
                    ON ts.template_id = s.template_id AND ts.is_from_me = s.is_from_me
                {eligible_where}
                ORDER BY template_row_count DESC, s.received_at_iso DESC, s.source_id ASC
                {limit_sql}
                """,
                query_params,
            ).fetchall()

        items = [
            {
                "source_id": str(r["source_id"]),
                "external_id": r["external_id"],
                "dataset_origin": str(r["dataset_origin"]),
                "source_channel": str(r["source_channel"]),
                "source_app_id": r["source_app_id"],
                "source_app_display_name": r["source_app_display_name"],
                "sender": str(r["sender"]),
                "sender_family": str(r["sender_family"]),
                "primary_currency": str(r["primary_currency"]),
                "received_at_iso": str(r["received_at_iso"]),
                "received_month": str(r["received_month"]),
                "is_from_me": bool(r["is_from_me"]),
                "text": str(r["text"]),
                "template_id": str(r["template_id"]),
                "category": str(r["category"]),
                "macro_group": str(r["macro_group"]),
                "prefilter_decision": str(r["prefilter_decision"]),
                "prefilter_reason": str(r["prefilter_reason"]),
                "split": str(r["split"]),
                "is_template_representative": bool(r["is_template_representative"]),
                "archetype": r["archetype"],
                "labeled": r["label_target_json"] is not None,
                "gold": json.loads(r["label_target_json"])
                if r["label_target_json"] is not None
                else None,
                "label": (
                    {
                        "source_id": str(r["source_id"]),
                        "decision": str(r["label_decision"]),
                        "target": json.loads(r["label_target_json"]),
                        "label_origin": str(r["label_origin"]),
                    }
                    if r["label_target_json"] is not None
                    else None
                ),
            }
            for r in rows
        ]
        return {
            "eligible_count": eligible_count,
            "skipped_excluded_count": skipped_excluded_count,
            "items": items,
        }

    def iter_labeled_rows(
        self,
        *,
        split: str | None = None,
        include_prefilter_excluded: bool = False,
    ) -> list[dict[str, Any]]:
        """Return labeled incoming rows with parsed ``gold`` dict and metadata."""
        clauses = ["s.is_from_me = 0", "s.split != 'excluded_outgoing'"]
        params: list[Any] = []
        if split is not None:
            clauses.append("s.split = ?")
            params.append(split)
        if not include_prefilter_excluded:
            clauses.append("s.prefilter_decision = 'pass'")

        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT
                    s.source_id,
                    s.external_id,
                    s.dataset_origin,
                    s.source_channel,
                    s.source_app_id,
                    s.source_app_display_name,
                    s.sender,
                    s.sender_family,
                    s.primary_currency,
                    s.received_at_iso,
                    s.received_month,
                    s.text,
                    s.template_id,
                    s.category,
                    s.macro_group,
                    s.prefilter_decision,
                    s.prefilter_reason,
                    s.split,
                    s.archetype,
                    l.decision,
                    l.target_json,
                    l.label_origin,
                    l.notes,
                    l.used_analyzer_prefill,
                    l.labeled_at_iso,
                    l.updated_at_iso
                FROM sources s
                INNER JOIN labels l ON l.source_id = s.source_id
                WHERE {where_sql}
                ORDER BY s.source_id ASC
                """,
                params,
            ).fetchall()

        return [
            {
                "source_id": str(r["source_id"]),
                "external_id": r["external_id"],
                "dataset_origin": str(r["dataset_origin"]),
                "source_channel": str(r["source_channel"]),
                "source_app_id": r["source_app_id"],
                "source_app_display_name": r["source_app_display_name"],
                "sender": str(r["sender"]),
                "sender_family": str(r["sender_family"]),
                "primary_currency": str(r["primary_currency"]),
                "received_at_iso": str(r["received_at_iso"]),
                "received_month": str(r["received_month"]),
                "text": str(r["text"]),
                "template_id": str(r["template_id"]),
                "category": str(r["category"]),
                "macro_group": str(r["macro_group"]),
                "prefilter_decision": str(r["prefilter_decision"]),
                "prefilter_reason": str(r["prefilter_reason"]),
                "split": str(r["split"]),
                "archetype": r["archetype"],
                "decision": str(r["decision"]),
                "gold": json.loads(r["target_json"]),
                "label_origin": str(r["label_origin"]),
                "notes": str(r["notes"] or ""),
                "used_analyzer_prefill": bool(r["used_analyzer_prefill"]),
                "labeled_at_iso": str(r["labeled_at_iso"]),
                "updated_at_iso": str(r["updated_at_iso"]),
            }
            for r in rows
        ]

    def save_benchmark_run(
        self,
        run: dict[str, Any],
        predictions: list[dict[str, Any]],
    ) -> str:
        """Persist a benchmark run and all per-row predictions atomically."""
        run_id = str(run.get("run_id") or uuid.uuid4())
        metrics = run.get("metrics") or {}
        config = run.get("config") or {}
        gguf_size_mb = run.get("gguf_size_mb")
        if gguf_size_mb is None and isinstance(metrics, dict):
            eff = metrics.get("efficiency")
            if isinstance(eff, dict):
                gguf_size_mb = eff.get("gguf_size_mb")

        grounding_format = str(
            run.get("grounding_format") or run.get("format") or "format_a_offsets"
        )
        dataset_source = str(run.get("dataset_source") or run.get("source") or "studio-test")
        row_count = int(
            run["row_count"] if run.get("row_count") is not None else len(predictions)
        )
        created_at_iso = str(run.get("created_at_iso") or _utc_now_iso())

        pred_rows = [
            (
                run_id,
                str(pred.get("row_id") or pred.get("source_id") or ""),
                pred.get("source_id"),
                str(pred.get("source_channel") or "sms"),
                pred.get("category"),
                pred.get("macro_group"),
                pred.get("gold_decision"),
                pred.get("predicted_decision"),
                _to_optional_json(pred.get("gold") if "gold" in pred else pred.get("gold_json")),
                _to_optional_json(
                    pred.get("predicted") if "predicted" in pred else pred.get("predicted_json")
                ),
                pred.get("raw_output"),
                1 if pred.get("is_exact_match") else 0,
                1 if pred.get("is_strict_coord_match") else 0,
                1 if pred.get("span_offset_error") else 0,
                pred.get("error_type"),
                pred.get("reason_code"),
                pred.get("latency_ms"),
                pred.get("completion_tokens"),
                _to_optional_json(pred.get("details") if "details" in pred else {}) or "{}",
            )
            for pred in predictions
        ]

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_id, model_name, model_path, gguf_sha256, gguf_size_mb,
                    grounding_format, dataset_source, split, status, row_count,
                    metrics_json, config_json, created_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    model_path = excluded.model_path,
                    gguf_sha256 = excluded.gguf_sha256,
                    gguf_size_mb = excluded.gguf_size_mb,
                    grounding_format = excluded.grounding_format,
                    dataset_source = excluded.dataset_source,
                    split = excluded.split,
                    status = excluded.status,
                    row_count = excluded.row_count,
                    metrics_json = excluded.metrics_json,
                    config_json = excluded.config_json,
                    created_at_iso = excluded.created_at_iso
                """,
                (
                    run_id,
                    str(run.get("model_name") or "unknown"),
                    run.get("model_path") or run.get("gguf_path"),
                    run.get("gguf_sha256") or run.get("model_sha256"),
                    float(gguf_size_mb) if gguf_size_mb is not None else None,
                    grounding_format,
                    dataset_source,
                    run.get("split"),
                    str(run.get("status") or "completed"),
                    row_count,
                    json.dumps(metrics, ensure_ascii=False, separators=(",", ":")),
                    json.dumps(config, ensure_ascii=False, separators=(",", ":")),
                    created_at_iso,
                ),
            )
            self._conn.execute("DELETE FROM benchmark_predictions WHERE run_id = ?", (run_id,))
            if pred_rows:
                self._conn.executemany(
                    """
                    INSERT INTO benchmark_predictions (
                        run_id, row_id, source_id, source_channel, category, macro_group,
                        gold_decision, predicted_decision, gold_json, predicted_json,
                        raw_output, is_exact_match, is_strict_coord_match, span_offset_error,
                        error_type, reason_code, latency_ms, completion_tokens, details_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    pred_rows,
                )
            self._conn.commit()

        return run_id

    def _hydrate_benchmark_run(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": str(row["run_id"]),
            "model_name": str(row["model_name"]),
            "model_path": row["model_path"],
            "gguf_sha256": row["gguf_sha256"],
            "gguf_size_mb": row["gguf_size_mb"],
            "grounding_format": str(row["grounding_format"]),
            "dataset_source": str(row["dataset_source"]),
            "split": row["split"],
            "status": str(row["status"]),
            "row_count": int(row["row_count"]),
            "metrics": json.loads(row["metrics_json"]),
            "config": json.loads(row["config_json"]),
            "created_at_iso": str(row["created_at_iso"]),
        }

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        """List saved benchmark runs, newest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at_iso DESC, run_id ASC"
            ).fetchall()
        return [self._hydrate_benchmark_run(r) for r in rows]

    def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single saved benchmark run by ``run_id``."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM benchmark_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return self._hydrate_benchmark_run(row) if row is not None else None

    def get_benchmark_errors(
        self,
        run_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Paginate mispredicted/failed rows for a benchmark run."""
        safe_limit = max(1, min(int(limit), 500))
        safe_offset = max(0, int(offset))

        clauses = ["p.run_id = ?", "(p.is_exact_match = 0 OR p.error_type IS NOT NULL)"]
        params: list[Any] = [run_id]
        if error_type:
            clauses.append("p.error_type = ?")
            params.append(error_type)
        where_sql = " AND ".join(clauses)

        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) FROM benchmark_predictions p WHERE {where_sql}",
                    params,
                ).fetchone()[0]
            )
            type_rows = self._conn.execute(
                """
                SELECT COALESCE(error_type, 'mismatch') AS err_kind, COUNT(*) AS cnt
                FROM benchmark_predictions
                WHERE run_id = ? AND (is_exact_match = 0 OR error_type IS NOT NULL)
                GROUP BY err_kind
                ORDER BY cnt DESC, err_kind ASC
                """,
                (run_id,),
            ).fetchall()
            error_type_counts = {str(r["err_kind"]): int(r["cnt"]) for r in type_rows}

            rows = self._conn.execute(
                f"""
                SELECT
                    p.*,
                    s.text AS source_text
                FROM benchmark_predictions p
                LEFT JOIN sources s ON s.source_id = p.source_id
                WHERE {where_sql}
                ORDER BY p.prediction_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, safe_limit, safe_offset],
            ).fetchall()

        items = [
            {
                "prediction_id": int(r["prediction_id"]),
                "run_id": str(r["run_id"]),
                "row_id": str(r["row_id"]),
                "source_id": r["source_id"],
                "source_channel": str(r["source_channel"]),
                "category": r["category"],
                "macro_group": r["macro_group"],
                "text": r["source_text"],
                "gold_decision": r["gold_decision"],
                "predicted_decision": r["predicted_decision"],
                "gold": _parse_optional_json(r["gold_json"]),
                "predicted": _parse_optional_json(r["predicted_json"]),
                "raw_output": r["raw_output"],
                "is_exact_match": bool(r["is_exact_match"]),
                "is_strict_coord_match": bool(r["is_strict_coord_match"]),
                "span_offset_error": bool(r["span_offset_error"]),
                "error_type": r["error_type"],
                "reason_code": r["reason_code"],
                "latency_ms": r["latency_ms"],
                "completion_tokens": r["completion_tokens"],
                "details": _parse_optional_json(r["details_json"]) or {},
            }
            for r in rows
        ]
        return {
            "run_id": run_id,
            "total": total,
            "items": items,
            "limit": safe_limit,
            "offset": safe_offset,
            "error_type_counts": error_type_counts,
        }
