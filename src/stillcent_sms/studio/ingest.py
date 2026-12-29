"""Ingestion, template-disjoint stratified splitting, and Google Colab JSONL export."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..analyzer import ANALYSIS_CONTRACT_V3, DeterministicSmsAnalyzer
from ..corpus.grouping import canonical_exact_body, normalized_template, sender_family
from ..currency import CurrencyContext
from ..extractor import build_extractor_input
from ..prefilter import prefilter
from ..provenance import (
    atomic_write_json,
    atomic_write_jsonl,
    ensure_private_directory,
    file_sha256,
    object_sha256,
    require_private_output,
)
from .categorizer import categorize_template
from .store import StudioStore, _extract_received_month

_FALLBACK_FORMAT_B_PROMPT = (
    "stillcent.extractor-prompt-text-only/1\n\n"
    "You are a strict local financial alert extractor. Classify the exact SMS or canonical "
    "notification message and return exactly one JSON object with decision none, abstain, or "
    "posted. For posted transactions, every evidence field MUST be the exact verbatim substring "
    "copied from message (without start_scalar/end_scalar integer offsets)."
)

_FORMAT_ALIASES = {
    "format_a": "format_a",
    "format_a_offsets": "format_a",
    "a": "format_a",
    "format_b": "format_b",
    "format_b_text_only": "format_b",
    "b": "format_b",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _load_sms_rows(sms_json_path: Path) -> list[dict[str, Any]]:
    raw = sms_json_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if sms_json_path.suffix.lower() == ".jsonl" or (raw.startswith("{") and "\n" in raw):
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    data = json.loads(raw)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        return data["messages"]
    raise ValueError("SMS JSON input must be a JSON array or JSONL of message objects")


def ingest_sms_json(
    store: StudioStore,
    sms_json_path: Path,
    *,
    primary_currency: str = "INR",
) -> dict[str, Any]:
    """Ingest raw SMS export JSON into ``StudioStore`` with template collapse & categorization."""
    rows = _load_sms_rows(Path(sms_json_path))
    prepared: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    incoming_count = 0
    outgoing_count = 0
    passes_prefilter = 0
    templates: set[str] = set()

    for idx, row in enumerate(rows):
        is_from_me = bool(row.get("is_from_me"))
        text = str(row.get("text") or "")
        sender = str(row.get("sender") or "")
        received_at = str(row.get("date") or row.get("received_at_iso") or "")
        raw_id = row.get("id")
        external_id = str(raw_id) if raw_id is not None and str(raw_id).strip() else None

        if external_id is not None:
            candidate_id = f"sms:{external_id}"
            if candidate_id in seen_ids:
                digest = hashlib.sha256(
                    f"{idx}\0{external_id}\0{sender}\0{received_at}\0{text}".encode("utf-8")
                ).hexdigest()[:12]
                source_id = f"sms:{external_id}:{digest}"
            else:
                source_id = candidate_id
        else:
            digest = hashlib.sha256(
                f"{idx}\0{sender}\0{received_at}\0{text}".encode("utf-8")
            ).hexdigest()[:16]
            source_id = f"sms:{digest}"
        seen_ids.add(source_id)

        exact_body = canonical_exact_body(text)
        tmpl = normalized_template(text)
        tmpl_id = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()[:12]
        s_family = sender_family(sender)
        received_month = _extract_received_month(received_at)

        if is_from_me:
            outgoing_count += 1
            pf_decision = "exclude"
            pf_reason = "outgoing"
            category, macro_group = categorize_template(tmpl, source_channel="sms", raw_text=text)
            split = "excluded_outgoing"
        else:
            incoming_count += 1
            templates.add(tmpl_id)
            pf = prefilter(text)
            pf_decision = pf.decision
            pf_reason = pf.reason
            if pf_decision == "pass":
                passes_prefilter += 1
            category, macro_group = categorize_template(tmpl, source_channel="sms", raw_text=text)
            split = "unassigned"

        prepared.append(
            {
                "source_id": source_id,
                "external_id": external_id,
                "dataset_origin": "real_sms",
                "source_channel": "sms",
                "source_app_id": None,
                "source_app_display_name": None,
                "sender": sender,
                "sender_family": s_family,
                "primary_currency": primary_currency.upper(),
                "received_at_iso": received_at,
                "received_month": received_month,
                "is_from_me": is_from_me,
                "text": text,
                "canonical_exact_body": exact_body,
                "normalized_template": tmpl,
                "template_id": tmpl_id,
                "category": category,
                "macro_group": macro_group,
                "prefilter_decision": pf_decision,
                "prefilter_reason": pf_reason,
                "split": split,
                "archetype": None,
            }
        )

    upsert_summary = store.upsert_sources(prepared)
    return {
        "dataset_origin": "real_sms",
        "total_read": len(rows),
        "inserted": upsert_summary["inserted"],
        "updated": upsert_summary["updated"],
        "incoming": incoming_count,
        "outgoing": outgoing_count,
        "passes_prefilter": passes_prefilter,
        "unique_templates": len(templates),
    }


def ingest_synthetic_records(
    store: StudioStore,
    records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Ingest synthetic multi-channel records and save their programmatic gold labels."""
    record_list = list(records)
    prepared: list[dict[str, Any]] = []
    gold_items: list[tuple[str, dict[str, Any]]] = []
    templates: set[str] = set()

    for idx, rec in enumerate(record_list):
        text = str(rec.get("text") or rec.get("message") or "")
        source_channel = str(rec.get("source_channel") or "sms")
        source_id = str(
            rec.get("source_id")
            or f"synthetic:{rec.get('external_id') or idx}"
        )
        sender = str(
            rec.get("sender")
            or rec.get("source_app_display_name")
            or source_channel
        )
        s_family = str(rec.get("sender_family") or sender_family(sender))
        received_at = str(rec.get("received_at_iso") or "")
        received_month = str(
            rec.get("received_month") or _extract_received_month(received_at)
        )
        exact_body = canonical_exact_body(text)
        tmpl = normalized_template(text)
        tmpl_id = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()[:12]
        templates.add(tmpl_id)
        pf = prefilter(text)
        category, macro_group = categorize_template(
            tmpl, source_channel=source_channel, raw_text=text
        )

        prepared.append(
            {
                "source_id": source_id,
                "external_id": rec.get("external_id"),
                "dataset_origin": str(rec.get("dataset_origin") or "synthetic_multi_channel"),
                "source_channel": source_channel,
                "source_app_id": rec.get("source_app_id"),
                "source_app_display_name": rec.get("source_app_display_name"),
                "sender": sender,
                "sender_family": s_family,
                "primary_currency": str(rec.get("primary_currency") or "INR").upper(),
                "received_at_iso": received_at,
                "received_month": received_month,
                "is_from_me": False,
                "text": text,
                "canonical_exact_body": exact_body,
                "normalized_template": tmpl,
                "template_id": tmpl_id,
                "category": category,
                "macro_group": macro_group,
                "prefilter_decision": pf.decision,
                "prefilter_reason": pf.reason,
                "split": "unassigned",
                "archetype": rec.get("archetype"),
            }
        )
        gold = rec.get("gold")
        if isinstance(gold, dict):
            gold_items.append((source_id, gold))

    upsert_summary = store.upsert_sources(prepared)
    labeled_count = 0
    for source_id, gold in gold_items:
        store.save_label(
            source_id,
            gold,
            label_origin="synthetic_programmatic",
        )
        labeled_count += 1

    return {
        "dataset_origin": "synthetic_multi_channel",
        "total_read": len(record_list),
        "inserted": upsert_summary["inserted"],
        "updated": upsert_summary["updated"],
        "labeled": labeled_count,
        "unique_templates": len(templates),
    }


def ingest_global_alerts_v1(store: StudioStore, repo_root: Path) -> dict[str, Any]:
    """Import ``configs/sms_processing/evaluations/global-alerts-v1.json`` with imported gold."""
    eval_path = Path(repo_root) / "configs" / "sms_processing" / "evaluations" / "global-alerts-v1.json"
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    vectors = payload.get("vectors") or []

    prepared: list[dict[str, Any]] = []
    gold_items: list[tuple[str, dict[str, Any]]] = []
    templates: set[str] = set()

    for vec in vectors:
        vec_id = str(vec["id"])
        source_id = f"global-alerts-v1:{vec_id}"
        text = str(vec["message"])
        source_channel = str(vec.get("source_channel") or "sms")
        app_name = vec.get("source_app_display_name")
        region = vec.get("region")
        sender = str(app_name or region or "global-alerts-v1")
        s_family = sender_family(sender)
        exact_body = canonical_exact_body(text)
        tmpl = normalized_template(text)
        tmpl_id = hashlib.sha256(tmpl.encode("utf-8")).hexdigest()[:12]
        templates.add(tmpl_id)
        pf = prefilter(text)
        category, macro_group = categorize_template(
            tmpl, source_channel=source_channel, raw_text=text
        )

        prepared.append(
            {
                "source_id": source_id,
                "external_id": vec_id,
                "dataset_origin": "global_alerts_v1",
                "source_channel": source_channel,
                "source_app_id": vec.get("source_app_id"),
                "source_app_display_name": app_name,
                "sender": sender,
                "sender_family": s_family,
                "primary_currency": str(vec.get("primary_currency") or "INR").upper(),
                "received_at_iso": "",
                "received_month": "unknown",
                "is_from_me": False,
                "text": text,
                "canonical_exact_body": exact_body,
                "normalized_template": tmpl,
                "template_id": tmpl_id,
                "category": category,
                "macro_group": macro_group,
                "prefilter_decision": pf.decision,
                "prefilter_reason": pf.reason,
                "split": "unassigned",
                "archetype": region,
            }
        )
        gold = vec.get("gold")
        if isinstance(gold, dict):
            gold_items.append((source_id, gold))

    upsert_summary = store.upsert_sources(prepared)
    labeled_count = 0
    for source_id, gold in gold_items:
        store.save_label(source_id, gold, label_origin="imported_gold")
        labeled_count += 1

    return {
        "dataset_origin": "global_alerts_v1",
        "total_read": len(vectors),
        "inserted": upsert_summary["inserted"],
        "updated": upsert_summary["updated"],
        "labeled": labeled_count,
        "unique_templates": len(templates),
    }


def verify_split_isolation(store: StudioStore) -> dict[str, Any]:
    """Verify zero template_id and canonical_exact_body overlap across train/val/test."""
    return store.split_isolation_report()


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_stratified_splits(
    store: StudioStore,
    *,
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    seed: int = 42,
    reset: bool = False,
) -> dict[str, Any]:
    """Assign template- and exact-body-disjoint splits stratified by (dataset_origin, category)."""
    if train_ratio <= 0 or val_ratio < 0 or test_ratio <= 0:
        raise ValueError("split ratios must satisfy train_ratio > 0, val_ratio >= 0, test_ratio > 0")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    active_splits = tuple(name for name in ("train", "val", "test") if ratios[name] > 0)

    with store._lock:
        rows = store._conn.execute(
            """
            SELECT
                source_id,
                dataset_origin,
                category,
                template_id,
                canonical_exact_body,
                split
            FROM sources
            WHERE is_from_me = 0 AND split != 'excluded_outgoing'
            ORDER BY source_id ASC
            """
        ).fetchall()

    if not rows:
        isolation = verify_split_isolation(store)
        return {
            "component_count": 0,
            "assigned_rows": 0,
            "counts": isolation["counts"],
            "isolation": isolation,
        }

    uf = _UnionFind(len(rows))
    tmpl_owner: dict[str, int] = {}
    body_owner: dict[str, int] = {}

    for idx, row in enumerate(rows):
        tmpl_id = str(row["template_id"])
        exact_body = str(row["canonical_exact_body"])
        if tmpl_id in tmpl_owner:
            uf.union(idx, tmpl_owner[tmpl_id])
        else:
            tmpl_owner[tmpl_id] = idx
        if exact_body in body_owner:
            uf.union(idx, body_owner[exact_body])
        else:
            body_owner[exact_body] = idx

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(rows)):
        components[uf.find(idx)].append(idx)

    # Seed counts from preserved components when reset=False
    stratum_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    global_counts: Counter[str] = Counter()
    assigned_split_by_comp: dict[int, str] = {}
    unassigned_by_stratum: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for root in sorted(components):
        member_indices = components[root]
        stratum_votes = Counter(
            (str(rows[i]["dataset_origin"]), str(rows[i]["category"])) for i in member_indices
        )
        stratum = min(stratum_votes.items(), key=lambda item: (-item[1], item[0]))[0]

        if not reset:
            existing_votes = Counter(
                str(rows[i]["split"])
                for i in member_indices
                if str(rows[i]["split"]) in active_splits
            )
            if existing_votes:
                # Deterministic tie-break: test > val > train to protect holdout stability
                tie_order = {"test": 0, "val": 1, "train": 2}
                chosen = min(
                    existing_votes.items(),
                    key=lambda item: (-item[1], tie_order.get(item[0], 9)),
                )[0]
                assigned_split_by_comp[root] = chosen
                stratum_counts[stratum][chosen] += len(member_indices)
                global_counts[chosen] += len(member_indices)
                continue

        unassigned_by_stratum[stratum].append((root, len(member_indices)))

    rng = random.Random(seed)
    for stratum in sorted(unassigned_by_stratum):
        comp_items = list(unassigned_by_stratum[stratum])
        rng.shuffle(comp_items)
        # Assign larger components first within a shuffled order for balanced ratios
        comp_items.sort(key=lambda item: -item[1])

        s_counts = stratum_counts[stratum]
        is_singleton_stratum = len(comp_items) == 1 and sum(s_counts.values()) == 0

        for root, comp_size in comp_items:
            g_total = sum(global_counts.values())
            s_total = sum(s_counts.values())

            def _score(split_name: str) -> tuple[float, float, int]:
                target = ratios[split_name]
                g_after = (global_counts[split_name] + comp_size) / (g_total + comp_size)
                g_deficit = target - (global_counts[split_name] / max(1, g_total))
                if is_singleton_stratum:
                    return (
                        g_deficit,
                        -(abs(g_after - target)),
                        -{"train": 2, "test": 1, "val": 0}[split_name],
                    )
                s_deficit = target - (s_counts[split_name] / max(1, s_total))
                s_after = (s_counts[split_name] + comp_size) / (s_total + comp_size)
                return (
                    s_deficit,
                    g_deficit - abs(s_after - target),
                    -{"train": 2, "test": 1, "val": 0}[split_name],
                )

            best_split = max(active_splits, key=_score)
            assigned_split_by_comp[root] = best_split
            s_counts[best_split] += comp_size
            global_counts[best_split] += comp_size

    updates: list[tuple[str, str]] = []
    for root, member_indices in components.items():
        chosen_split = assigned_split_by_comp[root]
        for idx in member_indices:
            updates.append((chosen_split, str(rows[idx]["source_id"])))

    with store._lock:
        store._conn.executemany(
            "UPDATE sources SET split = ? WHERE source_id = ?",
            updates,
        )
        store._conn.commit()

    isolation = verify_split_isolation(store)
    if not isolation["ok"]:
        raise RuntimeError(f"split isolation invariant violated: {isolation}")

    return {
        "component_count": len(components),
        "assigned_rows": len(updates),
        "counts": isolation["counts"],
        "isolation": isolation,
    }


def _target_to_format_b(target: dict[str, Any]) -> dict[str, Any]:
    decision = target["decision"]
    if decision in {"none", "abstain"}:
        return {"decision": decision}
    return {
        "decision": "posted",
        "amount": {
            "value": target["amount"]["value"],
            "currency": target["amount"]["currency"],
            "evidence": target["amount"]["evidence"]["text"],
        },
        "direction": {
            "value": target["direction"]["value"],
            "evidence": target["direction"]["evidence"]["text"],
        },
        "account": (
            None
            if target["account"] is None
            else {
                "reference": target["account"]["reference"],
                "evidence": target["account"]["evidence"]["text"],
            }
        ),
        "counterparty": (
            None
            if target["counterparty"] is None
            else {
                "value": target["counterparty"]["value"],
                "evidence": target["counterparty"]["evidence"]["text"],
            }
        ),
    }


def _canonicalize_formats(formats: Iterable[str]) -> tuple[str, ...]:
    resolved: list[str] = []
    for fmt in formats:
        key = _FORMAT_ALIASES.get(str(fmt).strip().lower())
        if key is None:
            raise ValueError(f"unsupported export format: {fmt!r}")
        if key not in resolved:
            resolved.append(key)
    if not resolved:
        raise ValueError("at least one export format is required")
    return tuple(resolved)


def export_colab_jsonl(
    store: StudioStore,
    repo_root: Path,
    output_dir: Path,
    *,
    formats: tuple[str, ...] = ("format_a", "format_b"),
    include_prefilter_excluded: bool = False,
    enabled_profile_ids: tuple[str, ...] = ("core-en", "india"),
) -> dict[str, Any]:
    """Export split-isolated labeled rows as Colab-ready JSONL + aggregate-safe manifest."""
    repo_root = Path(repo_root)
    active_formats = _canonicalize_formats(formats)
    resolved_output = require_private_output(repo_root, Path(output_dir))
    ensure_private_directory(resolved_output)

    isolation = verify_split_isolation(store)
    if not isolation["ok"]:
        raise ValueError(
            "cannot export: split isolation check failed "
            f"(template_overlaps={isolation['template_overlaps']}, "
            f"exact_body_overlaps={isolation['exact_body_overlaps']})"
        )

    prompt_a_path = repo_root / "configs" / "sms_processing" / "prompts" / "sms-extractor.txt"
    prompt_a = prompt_a_path.read_text(encoding="utf-8").strip()
    prompt_b_path = (
        repo_root / "configs" / "sms_processing" / "prompts" / "sms-extractor-text-only.txt"
    )
    prompt_b = (
        prompt_b_path.read_text(encoding="utf-8").strip()
        if prompt_b_path.exists()
        else _FALLBACK_FORMAT_B_PROMPT
    )

    profile_tuple = tuple(enabled_profile_ids)
    analyzer_cache: dict[str, tuple[DeterministicSmsAnalyzer, str]] = {}

    def _get_analyzer(currency: str) -> tuple[DeterministicSmsAnalyzer, str]:
        code = currency.upper()
        if code not in analyzer_cache:
            ctx = CurrencyContext(code, profile_tuple)
            analyzer = DeterministicSmsAnalyzer(ctx, analysis_contract=ANALYSIS_CONTRACT_V3)
            op_hash = object_sha256(
                {
                    "contract": ANALYSIS_CONTRACT_V3,
                    "primary_currency": code,
                    "enabled_profile_ids": list(profile_tuple),
                }
            )
            analyzer_cache[code] = (analyzer, op_hash)
        return analyzer_cache[code]

    splits_manifest: dict[str, dict[str, Any]] = {}
    total_exported = 0

    for split_name in ("train", "val", "test"):
        rows = store.iter_labeled_rows(
            split=split_name,
            include_prefilter_excluded=include_prefilter_excluded,
        )
        exported_rows: list[dict[str, Any]] = []
        decision_counts: Counter[str] = Counter()
        channel_counts: Counter[str] = Counter()
        category_counts: Counter[str] = Counter()
        origin_counts: Counter[str] = Counter()
        template_ids: set[str] = set()

        for row in rows:
            analyzer, op_hash = _get_analyzer(row["primary_currency"])
            analysis = analyzer.analyze(
                row["text"],
                operation_id=f"export:{row['source_id']}",
                operation_config_hash=op_hash,
            )
            extractor_input = build_extractor_input(
                row["text"],
                analysis,
                sender_family=row["sender_family"] or "unknown",
                primary_currency=row["primary_currency"],
                enabled_profile_ids=profile_tuple,
                source_channel=row["source_channel"],
                source_app_id=row["source_app_id"],
                source_app_display_name=row["source_app_display_name"],
            )
            target_a = row["gold"]
            target_b = _target_to_format_b(target_a)
            user_content = json.dumps(extractor_input, ensure_ascii=False, separators=(",", ":"))

            item: dict[str, Any] = {
                "source_id": row["source_id"],
                "split": split_name,
                "dataset_origin": row["dataset_origin"],
                "source_channel": row["source_channel"],
                "category": row["category"],
                "macro_group": row["macro_group"],
                "template_id": row["template_id"],
                "label_origin": row["label_origin"],
                "extractor_input": extractor_input,
            }
            if "format_a" in active_formats:
                item["target_format_a"] = target_a
                item["messages_format_a"] = [
                    {"role": "system", "content": prompt_a},
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": json.dumps(target_a, ensure_ascii=False, separators=(",", ":")),
                    },
                ]
            if "format_b" in active_formats:
                item["target_format_b"] = target_b
                item["messages_format_b"] = [
                    {"role": "system", "content": prompt_b},
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": json.dumps(target_b, ensure_ascii=False, separators=(",", ":")),
                    },
                ]

            exported_rows.append(item)
            decision_counts[row["decision"]] += 1
            channel_counts[row["source_channel"]] += 1
            category_counts[row["category"]] += 1
            origin_counts[row["dataset_origin"]] += 1
            template_ids.add(row["template_id"])

        split_file = resolved_output / f"{split_name}.jsonl"
        atomic_write_jsonl(split_file, exported_rows)
        total_exported += len(exported_rows)
        splits_manifest[split_name] = {
            "file": split_file.name,
            "row_count": len(exported_rows),
            "unique_templates": len(template_ids),
            "decision_counts": dict(sorted(decision_counts.items())),
            "channel_counts": dict(sorted(channel_counts.items())),
            "category_counts": dict(sorted(category_counts.items())),
            "dataset_origin_counts": dict(sorted(origin_counts.items())),
            "file_sha256": file_sha256(split_file),
        }

    manifest: dict[str, Any] = {
        "contract": "stillcent.studio-colab-export/1",
        "exported_at_iso": _utc_now_iso(),
        "formats": list(active_formats),
        "include_prefilter_excluded": bool(include_prefilter_excluded),
        "enabled_profile_ids": list(profile_tuple),
        "split_isolation": isolation,
        "total_exported_rows": total_exported,
        "splits": splits_manifest,
    }
    atomic_write_json(resolved_output / "export_manifest.json", manifest)
    return manifest
