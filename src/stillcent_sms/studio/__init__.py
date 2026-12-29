"""Plain local SQLite Dataset Studio package."""

from __future__ import annotations

from .categorizer import CATEGORY_SPECS, MACRO_GROUPS, RULES, categorize_template
from .ingest import (
    assign_stratified_splits,
    export_colab_jsonl,
    ingest_global_alerts_v1,
    ingest_sms_json,
    ingest_synthetic_records,
    verify_split_isolation,
)
from .store import STUDIO_SCHEMA_VERSION, StudioStore, default_studio_db_path
from .tokenizer import (
    build_and_validate_target,
    compute_analyzer_prefill,
    infer_currency_from_span,
    normalize_amount_decimal,
    tokenize_for_editor,
    validate_extractor_target,
)

__all__ = [
    "CATEGORY_SPECS",
    "MACRO_GROUPS",
    "RULES",
    "STUDIO_SCHEMA_VERSION",
    "StudioStore",
    "assign_stratified_splits",
    "build_and_validate_target",
    "categorize_template",
    "compute_analyzer_prefill",
    "default_studio_db_path",
    "export_colab_jsonl",
    "infer_currency_from_span",
    "ingest_global_alerts_v1",
    "ingest_sms_json",
    "ingest_synthetic_records",
    "normalize_amount_decimal",
    "tokenize_for_editor",
    "validate_extractor_target",
    "verify_split_isolation",
]
