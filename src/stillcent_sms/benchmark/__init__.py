"""Dual-format SLM benchmark harness (Format A Offsets vs Format B Verbatim Text-Only)."""

from .formats import (
    GroundingFormat,
    evaluate_format_a_extraction,
    normalize_grounding_format,
    project_target_to_format_b,
    resolve_text_only_extraction,
)
from .metrics import compute_benchmark_metrics
from .runner import (
    BENCHMARK_REPORT_CONTRACT,
    FORMAT_A_GRAMMAR_PATH,
    FORMAT_A_PROMPT_PATH,
    FORMAT_B_GRAMMAR_PATH,
    FORMAT_B_PROMPT_PATH,
    BenchmarkError,
    compare_benchmark_runs,
    run_dual_format_benchmark,
)

__all__ = [
    "BENCHMARK_REPORT_CONTRACT",
    "FORMAT_A_GRAMMAR_PATH",
    "FORMAT_A_PROMPT_PATH",
    "FORMAT_B_GRAMMAR_PATH",
    "FORMAT_B_PROMPT_PATH",
    "BenchmarkError",
    "GroundingFormat",
    "compare_benchmark_runs",
    "compute_benchmark_metrics",
    "evaluate_format_a_extraction",
    "normalize_grounding_format",
    "project_target_to_format_b",
    "resolve_text_only_extraction",
    "run_dual_format_benchmark",
]
