"""Aggregate-safe command line entry points."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from .corpus import build_private_corpus
from .prefilter import prefilter
from .provenance import PrivateArtifactError, require_private_output


_EXPORT_FORMAT_MAP: dict[str, tuple[str, ...]] = {
    "a": ("format_a",),
    "b": ("format_b",),
    "both": ("format_a", "format_b"),
}

_BENCHMARK_FORMAT_MAP: dict[str, tuple[str, ...]] = {
    "format_a": ("format_a_offsets",),
    "format_b": ("format_b_text_only",),
    "both": ("format_a_offsets", "format_b_text_only"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StillCent local SMS processing tools")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    subparsers = parser.add_subparsers(dest="command", required=True)

    corpus = subparsers.add_parser("build-corpus", help="build the ignored canonical corpus")
    corpus.add_argument(
        "--config",
        type=Path,
        default=Path("configs/sms_processing/profiles/archive-india-inr.json"),
    )

    pf = subparsers.add_parser("prefilter", help="run deterministic prefilter on stdin text")
    pf.add_argument("--text", type=str, help="message body (reads stdin if omitted)")

    sync = subparsers.add_parser(
        "sync-native-assets",
        help="build release manifest and sync/verify assets into Android and iOS",
    )
    sync.add_argument("--check", action="store_true")
    sync.add_argument("--manifest-only", action="store_true")
    sync.add_argument("--target", choices=("all", "android", "ios"), default="all")

    ingest = subparsers.add_parser(
        "studio-ingest",
        help="ingest SMS JSON and/or global-alerts-v1 into Dataset Studio SQLite",
    )
    ingest.add_argument("--sms-json", type=Path)
    ingest.add_argument("--include-global-alerts", action="store_true")
    ingest.add_argument("--db", type=Path)
    ingest.add_argument("--primary-currency", default="INR")

    synth = subparsers.add_parser(
        "studio-generate-synthetic",
        help="generate multi-channel synthetic alerts with exact Unicode-scalar spans",
    )
    synth.add_argument("--count", type=int, default=600)
    synth.add_argument("--seed", type=int, default=42)
    synth.add_argument("--output", type=Path)
    synth.add_argument("--ingest", action="store_true")
    synth.add_argument("--db", type=Path)

    split = subparsers.add_parser(
        "studio-split",
        help="assign template-disjoint stratified train/val/test splits",
    )
    split.add_argument("--train", type=float, default=0.75)
    split.add_argument("--val", type=float, default=0.10)
    split.add_argument("--test", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--reset", action="store_true")
    split.add_argument("--db", type=Path)

    serve = subparsers.add_parser(
        "studio-serve",
        help="serve the local loopback-only Dataset Studio web UI",
    )
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--db", type=Path)

    export = subparsers.add_parser(
        "studio-export",
        help="export leakage-verified Colab JSONL splits (Format A / Format B)",
    )
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--format", choices=("a", "b", "both"), default="both")
    export.add_argument("--include-excluded", action="store_true")
    export.add_argument("--db", type=Path)

    stats = subparsers.add_parser(
        "studio-stats",
        help="print aggregate Dataset Studio statistics and split isolation",
    )
    stats.add_argument("--db", type=Path)

    bench_run = subparsers.add_parser(
        "benchmark-run",
        help="run dual-format (Format A vs Format B) local GGUF benchmark",
    )
    bench_run.add_argument("--gguf", type=Path, required=True)
    bench_run.add_argument(
        "--source",
        choices=("studio-test", "global-alerts", "jsonl"),
        default="studio-test",
    )
    bench_run.add_argument("--dataset", type=Path)
    bench_run.add_argument(
        "--format",
        choices=("format_a", "format_b", "both"),
        default="both",
    )
    bench_run.add_argument("--model-name", type=str)
    bench_run.add_argument("--db", type=Path)
    bench_run.add_argument("--n-ctx", type=int, default=4096)
    bench_run.add_argument("--n-gpu-layers", type=int, default=-1)
    bench_run.add_argument("--seed", type=int, default=0)
    bench_run.add_argument("--max-tokens", type=int, default=512)
    bench_run.add_argument("--no-grammar", action="store_true")
    bench_run.add_argument("--no-prefilter", action="store_true")

    bench_cmp = subparsers.add_parser(
        "benchmark-compare",
        help="print aggregate comparison across saved benchmark runs",
    )
    bench_cmp.add_argument("--db", type=Path)

    for cmd_name, cmd_help in (
        ("train-sft", "run model-agnostic SFT training (or --dry-run validation)"),
        ("train-check", "validate SFT YAML config, privacy guardrails, and export manifest"),
    ):
        tr = subparsers.add_parser(cmd_name, help=cmd_help)
        tr.add_argument("--base-config", type=Path, default=None)
        tr.add_argument("--model-config", type=Path, default=None)
        tr.add_argument("--experiment-config", type=Path, default=None)
        tr.add_argument("--export-dir", type=Path, default=None)
        tr.add_argument("--output-dir", type=Path, default=None)
        tr.add_argument(
            "--wandb-mode",
            choices=("offline", "online", "disabled"),
            default=None,
        )
        if cmd_name == "train-sft":
            tr.add_argument("--dry-run", action="store_true")

    return parser


def _resolve_private_path(repo_root: Path, path: Path) -> Path:
    resolved_root = repo_root.resolve()
    candidate = path if path.is_absolute() else resolved_root / path
    return require_private_output(resolved_root, candidate)


def _resolve_studio_db(repo_root: Path, db_arg: Path | None) -> Path:
    from .studio.store import default_studio_db_path

    resolved_root = repo_root.resolve()
    if db_arg is None:
        return default_studio_db_path(resolved_root)
    return _resolve_private_path(resolved_root, db_arg)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        if args.command == "prefilter":
            body = args.text if args.text is not None else sys.stdin.read()
            res = prefilter(body)
            print(json.dumps({"decision": res.decision, "reason": res.reason}, sort_keys=True))
            return 0

        if args.command == "sync-native-assets":
            scripts_dir = str(repo_root / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import sync_native_assets  # type: ignore[import-not-found]

            return sync_native_assets.sync(
                repo_root,
                check=args.check,
                manifest_only=args.manifest_only,
                target=args.target,
            )

        if args.command == "build-corpus":
            summary = build_private_corpus(repo_root, args.config)
            print(json.dumps(summary, sort_keys=True))
            return 0

        if args.command == "studio-ingest":
            from .studio.ingest import ingest_global_alerts_v1, ingest_sms_json
            from .studio.store import StudioStore

            if args.sms_json is None and not args.include_global_alerts:
                raise PrivateArtifactError(
                    "studio-ingest requires --sms-json and/or --include-global-alerts"
                )
            db_path = _resolve_studio_db(repo_root, args.db)
            result: dict[str, object] = {"status": "ok"}
            with StudioStore(db_path) as store:
                if args.sms_json is not None:
                    sms_path = (
                        args.sms_json
                        if args.sms_json.is_absolute()
                        else repo_root / args.sms_json
                    )
                    result["sms_json"] = ingest_sms_json(
                        store,
                        sms_path,
                        primary_currency=args.primary_currency,
                    )
                if args.include_global_alerts:
                    result["global_alerts_v1"] = ingest_global_alerts_v1(store, repo_root)
            print(json.dumps(result, sort_keys=True))
            return 0

        if args.command == "studio-generate-synthetic":
            from .studio.ingest import ingest_synthetic_records
            from .studio.store import StudioStore
            from .studio.synthetic import generate_synthetic_dataset, write_synthetic_jsonl

            output_path = (
                _resolve_private_path(repo_root, args.output)
                if args.output is not None
                else None
            )
            db_path = _resolve_studio_db(repo_root, args.db) if args.ingest else None
            records = generate_synthetic_dataset(
                repo_root,
                count=args.count,
                seed=args.seed,
            )
            summary_out: dict[str, object] = {
                "status": "ok",
                "generated_count": len(records),
                "seed": args.seed,
            }
            if output_path is not None:
                summary_out["output"] = write_synthetic_jsonl(records, output_path)
            if db_path is not None:
                with StudioStore(db_path) as store:
                    summary_out["ingest"] = ingest_synthetic_records(store, records)
            print(json.dumps(summary_out, sort_keys=True))
            return 0

        if args.command == "studio-split":
            from .studio.ingest import assign_stratified_splits
            from .studio.store import StudioStore

            db_path = _resolve_studio_db(repo_root, args.db)
            with StudioStore(db_path) as store:
                split_summary = assign_stratified_splits(
                    store,
                    train_ratio=args.train,
                    val_ratio=args.val,
                    test_ratio=args.test,
                    seed=args.seed,
                    reset=args.reset,
                )
            print(json.dumps(split_summary, sort_keys=True))
            return 0

        if args.command == "studio-serve":
            from .studio.store import StudioStore
            from .studio.web import StudioWebServer

            db_path = _resolve_studio_db(repo_root, args.db)
            with StudioStore(db_path) as store:
                server = StudioWebServer(store, repo_root, port=args.port)
                print(json.dumps({"status": "serving", "url": server.url}, sort_keys=True))
                sys.stdout.flush()
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
                finally:
                    server.close()
            return 0

        if args.command == "studio-export":
            from .studio.ingest import export_colab_jsonl
            from .studio.store import StudioStore

            db_path = _resolve_studio_db(repo_root, args.db)
            output_dir = _resolve_private_path(repo_root, args.output_dir)
            with StudioStore(db_path) as store:
                manifest = export_colab_jsonl(
                    store,
                    repo_root,
                    output_dir,
                    formats=_EXPORT_FORMAT_MAP[args.format],
                    include_prefilter_excluded=args.include_excluded,
                )
            print(json.dumps(manifest, sort_keys=True))
            return 0

        if args.command == "studio-stats":
            from .studio.store import StudioStore

            db_path = _resolve_studio_db(repo_root, args.db)
            with StudioStore(db_path) as store:
                stats_summary = store.overview_stats()
            print(json.dumps(stats_summary, sort_keys=True))
            return 0

        if args.command == "benchmark-run":
            from .benchmark.runner import BenchmarkError, run_dual_format_benchmark

            if args.db is not None:
                db_path: Path | None = _resolve_studio_db(repo_root, args.db)
            elif args.source == "studio-test":
                db_path = _resolve_studio_db(repo_root, None)
            else:
                db_path = None
            gguf_path = args.gguf if args.gguf.is_absolute() else repo_root / args.gguf
            dataset_path = (
                (args.dataset if args.dataset.is_absolute() else repo_root / args.dataset)
                if args.dataset is not None
                else None
            )
            try:
                run_summary = run_dual_format_benchmark(
                    repo_root,
                    gguf=gguf_path,
                    source=args.source,
                    dataset_path=dataset_path,
                    db_path=db_path,
                    formats=_BENCHMARK_FORMAT_MAP[args.format],
                    model_name=args.model_name,
                    n_ctx=args.n_ctx,
                    n_gpu_layers=args.n_gpu_layers,
                    seed=args.seed,
                    max_tokens=args.max_tokens,
                    grammar_enabled=not args.no_grammar,
                    apply_prefilter=not args.no_prefilter,
                )
            except BenchmarkError as exc:
                print(json.dumps({"status": "failed", "reason": str(exc)}, sort_keys=True))
                return 2
            except KeyboardInterrupt:
                print(json.dumps({"status": "interrupted"}, sort_keys=True))
                return 130
            print(json.dumps(run_summary, sort_keys=True))
            return 130 if run_summary.get("status") == "interrupted" else 0

        if args.command == "benchmark-compare":
            from .benchmark.runner import compare_benchmark_runs
            from .studio.store import StudioStore

            db_path = _resolve_studio_db(repo_root, args.db)
            with StudioStore(db_path) as store:
                comparison = compare_benchmark_runs(store)
            print(json.dumps({"runs": comparison}, sort_keys=True))
            return 0

        if args.command in {"train-sft", "train-check"}:
            from .training.train_sft import run_train_sft

            def _opt_path(p: Path | None) -> Path | None:
                if p is None:
                    return None
                return p if p.is_absolute() else repo_root / p

            base_cfg = _opt_path(args.base_config)
            model_cfg = _opt_path(args.model_config)
            exp_cfg = _opt_path(args.experiment_config)
            if base_cfg is None and exp_cfg is None:
                default_base = repo_root / "configs" / "training" / "base_sft.yaml"
                if default_base.is_file():
                    base_cfg = default_base

            train_summary = run_train_sft(
                repo_root=repo_root,
                base_config=base_cfg,
                model_config=model_cfg,
                experiment_config=exp_cfg,
                export_dir=_opt_path(args.export_dir),
                output_dir=_opt_path(args.output_dir),
                wandb_mode=args.wandb_mode,
                dry_run=(args.command == "train-check" or bool(getattr(args, "dry_run", False))),
            )
            print(json.dumps(train_summary, sort_keys=True))
            return 0

    except (PrivateArtifactError, ValueError, FileNotFoundError) as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}, sort_keys=True))
        return 2
    return 2
