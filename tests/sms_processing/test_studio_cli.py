"""Tests for Dataset Studio and Dual-Format Benchmark CLI subcommands."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from stillcent_sms import cli
from stillcent_sms.benchmark import runner as benchmark_runner
from stillcent_sms.studio import web as studio_web


ROOT = Path(__file__).resolve().parents[2]


def _make_temp_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copytree(ROOT / "configs", repo / "configs")
    (repo / ".gitignore").write_text("PRIVATE_DATA/\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def _private_db(repo: Path, name: str = "studio.sqlite3") -> Path:
    return repo / "PRIVATE_DATA" / "sms_processing" / "studio" / name


def test_studio_ingest_split_stats_and_export_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_temp_repo(tmp_path)
    db_path = _private_db(repo)

    sentinel_body = "INR 425.00 debited from A/c XX4321 at SYNTHETIC CAFE on 01-Jan-26."
    sms_json = tmp_path / "synthetic_sms.json"
    sms_json.write_text(
        json.dumps(
            [
                {
                    "id": "synth-1",
                    "sender": "AD-SYNTHBNK",
                    "date": "2026-01-01T10:00:00Z",
                    "is_from_me": False,
                    "text": sentinel_body,
                },
                {
                    "id": "synth-2",
                    "sender": "AD-SYNTHBNK",
                    "date": "2026-01-02T11:00:00Z",
                    "is_from_me": True,
                    "text": "Outgoing synthetic reply 12345",
                },
            ]
        ),
        encoding="utf-8",
    )

    # 1. studio-ingest (SMS JSON + global-alerts-v1.json)
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-ingest",
            "--sms-json",
            str(sms_json),
            "--include-global-alerts",
            "--primary-currency",
            "INR",
            "--db",
            str(db_path),
        ]
    )
    assert code == 0
    ingest_raw = capsys.readouterr().out
    assert sentinel_body not in ingest_raw
    ingest_payload = json.loads(ingest_raw)
    assert ingest_payload["status"] == "ok"
    assert ingest_payload["sms_json"]["incoming"] == 1
    assert ingest_payload["sms_json"]["outgoing"] == 1
    assert ingest_payload["global_alerts_v1"]["labeled"] > 0

    # 2. studio-generate-synthetic (--count 40 --ingest --output)
    synth_out = repo / "PRIVATE_DATA" / "sms_processing" / "studio" / "synthetic-40.jsonl"
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-generate-synthetic",
            "--count",
            "40",
            "--seed",
            "7",
            "--output",
            str(synth_out),
            "--ingest",
            "--db",
            str(db_path),
        ]
    )
    assert code == 0
    synth_payload = json.loads(capsys.readouterr().out)
    assert synth_payload["status"] == "ok"
    assert synth_payload["generated_count"] == 40
    assert synth_out.is_file()
    assert len(synth_out.read_text(encoding="utf-8").splitlines()) == 40

    # 3. studio-split
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-split",
            "--train",
            "0.75",
            "--val",
            "0.10",
            "--test",
            "0.15",
            "--seed",
            "42",
            "--reset",
            "--db",
            str(db_path),
        ]
    )
    assert code == 0
    split_payload = json.loads(capsys.readouterr().out)
    assert split_payload["isolation"]["ok"] is True

    # 4. studio-stats
    code = cli.main(["--repo-root", str(repo), "studio-stats", "--db", str(db_path)])
    assert code == 0
    stats_raw = capsys.readouterr().out
    assert sentinel_body not in stats_raw
    stats_payload = json.loads(stats_raw)
    assert stats_payload["total_rows"] >= 42
    assert stats_payload["split_isolation"]["ok"] is True

    # 5. studio-export
    export_dir = repo / "PRIVATE_DATA" / "sms_processing" / "exports" / "cli-test"
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-export",
            "--output-dir",
            str(export_dir),
            "--format",
            "both",
            "--db",
            str(db_path),
        ]
    )
    assert code == 0
    export_raw = capsys.readouterr().out
    assert sentinel_body not in export_raw
    export_payload = json.loads(export_raw)
    assert export_payload["split_isolation"]["ok"] is True
    assert (export_dir / "train.jsonl").is_file()
    assert (export_dir / "val.jsonl").is_file()
    assert (export_dir / "test.jsonl").is_file()
    assert (export_dir / "export_manifest.json").is_file()


def test_cli_enforces_private_output_paths_and_input_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_temp_repo(tmp_path)

    # studio-ingest without either input flag fails cleanly with code 2
    code = cli.main(["--repo-root", str(repo), "studio-ingest"])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"

    # --db outside PRIVATE_DATA/sms_processing/ fails closed
    bad_db = repo / "configs" / "bad.sqlite3"
    code = cli.main(["--repo-root", str(repo), "studio-stats", "--db", str(bad_db)])
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"

    # --output outside PRIVATE_DATA/sms_processing/ fails closed
    bad_out = repo / "bad-synthetic.jsonl"
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-generate-synthetic",
            "--count",
            "5",
            "--output",
            str(bad_out),
        ]
    )
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert not bad_out.exists()

    # --output-dir outside PRIVATE_DATA/sms_processing/ fails closed
    bad_export = repo / "public-export"
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-export",
            "--output-dir",
            str(bad_export),
            "--db",
            str(_private_db(repo)),
        ]
    )
    assert code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "failed"
    assert not bad_export.exists()


def test_studio_serve_cli_starts_and_handles_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_temp_repo(tmp_path)
    db_path = _private_db(repo)
    seen: dict[str, Any] = {}

    class FakeServer:
        def __init__(self, store: Any, repo_root: Path, *, port: int = 8765) -> None:
            seen["repo_root"] = repo_root
            seen["port"] = port
            self.url = f"http://127.0.0.1:{port}/"
            self.closed = False

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

        def close(self) -> None:
            self.closed = True
            seen["closed"] = True

    monkeypatch.setattr(studio_web, "StudioWebServer", FakeServer)
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "studio-serve",
            "--port",
            "8799",
            "--db",
            str(db_path),
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"status": "serving", "url": "http://127.0.0.1:8799/"}
    assert seen["port"] == 8799
    assert seen["closed"] is True


def test_benchmark_run_and_compare_cli_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_temp_repo(tmp_path)
    db_path = _private_db(repo)
    fake_gguf = tmp_path / "synthetic-slm.gguf"
    fake_gguf.write_bytes(b"GGUF-SYNTH")

    # Seed StudioStore with a synthetic benchmark run so benchmark-compare reads real SQLite rows.
    from stillcent_sms.studio.store import StudioStore

    with StudioStore(db_path) as store:
        store.save_benchmark_run(
            {
                "run_id": "bench-format_b_text_only-abc123",
                "created_at_iso": "2026-01-01T00:00:00Z",
                "status": "completed",
                "model_name": "synthetic-slm",
                "gguf_path": "synthetic-slm.gguf",
                "gguf_sha256": "a" * 64,
                "gguf_size_mb": 12.5,
                "grounding_format": "format_b_text_only",
                "dataset_source": "studio-test",
                "row_count": 10,
                "metrics": {
                    "decision": {"accuracy": 0.9, "macro_f1": 0.88, "posted_f1": 0.92},
                    "exact_match": {"strict_end_to_end_exact_match": 0.85},
                    "per_field": {"span_offset_error_rate": 0.0},
                    "efficiency": {"gguf_size_mb": 12.5, "tokens_per_sec": 45.0},
                },
            },
            [],
        )

    # 1. benchmark-compare reads from SQLite and returns aggregate comparison JSON
    code = cli.main(["--repo-root", str(repo), "benchmark-compare", "--db", str(db_path)])
    assert code == 0
    cmp_payload = json.loads(capsys.readouterr().out)
    assert len(cmp_payload["runs"]) == 1
    assert cmp_payload["runs"][0]["model_name"] == "synthetic-slm"
    assert cmp_payload["runs"][0]["strict_end_to_end_exact_match"] == 0.85

    # 2. benchmark-run passes all CLI args through cleanly
    captured: dict[str, Any] = {}

    def fake_run(repo_root: Path, **kwargs: Any) -> dict[str, Any]:
        captured["repo_root"] = repo_root
        captured["kwargs"] = kwargs
        return {"status": "completed", "model_name": kwargs["model_name"], "runs": {}}

    monkeypatch.setattr(benchmark_runner, "run_dual_format_benchmark", fake_run)
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "benchmark-run",
            "--gguf",
            str(fake_gguf),
            "--source",
            "global-alerts",
            "--format",
            "both",
            "--model-name",
            "synthetic-slm",
            "--db",
            str(db_path),
            "--n-ctx",
            "2048",
            "--n-gpu-layers",
            "0",
            "--seed",
            "7",
            "--max-tokens",
            "256",
            "--no-grammar",
            "--no-prefilter",
        ]
    )
    assert code == 0
    run_payload = json.loads(capsys.readouterr().out)
    assert run_payload["status"] == "completed"
    assert captured["kwargs"]["formats"] == ("format_a_offsets", "format_b_text_only")
    assert captured["kwargs"]["grammar_enabled"] is False
    assert captured["kwargs"]["apply_prefilter"] is False
    assert captured["kwargs"]["n_ctx"] == 2048
    assert captured["kwargs"]["db_path"] == db_path.resolve()

    # 3. benchmark-run returns exit code 130 when interrupted
    monkeypatch.setattr(
        benchmark_runner,
        "run_dual_format_benchmark",
        lambda *_args, **_kwargs: {"status": "interrupted", "runs": {}},
    )
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "benchmark-run",
            "--gguf",
            str(fake_gguf),
            "--source",
            "global-alerts",
            "--format",
            "format_a",
        ]
    )
    assert code == 130
    assert json.loads(capsys.readouterr().out)["status"] == "interrupted"

    # 4. benchmark-run maps BenchmarkError to exit code 2 JSON error
    def fail_run(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise benchmark_runner.BenchmarkError("synthetic benchmark failure")

    monkeypatch.setattr(benchmark_runner, "run_dual_format_benchmark", fail_run)
    code = cli.main(
        [
            "--repo-root",
            str(repo),
            "benchmark-run",
            "--gguf",
            str(fake_gguf),
            "--source",
            "jsonl",
        ]
    )
    assert code == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload == {"status": "failed", "reason": "synthetic benchmark failure"}
