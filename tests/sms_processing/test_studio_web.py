"""HTTP, security, labeling, split/export, and benchmark API tests for Dataset Studio Web UI."""

from __future__ import annotations

import io
import json
import subprocess
import threading
from contextlib import redirect_stderr
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pytest

from stillcent_sms.studio.store import StudioStore
from stillcent_sms.studio.web import CSP_POLICY, StudioWebServer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_sources() -> list[dict[str, Any]]:
    return [
        {
            "source_id": "syn:card:1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-HDFC",
            "sender_family": "hdfc",
            "primary_currency": "INR",
            "received_at_iso": "2026-02-10T09:15:00Z",
            "text": "Alert: Rs.1,250.00 debited from card XX4321 at Brew Bean Cafe on 10-02-2026.",
        },
        {
            "source_id": "syn:card:2",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-HDFC",
            "sender_family": "hdfc",
            "primary_currency": "INR",
            "received_at_iso": "2026-02-12T11:30:00Z",
            "text": "Alert: Rs.480.50 debited from card XX4321 at Brew Bean Cafe on 12-02-2026.",
        },
        {
            "source_id": "syn:wallet:1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "app_notification",
            "source_app_id": "com.google.android.apps.walletnfcrel",
            "source_app_display_name": "Google Wallet",
            "sender": "Google Wallet",
            "sender_family": "google_wallet",
            "primary_currency": "USD",
            "received_at_iso": "2026-03-01T14:00:00Z",
            "text": "[Google Wallet]\nNorthwind Coffee\n$5.75",
        },
        {
            "source_id": "syn:otp:1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-BANK",
            "sender_family": "synbank",
            "primary_currency": "INR",
            "received_at_iso": "2026-03-04T08:00:00Z",
            "text": "Your OTP is 492811 to approve a transaction of Rs.900.00. Do not share.",
        },
        {
            "source_id": "syn:credit:1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "email_notification",
            "source_app_id": "com.google.android.gm",
            "source_app_display_name": "Gmail",
            "sender": "Gmail",
            "sender_family": "gmail",
            "primary_currency": "EUR",
            "received_at_iso": "2026-03-11T17:20:00Z",
            "text": "[Gmail]\nDemoBank\nEUR 125.00 credited to account IBAN9981 from Contoso Payroll.",
        },
        {
            "source_id": "syn:outgoing:1",
            "dataset_origin": "real_sms",
            "source_channel": "sms",
            "sender": "ME",
            "sender_family": "me",
            "primary_currency": "INR",
            "received_at_iso": "2026-03-12T10:00:00Z",
            "is_from_me": True,
            "text": "Thanks, I will send Rs.500 tomorrow.",
        },
    ]


def _make_temp_private_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("PRIVATE_DATA/\n", encoding="utf-8")
    prompts_dir = repo / "configs" / "sms_processing" / "prompts"
    prompts_dir.mkdir(parents=True)
    src_prompt = REPO_ROOT / "configs" / "sms_processing" / "prompts" / "sms-extractor.txt"
    (prompts_dir / "sms-extractor.txt").write_text(
        src_prompt.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    return repo


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    url = base_url.rstrip("/") + path
    req_headers = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, hdrs, resp.read()
    except HTTPError as err:
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        return err.code, hdrs, err.read()


def _assert_security_headers(headers: dict[str, str]) -> None:
    assert headers.get("content-security-policy") == CSP_POLICY
    assert headers.get("x-content-type-options") == "nosniff"
    assert headers.get("referrer-policy") == "no-referrer"
    assert headers.get("x-frame-options") == "DENY"
    assert headers.get("cache-control") == "no-store"


@pytest.fixture()
def studio_env(tmp_path: Path):
    repo = _make_temp_private_repo(tmp_path)
    db_path = repo / "PRIVATE_DATA" / "sms_processing" / "studio" / "test_studio.sqlite3"
    store = StudioStore(db_path)
    store.upsert_sources(_synthetic_sources())

    # Seed two synthetic benchmark runs (Format A and Format B) with errors
    store.save_benchmark_run(
        {
            "run_id": "run-fmt-a",
            "model_name": "synthetic-slm-1b",
            "gguf_size_mb": 720.5,
            "grounding_format": "format_a_offsets",
            "dataset_source": "studio-test",
            "split": "test",
            "status": "completed",
            "row_count": 2,
            "metrics": {
                "decision": {
                    "accuracy": 0.5,
                    "macro_f1": 0.5,
                    "hard_negative_fpr": 0.0,
                    "confusion_matrix": {"posted": {"posted": 1, "none": 1}},
                    "reason_code_counts": {"extractor_evidence_mismatch": 1},
                },
                "exact_match": {"strict_end_to_end_exact_match": 0.5},
                "per_field": {
                    "amount_currency_accuracy": 1.0,
                    "direction_accuracy": 1.0,
                    "account_accuracy": 0.5,
                    "counterparty_accuracy": 0.5,
                    "span_offset_error_rate": 0.5,
                },
                "efficiency": {
                    "gguf_size_mb": 720.5,
                    "tokens_per_sec": 42.3,
                    "ms_per_alert_mean": 185.0,
                },
            },
        },
        [
            {
                "row_id": "syn:card:1",
                "source_id": "syn:card:1",
                "source_channel": "sms",
                "category": "card_spend",
                "macro_group": "posted_candidate",
                "gold_decision": "posted",
                "predicted_decision": "posted",
                "gold": {"decision": "posted"},
                "predicted": {"decision": "posted"},
                "is_exact_match": True,
                "is_strict_coord_match": True,
                "span_offset_error": False,
                "latency_ms": 170.0,
                "completion_tokens": 64,
            },
            {
                "row_id": "syn:wallet:1",
                "source_id": "syn:wallet:1",
                "source_channel": "app_notification",
                "category": "card_spend",
                "macro_group": "posted_candidate",
                "gold_decision": "posted",
                "predicted_decision": "posted",
                "gold": {"decision": "posted"},
                "predicted": None,
                "raw_output": '{"decision":"posted","bad_offset":true}',
                "is_exact_match": False,
                "is_strict_coord_match": False,
                "span_offset_error": True,
                "error_type": "span_offset_error",
                "reason_code": "extractor_evidence_mismatch",
                "latency_ms": 200.0,
                "completion_tokens": 70,
            },
        ],
    )
    store.save_benchmark_run(
        {
            "run_id": "run-fmt-b",
            "model_name": "synthetic-slm-1b",
            "gguf_size_mb": 720.5,
            "grounding_format": "format_b_text_only",
            "dataset_source": "studio-test",
            "split": "test",
            "status": "completed",
            "row_count": 2,
            "metrics": {
                "decision": {"accuracy": 1.0, "macro_f1": 1.0, "hard_negative_fpr": 0.0},
                "exact_match": {"strict_end_to_end_exact_match": 1.0},
                "per_field": {
                    "amount_currency_accuracy": 1.0,
                    "direction_accuracy": 1.0,
                    "account_accuracy": 1.0,
                    "counterparty_accuracy": 1.0,
                    "span_offset_error_rate": 0.0,
                },
                "efficiency": {
                    "gguf_size_mb": 720.5,
                    "tokens_per_sec": 49.1,
                    "ms_per_alert_mean": 140.0,
                },
            },
        },
        [],
    )

    server = StudioWebServer(store, repo, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, store, repo
    finally:
        server.shutdown()
        thread.join(timeout=5)
        store.close()


def test_loopback_only_enforcement(tmp_path: Path) -> None:
    store = StudioStore(tmp_path / "studio.sqlite3")
    try:
        with pytest.raises(ValueError, match="127.0.0.1"):
            StudioWebServer(store, tmp_path, host="0.0.0.0", port=0)
        with pytest.raises(ValueError, match="127.0.0.1"):
            StudioWebServer(store, tmp_path, host="localhost", port=0)
    finally:
        store.close()


def test_static_assets_security_headers_and_zero_cdn(studio_env) -> None:
    server, _store, _repo = studio_env
    assert server.url.startswith("http://127.0.0.1:")
    assert server.url.endswith("/")

    for path, expected_ct, snippet in (
        ("/", "text/html", "StillCent Dataset Studio"),
        ("/assets/styles.css", "text/css", "--canvas: #FAF8F4"),
        ("/assets/charts.js", "javascript", "StudioCharts"),
        ("/assets/app.js", "javascript", "/api/overview"),
    ):
        status, headers, body = _http_request(server.url, path)
        assert status == 200
        _assert_security_headers(headers)
        assert expected_ct in headers.get("content-type", "")
        text = body.decode("utf-8")
        assert snippet in text
        if path == "/":
            assert "http://" not in text
            assert "https://" not in text

    # Unknown asset or traversal attempt -> 404 with security headers
    for bad_path in ("/assets/missing.js", "/assets/../web.py", "/unknown"):
        status, headers, _body = _http_request(server.url, bad_path)
        assert status == 404
        _assert_security_headers(headers)


def test_cross_origin_rejected_and_log_message_suppressed(studio_env) -> None:
    server, _store, _repo = studio_env

    # Cross-origin POST & DELETE must be rejected with 403
    status, headers, body = _http_request(
        server.url,
        "/api/splits/assign",
        method="POST",
        body={},
        headers={"Origin": "https://evil.example"},
    )
    assert status == 403
    _assert_security_headers(headers)
    assert "cross-origin" in json.loads(body)["error"]

    status, headers, _body = _http_request(
        server.url,
        "/api/sources/syn:card:1/label",
        method="DELETE",
        headers={"Origin": "http://127.0.0.1:1"},
    )
    assert status == 403
    _assert_security_headers(headers)

    # Suppress stderr logging even when private search terms are in the URL
    captured = io.StringIO()
    with redirect_stderr(captured):
        status, _headers, _body = _http_request(
            server.url,
            "/api/sources?search=SECRET_PRIVATE_NEEDLE_999",
        )
    assert status == 200
    assert "SECRET_PRIVATE_NEEDLE_999" not in captured.getvalue()


def test_overview_and_sources_filtering(studio_env) -> None:
    server, _store, _repo = studio_env

    status, headers, body = _http_request(server.url, "/api/overview")
    assert status == 200
    _assert_security_headers(headers)
    overview = json.loads(body)
    assert overview["total_rows"] == 6
    assert overview["incoming_rows"] == 5
    assert overview["outgoing_rows"] == 1
    assert len(overview["currencies"]) == 33
    assert "INR" in overview["currencies"] and "USD" in overview["currencies"]
    assert len(overview["category_specs"]) == 27

    # Unfiltered sources
    status, _h, body = _http_request(server.url, "/api/sources")
    assert status == 200
    data = json.loads(body)
    assert data["total"] == 6

    # Filter by channel + search
    qs = urlencode({"source_channel": "app_notification", "search": "Northwind"})
    status, _h, body = _http_request(server.url, f"/api/sources?{qs}")
    assert status == 200
    filtered = json.loads(body)
    assert filtered["total"] == 1
    assert filtered["items"][0]["source_id"] == "syn:wallet:1"

    # Representatives only collapses syn:card:1 and syn:card:2 (same template)
    status, _h, body = _http_request(server.url, "/api/sources?representatives_only=true")
    assert status == 200
    reps = json.loads(body)
    assert reps["total"] < 5
    card_reps = [r for r in reps["items"] if r["source_id"].startswith("syn:card:")]
    assert len(card_reps) == 1
    assert card_reps[0]["template_row_count"] == 2


def test_editor_validate_and_label_crud(studio_env) -> None:
    server, _store, _repo = studio_env
    same_origin = {"Origin": server.url.rstrip("/")}

    # Editor WITHOUT include_prefill -> must NOT include analyzer_prefill
    status, headers, body = _http_request(server.url, "/api/sources/syn:card:1/editor")
    assert status == 200
    _assert_security_headers(headers)
    editor = json.loads(body)
    assert editor["source"]["source_id"] == "syn:card:1"
    assert editor["template_row_count"] == 2
    assert editor["label"] is None
    assert "analyzer_prefill" not in editor
    tokens = editor["tokens"]
    assert len(tokens) > 5

    # Editor WITH include_prefill=1 -> includes analyzer_prefill
    status, _h, body = _http_request(
        server.url, "/api/sources/syn:card:1/editor?include_prefill=1"
    )
    assert status == 200
    editor_pf = json.loads(body)
    assert "analyzer_prefill" in editor_pf
    pf = editor_pf["analyzer_prefill"]
    assert pf["currency"] == "INR"
    assert pf["amount_tokens"]

    # Validate via tapped tokens (Rs.1,250.00 / debited / XX4321 / Brew Bean Cafe)
    tok_by_text = {t["text"]: t["index"] for t in tokens}
    val_payload = {
        "decision": "posted",
        "amount_tokens": [tok_by_text["Rs.1,250.00"]],
        "direction_tokens": [tok_by_text["debited"]],
        "account_tokens": [tok_by_text["XX4321"]],
        "counterparty_tokens": [
            tok_by_text["Brew"],
            tok_by_text["Bean"],
            tok_by_text["Cafe"],
        ],
    }
    status, headers, body = _http_request(
        server.url,
        "/api/sources/syn:card:1/validate",
        method="POST",
        body=val_payload,
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    validated = json.loads(body)
    assert validated["valid"] is True
    assert validated["target"]["decision"] == "posted"
    assert validated["target"]["amount"]["value"] == "1250.00"
    assert validated["target"]["amount"]["currency"] == "INR"
    assert validated["target"]["direction"]["value"] == "debit"
    assert validated["target"]["account"]["reference"] == "XX4321"
    assert validated["target"]["counterparty"]["value"] == "Brew Bean Cafe"

    # Invalid posted validation (missing amount/direction)
    status, _h, body = _http_request(
        server.url,
        "/api/sources/syn:card:1/validate",
        method="POST",
        body={"decision": "posted", "amount_tokens": []},
        headers=same_origin,
    )
    assert status == 200
    invalid = json.loads(body)
    assert invalid["valid"] is False
    assert invalid["error"]

    # Save valid label (POST /label)
    save_payload = {
        **val_payload,
        "notes": "Synthetic card spend",
        "used_analyzer_prefill": True,
    }
    status, headers, body = _http_request(
        server.url,
        "/api/sources/syn:card:1/label",
        method="POST",
        body=save_payload,
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    saved = json.loads(body)
    assert saved["label"]["decision"] == "posted"
    assert saved["label"]["notes"] == "Synthetic card spend"
    assert saved["label"]["used_analyzer_prefill"] is True

    # Reject invalid label save with 400
    status, headers, _body = _http_request(
        server.url,
        "/api/sources/syn:card:1/label",
        method="POST",
        body={"target": {"decision": "posted"}},
        headers=same_origin,
    )
    assert status == 400
    _assert_security_headers(headers)

    # Save digit-less wallet notification with account=null
    status, _h, body = _http_request(server.url, "/api/sources/syn:wallet:1/editor")
    wallet_tokens = json.loads(body)["tokens"]
    w_by_text = {t["text"]: t["index"] for t in wallet_tokens}
    status, _h, body = _http_request(
        server.url,
        "/api/sources/syn:wallet:1/label",
        method="POST",
        body={
            "decision": "posted",
            "amount_tokens": [w_by_text["$5.75"]],
            "direction_tokens": [w_by_text["[Google Wallet]"]],
            "account_tokens": [],
            "counterparty_tokens": [w_by_text["Northwind"], w_by_text["Coffee"]],
        },
        headers=same_origin,
    )
    assert status == 200
    wallet_saved = json.loads(body)
    assert wallet_saved["target"]["account"] is None
    assert wallet_saved["target"]["amount"]["currency"] == "USD"

    # Save OTP row as decision="none"
    status, _h, body = _http_request(
        server.url,
        "/api/sources/syn:otp:1/label",
        method="POST",
        body={"decision": "none"},
        headers=same_origin,
    )
    assert status == 200
    assert json.loads(body)["target"] == {"decision": "none"}

    # DELETE label
    status, headers, body = _http_request(
        server.url,
        "/api/sources/syn:otp:1/label",
        method="DELETE",
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    assert json.loads(body)["deleted"] is True

    # Deleting again returns deleted=False
    status, _h, body = _http_request(
        server.url,
        "/api/sources/syn:otp:1/label",
        method="DELETE",
        headers=same_origin,
    )
    assert status == 200
    assert json.loads(body)["deleted"] is False

    # Unknown source -> 404
    status, _h, _body = _http_request(server.url, "/api/sources/does-not-exist/editor")
    assert status == 404


def test_splits_assign_and_private_export(studio_env) -> None:
    server, _store, repo = studio_env
    same_origin = {"Origin": server.url.rstrip("/")}

    # Label one row as none so export has labeled content
    status, _h, _b = _http_request(
        server.url,
        "/api/sources/syn:otp:1/label",
        method="POST",
        body={"decision": "none"},
        headers=same_origin,
    )
    assert status == 200

    # Assign splits
    status, headers, body = _http_request(
        server.url,
        "/api/splits/assign",
        method="POST",
        body={"train_ratio": 0.6, "val_ratio": 0.2, "test_ratio": 0.2, "seed": 42, "reset": True},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    split_res = json.loads(body)
    assert split_res["isolation"]["ok"] is True
    assert split_res["assigned_rows"] == 5

    # Export under PRIVATE_DATA/sms_processing/exports/test_run
    status, headers, body = _http_request(
        server.url,
        "/api/export",
        method="POST",
        body={"name": "test_run", "formats": ["format_a", "format_b"]},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    manifest = json.loads(body)
    assert manifest["contract"] == "stillcent.studio-colab-export/1"
    assert manifest["split_isolation"]["ok"] is True
    export_dir = repo / "PRIVATE_DATA" / "sms_processing" / "exports" / "test_run"
    assert (export_dir / "export_manifest.json").exists()
    assert (export_dir / "train.jsonl").exists()
    assert (export_dir / "val.jsonl").exists()
    assert (export_dir / "test.jsonl").exists()

    # Path traversal export name must be rejected with 400
    status, _h, _b = _http_request(
        server.url,
        "/api/export",
        method="POST",
        body={"name": "../escape"},
        headers=same_origin,
    )
    assert status == 400


def test_benchmarks_and_errors_endpoints(studio_env) -> None:
    server, _store, _repo = studio_env

    status, headers, body = _http_request(server.url, "/api/benchmarks")
    assert status == 200
    _assert_security_headers(headers)
    runs = json.loads(body)["runs"]
    assert len(runs) == 2
    run_ids = {r["run_id"] for r in runs}
    assert run_ids == {"run-fmt-a", "run-fmt-b"}

    # Single run detail
    status, _h, body = _http_request(server.url, "/api/benchmarks/run-fmt-a")
    assert status == 200
    detail = json.loads(body)
    assert detail["model_name"] == "synthetic-slm-1b"
    assert detail["grounding_format"] == "format_a_offsets"

    # Paginated errors
    status, headers, body = _http_request(
        server.url, "/api/benchmarks/run-fmt-a/errors?limit=10&offset=0"
    )
    assert status == 200
    _assert_security_headers(headers)
    errors = json.loads(body)
    assert errors["total"] == 1
    assert errors["items"][0]["error_type"] == "span_offset_error"
    assert errors["items"][0]["source_id"] == "syn:wallet:1"
    assert "Northwind Coffee" in errors["items"][0]["text"]

    # Error type filter mismatch -> 0 items
    status, _h, body = _http_request(
        server.url, "/api/benchmarks/run-fmt-a/errors?error_type=runtime_error"
    )
    assert status == 200
    assert json.loads(body)["total"] == 0

    # Unknown benchmark run -> 404
    status, _h, _b = _http_request(server.url, "/api/benchmarks/missing-run/errors")
    assert status == 404
