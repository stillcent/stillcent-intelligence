"""Pure-Python CI-safe unit & HTTP tests for Studio Interactive Local SLM runtime & API."""

from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from stillcent_sms.benchmark import (
    FORMAT_A_GRAMMAR_PATH,
    FORMAT_A_PROMPT_PATH,
    FORMAT_B_GRAMMAR_PATH,
    FORMAT_B_PROMPT_PATH,
    project_target_to_format_b,
)
from stillcent_sms.studio.ingest import assign_stratified_splits
from stillcent_sms.studio.slm_runtime import StudioSlmRuntime
from stillcent_sms.studio.store import StudioStore
from stillcent_sms.studio.web import CSP_POLICY, StudioWebServer

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 100% invented synthetic fixtures & fake llama.cpp doubles (zero CUDA)
# ---------------------------------------------------------------------------


def _synthetic_sources() -> list[dict[str, Any]]:
    return [
        {
            "source_id": "syn:slm:card1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-BANKA",
            "sender_family": "synbanka",
            "primary_currency": "INR",
            "received_at_iso": "2026-04-01T09:00:00Z",
            "text": "Alert: INR 1,250.00 debited from card XX4321 at Maple Roasters.",
        },
        {
            "source_id": "syn:slm:card2",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-BANKB",
            "sender_family": "synbankb",
            "primary_currency": "INR",
            "received_at_iso": "2026-04-02T10:30:00Z",
            "text": "INR 820.00 spent on card XX9012 at Harbor Bookstore today.",
        },
        {
            "source_id": "syn:slm:wallet1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "app_notification",
            "source_app_id": "com.google.android.apps.walletnfcrel",
            "source_app_display_name": "Google Wallet",
            "sender": "Google Wallet",
            "sender_family": "google_wallet",
            "primary_currency": "USD",
            "received_at_iso": "2026-04-03T12:15:00Z",
            "text": "[Google Wallet]\nCedar Bakery\n$6.50",
        },
        {
            "source_id": "syn:slm:credit1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "email_notification",
            "source_app_id": "com.google.android.gm",
            "source_app_display_name": "Gmail",
            "sender": "Gmail",
            "sender_family": "gmail",
            "primary_currency": "EUR",
            "received_at_iso": "2026-04-04T15:00:00Z",
            "text": "[Gmail]\nDemoBank\nEUR 240.00 credited to account IBAN7721 from Northstar Labs.",
        },
        {
            "source_id": "syn:slm:hardneg1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-CARD",
            "sender_family": "syncard",
            "primary_currency": "INR",
            "received_at_iso": "2026-04-05T16:00:00Z",
            "text": "Your credit card bill of INR 4,500.00 is due by 28-Apr.",
        },
        {
            "source_id": "syn:slm:otp1",
            "dataset_origin": "synthetic_multi_channel",
            "source_channel": "sms",
            "sender": "SYN-OTP",
            "sender_family": "synotp",
            "primary_currency": "INR",
            "received_at_iso": "2026-04-06T08:00:00Z",
            "text": "Your OTP is 731904 for transaction of INR 300.00. Do not share.",
        },
        {
            "source_id": "syn:slm:outgoing1",
            "dataset_origin": "real_sms",
            "source_channel": "sms",
            "sender": "ME",
            "sender_family": "me",
            "primary_currency": "INR",
            "received_at_iso": "2026-04-07T11:00:00Z",
            "is_from_me": True,
            "text": "Sure, I will transfer INR 500 later tonight.",
        },
    ]


def _gold_for(source_id: str, text: str) -> dict[str, Any]:
    if source_id == "syn:slm:card1":
        return {
            "decision": "posted",
            "amount": {
                "value": "1250.00",
                "currency": "INR",
                "evidence": {
                    "start_scalar": text.index("INR 1,250.00"),
                    "end_scalar": text.index("INR 1,250.00") + len("INR 1,250.00"),
                    "text": "INR 1,250.00",
                },
            },
            "direction": {
                "value": "debit",
                "evidence": {
                    "start_scalar": text.index("debited"),
                    "end_scalar": text.index("debited") + len("debited"),
                    "text": "debited",
                },
            },
            "account": {
                "reference": "XX4321",
                "evidence": {
                    "start_scalar": text.index("XX4321"),
                    "end_scalar": text.index("XX4321") + len("XX4321"),
                    "text": "XX4321",
                },
            },
            "counterparty": {
                "value": "Maple Roasters",
                "evidence": {
                    "start_scalar": text.index("Maple Roasters"),
                    "end_scalar": text.index("Maple Roasters") + len("Maple Roasters"),
                    "text": "Maple Roasters",
                },
            },
        }
    if source_id == "syn:slm:card2":
        return {
            "decision": "posted",
            "amount": {
                "value": "820.00",
                "currency": "INR",
                "evidence": {
                    "start_scalar": text.index("INR 820.00"),
                    "end_scalar": text.index("INR 820.00") + len("INR 820.00"),
                    "text": "INR 820.00",
                },
            },
            "direction": {
                "value": "debit",
                "evidence": {
                    "start_scalar": text.index("spent"),
                    "end_scalar": text.index("spent") + len("spent"),
                    "text": "spent",
                },
            },
            "account": {
                "reference": "XX9012",
                "evidence": {
                    "start_scalar": text.index("XX9012"),
                    "end_scalar": text.index("XX9012") + len("XX9012"),
                    "text": "XX9012",
                },
            },
            "counterparty": {
                "value": "Harbor Bookstore",
                "evidence": {
                    "start_scalar": text.index("Harbor Bookstore"),
                    "end_scalar": text.index("Harbor Bookstore") + len("Harbor Bookstore"),
                    "text": "Harbor Bookstore",
                },
            },
        }
    if source_id == "syn:slm:wallet1":
        return {
            "decision": "posted",
            "amount": {
                "value": "6.50",
                "currency": "USD",
                "evidence": {
                    "start_scalar": text.index("$6.50"),
                    "end_scalar": text.index("$6.50") + len("$6.50"),
                    "text": "$6.50",
                },
            },
            "direction": {
                "value": "debit",
                "evidence": {
                    "start_scalar": text.index("[Google Wallet]"),
                    "end_scalar": text.index("[Google Wallet]") + len("[Google Wallet]"),
                    "text": "[Google Wallet]",
                },
            },
            "account": None,
            "counterparty": {
                "value": "Cedar Bakery",
                "evidence": {
                    "start_scalar": text.index("Cedar Bakery"),
                    "end_scalar": text.index("Cedar Bakery") + len("Cedar Bakery"),
                    "text": "Cedar Bakery",
                },
            },
        }
    if source_id == "syn:slm:credit1":
        return {
            "decision": "posted",
            "amount": {
                "value": "240.00",
                "currency": "EUR",
                "evidence": {
                    "start_scalar": text.index("EUR 240.00"),
                    "end_scalar": text.index("EUR 240.00") + len("EUR 240.00"),
                    "text": "EUR 240.00",
                },
            },
            "direction": {
                "value": "credit",
                "evidence": {
                    "start_scalar": text.index("credited"),
                    "end_scalar": text.index("credited") + len("credited"),
                    "text": "credited",
                },
            },
            "account": {
                "reference": "IBAN7721",
                "evidence": {
                    "start_scalar": text.index("IBAN7721"),
                    "end_scalar": text.index("IBAN7721") + len("IBAN7721"),
                    "text": "IBAN7721",
                },
            },
            "counterparty": {
                "value": "Northstar Labs",
                "evidence": {
                    "start_scalar": text.index("Northstar Labs"),
                    "end_scalar": text.index("Northstar Labs") + len("Northstar Labs"),
                    "text": "Northstar Labs",
                },
            },
        }
    return {"decision": "none"}


class _FakeGrammar:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeLlamaModel:
    def __init__(
        self,
        model_path: str,
        *,
        gold_by_text: dict[str, dict[str, Any]],
        behavior: dict[str, Any],
    ) -> None:
        self.model_path = model_path
        self.gold_by_text = gold_by_text
        self.behavior = behavior
        self.closed = False
        self.calls: list[dict[str, Any]] = []

    def close(self) -> None:
        self.closed = True

    def create_chat_completion(
        self,
        *,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        grammar: Any,
        seed: int,
    ) -> dict[str, Any]:
        system_prompt = messages[0]["content"]
        payload = json.loads(messages[1]["content"])
        msg_text = payload["message"]

        self.calls.append(
            {
                "system_prompt": system_prompt,
                "message": msg_text,
                "grammar": grammar,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "seed": seed,
            }
        )

        # Optional synchronization hook for stop / 409 concurrency tests
        gate: threading.Event | None = self.behavior.get("block_event")
        started_event: threading.Event | None = self.behavior.get("started_event")
        if started_event is not None:
            started_event.set()
        if gate is not None:
            gate.wait(timeout=5.0)
        delay_s = float(self.behavior.get("delay_s", 0.0))
        if delay_s > 0.0:
            time.sleep(delay_s)

        if self.behavior.get("malformed"):
            return {
                "choices": [{"message": {"content": '{"decision": "posted", '}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 12},
            }

        gold = self.gold_by_text.get(msg_text, {"decision": "none"})
        is_format_b = (
            grammar is not None and grammar.path.name == "sms-extractor-text-only.gbnf"
        ) or system_prompt.startswith("stillcent.extractor-prompt-text-only/1")
        if is_format_b:
            content = json.dumps(project_target_to_format_b(gold), ensure_ascii=False)
            completion_tokens = 24
        else:
            content = json.dumps(gold, ensure_ascii=False)
            completion_tokens = 38
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 160, "completion_tokens": completion_tokens},
        }


def _init_temp_studio_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".gitignore").write_text("PRIVATE_DATA/\nMODELS/\n", encoding="utf-8")
    for rel in (
        FORMAT_A_PROMPT_PATH,
        FORMAT_A_GRAMMAR_PATH,
        FORMAT_B_PROMPT_PATH,
        FORMAT_B_GRAMMAR_PATH,
    ):
        dest = repo / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((REPO_ROOT / rel).read_bytes())

    models_dir = repo / "MODELS"
    models_dir.mkdir()
    (models_dir / "Synth-SLM-A-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * (2 * 1024 * 1024))
    (models_dir / "Synth-SLM-B-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * (1 * 1024 * 1024))
    (models_dir / "ignore-readme.txt").write_text("not a gguf\n", encoding="utf-8")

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
        with urlopen(req, timeout=10) as resp:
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
def slm_env(tmp_path: Path):
    repo = _init_temp_studio_repo(tmp_path)
    db_path = repo / "PRIVATE_DATA" / "sms_processing" / "studio" / "studio_slm.sqlite3"
    store = StudioStore(db_path)
    sources = _synthetic_sources()
    store.upsert_sources(sources)

    gold_by_text = {row["text"]: _gold_for(row["source_id"], row["text"]) for row in sources}
    # Label card1, card2, credit1, hardneg1; leave wallet1 unlabeled for draft_label & mixed slice tests
    for sid in ("syn:slm:card1", "syn:slm:card2", "syn:slm:credit1", "syn:slm:hardneg1"):
        row = next(s for s in sources if s["source_id"] == sid)
        store.save_label(sid, _gold_for(sid, row["text"]))

    behavior: dict[str, Any] = {}
    created_models: list[_FakeLlamaModel] = []
    created_grammars: list[_FakeGrammar] = []

    def fake_model_factory(**kwargs: Any) -> _FakeLlamaModel:
        mdl = _FakeLlamaModel(
            kwargs["model_path"],
            gold_by_text=gold_by_text,
            behavior=behavior,
        )
        created_models.append(mdl)
        return mdl

    def fake_grammar_factory(path: Path) -> _FakeGrammar:
        gram = _FakeGrammar(path)
        created_grammars.append(gram)
        return gram

    runtime = StudioSlmRuntime(
        repo,
        model_factory=fake_model_factory,
        grammar_factory=fake_grammar_factory,
    )
    server = StudioWebServer(store, repo, host="127.0.0.1", port=0, slm_runtime=runtime)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "server": server,
            "store": store,
            "repo": repo,
            "runtime": runtime,
            "behavior": behavior,
            "created_models": created_models,
            "created_grammars": created_grammars,
            "same_origin": {"Origin": server.url.rstrip("/")},
        }
    finally:
        behavior_gate = behavior.get("block_event")
        if isinstance(behavior_gate, threading.Event):
            behavior_gate.set()
        server.shutdown()
        thread.join(timeout=5)
        store.close()


# ---------------------------------------------------------------------------
# 1. GBNF trailing-whitespace fix verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "grammar_rel_path",
    [FORMAT_A_GRAMMAR_PATH, FORMAT_B_GRAMMAR_PATH],
)
def test_gbnf_root_disallows_trailing_whitespace(grammar_rel_path: Path) -> None:
    raw_bytes = (REPO_ROOT / grammar_rel_path).read_bytes()
    assert b"\r" not in raw_bytes, f"{grammar_rel_path} must use Unix LF line endings"
    lines = raw_bytes.decode("utf-8").splitlines()
    root_lines = [line for line in lines if line.startswith("root ::=")]
    assert len(root_lines) == 1
    assert root_lines[0] == "root ::= ws (none | abstain | posted)"
    assert not root_lines[0].endswith(" ws")


# ---------------------------------------------------------------------------
# 2. Model discovery, load, switch, unload & validation
# ---------------------------------------------------------------------------


def test_model_discovery_load_switch_and_unload(slm_env: dict[str, Any]) -> None:
    server = slm_env["server"]
    same_origin = slm_env["same_origin"]
    created_models: list[_FakeLlamaModel] = slm_env["created_models"]

    # Initial status discovers both GGUFs (ignoring .txt) and returns default prompts
    status, headers, body = _http_request(server.url, "/api/slm/status")
    assert status == 200
    _assert_security_headers(headers)
    data = json.loads(body)
    names = [m["name"] for m in data["models"]]
    assert names == ["Synth-SLM-A-Q4_K_M.gguf", "Synth-SLM-B-Q4_K_M.gguf"]
    assert all(m["size_mb"] >= 1.0 for m in data["models"])
    assert data["runtime"]["loaded"] is False
    assert data["runtime"]["state"] == "idle"
    assert "format_a_offsets" in data["default_prompts"]
    assert "format_b_text_only" in data["default_prompts"]

    # Inference before loading -> 400
    status, _h, body = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:card1"},
        headers=same_origin,
    )
    assert status == 400
    assert "loaded" in json.loads(body)["error"].lower()

    # Path traversal rejected -> 400
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "../escape.gguf"},
        headers=same_origin,
    )
    assert status == 400

    # Load model A
    status, headers, body = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-A-Q4_K_M.gguf", "n_ctx": 2048, "n_gpu_layers": 0, "seed": 7},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    rt = json.loads(body)["runtime"]
    assert rt["loaded"] is True
    assert rt["model_name"] == "Synth-SLM-A-Q4_K_M"
    assert rt["n_ctx"] == 2048
    assert rt["seed"] == 7
    assert len(created_models) == 1
    assert created_models[0].closed is False

    # Switching to model B cleanly unloads/closes model A first
    status, _h, body = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-B-Q4_K_M.gguf"},
        headers=same_origin,
    )
    assert status == 200
    rt2 = json.loads(body)["runtime"]
    assert rt2["loaded"] is True
    assert rt2["model_name"] == "Synth-SLM-B-Q4_K_M"
    assert len(created_models) == 2
    assert created_models[0].closed is True
    assert created_models[1].closed is False

    # Unload releases model B cleanly
    status, headers, body = _http_request(
        server.url,
        "/api/slm/unload",
        method="POST",
        body={},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    rt3 = json.loads(body)["runtime"]
    assert rt3["loaded"] is False
    assert rt3["model_name"] is None
    assert created_models[1].closed is True


# ---------------------------------------------------------------------------
# 3. Level 1: Single-Sample X-Ray (Format A, Format B, Both, prompt, draft, malformed, excluded)
# ---------------------------------------------------------------------------


def test_level1_run_sample_formats_prompt_draft_malformed_and_prefilter(
    slm_env: dict[str, Any],
) -> None:
    server = slm_env["server"]
    same_origin = slm_env["same_origin"]
    behavior = slm_env["behavior"]
    created_models: list[_FakeLlamaModel] = slm_env["created_models"]
    created_grammars: list[_FakeGrammar] = slm_env["created_grammars"]

    # Load model A
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-A-Q4_K_M.gguf"},
        headers=same_origin,
    )
    assert status == 200
    model = created_models[-1]

    # 1. Format A only on labeled row
    status, headers, body = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:card1", "format": "format_a", "grammar_enabled": True},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    res_a = json.loads(body)
    assert res_a["formats"] == ["format_a_offsets"]
    assert res_a["is_labeled"] is True
    assert res_a["prefilter_excluded"] is False
    fmt_a = res_a["results"]["format_a_offsets"]
    assert fmt_a["decision"] == "posted"
    assert fmt_a["strict_exact_match"] is True
    assert fmt_a["field_matches"]["amount_currency_match"] is True
    assert fmt_a["field_matches"]["counterparty_match"] is True
    assert fmt_a["finish_reason"] == "stop"
    assert fmt_a["completion_tokens"] == 38
    assert created_grammars[-1].path.name == "sms-extractor.gbnf"
    assert created_grammars[-1].reset_calls >= 1

    # 2. Format B with custom system_prompt override & grammar_enabled=False
    custom_prompt = "stillcent.extractor-prompt-text-only/1\nCUSTOM_OVERRIDE_MARKER"
    status, _h, body = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={
            "source_id": "syn:slm:card1",
            "format": "format_b",
            "grammar_enabled": False,
            "system_prompt": custom_prompt,
        },
        headers=same_origin,
    )
    assert status == 200
    res_b = json.loads(body)
    assert res_b["formats"] == ["format_b_text_only"]
    assert res_b["results"]["format_b_text_only"]["strict_exact_match"] is True
    assert model.calls[-1]["system_prompt"] == custom_prompt
    assert model.calls[-1]["grammar"] is None

    # 3. Both (A vs B) on unlabeled wallet row -> returns valid draft_label & draft_tokens
    status, _h, body = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:wallet1", "format": "both", "grammar_enabled": True},
        headers=same_origin,
    )
    assert status == 200
    res_both = json.loads(body)
    assert res_both["formats"] == ["format_a_offsets", "format_b_text_only"]
    assert res_both["is_labeled"] is False
    assert res_both["gold"] is None
    for fmt_key in ("format_a_offsets", "format_b_text_only"):
        r = res_both["results"][fmt_key]
        assert r["decision"] == "posted"
        assert r["strict_exact_match"] is None
        assert r["draft_label"] is not None
        assert r["draft_label"]["amount"]["currency"] == "USD"
        assert r["draft_label"]["account"] is None
        assert r["draft_tokens"]["amount_tokens"]
        assert r["draft_tokens"]["counterparty_tokens"]

    # 4. Prefilter-excluded OTP row still runs single-sample X-Ray and flags prefilter_excluded=True
    status, _h, body = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:otp1", "format": "format_b"},
        headers=same_origin,
    )
    assert status == 200
    res_otp = json.loads(body)
    assert res_otp["prefilter_excluded"] is True
    assert res_otp["prefilter_decision"] == "exclude"
    assert res_otp["results"]["format_b_text_only"]["prefilter_excluded"] is True

    # 5. Malformed model output reports decision="malformed" and reason_code
    behavior["malformed"] = True
    try:
        status, _h, body = _http_request(
            server.url,
            "/api/slm/run-sample",
            method="POST",
            body={"source_id": "syn:slm:card1", "format": "format_b"},
            headers=same_origin,
        )
        assert status == 200
        res_bad = json.loads(body)["results"]["format_b_text_only"]
        assert res_bad["decision"] == "malformed"
        assert res_bad["reason_code"] == "extractor_malformed_json"
        assert res_bad["draft_label"] is None
        assert res_bad["strict_exact_match"] is False
    finally:
        behavior["malformed"] = False

    # 6. Unknown source_id -> 404
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:missing"},
        headers=same_origin,
    )
    assert status == 404


# ---------------------------------------------------------------------------
# 4. Level 2: Slice Runner, limit, stop, 409 conflict, save + privacy check
# ---------------------------------------------------------------------------


def test_level2_slice_runner_limit_mixed_rows_and_save_privacy(slm_env: dict[str, Any]) -> None:
    server = slm_env["server"]
    runtime: StudioSlmRuntime = slm_env["runtime"]
    same_origin = slm_env["same_origin"]

    # Load model A
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-A-Q4_K_M.gguf"},
        headers=same_origin,
    )
    assert status == 200

    # 1. Start slice with limit=2 -> skips prefilter-excluded (otp1 + outgoing1) and respects limit
    status, headers, body = _http_request(
        server.url,
        "/api/slm/run-slice",
        method="POST",
        body={"filters": {}, "limit": 2, "format": "format_b"},
        headers=same_origin,
    )
    assert status == 202
    _assert_security_headers(headers)
    init_job = json.loads(body)
    assert init_job["kind"] == "slice"
    assert init_job["eligible_count"] == 5  # card1, card2, wallet1, credit1, hardneg1
    assert init_job["skipped_excluded_count"] >= 1  # otp1 (and outgoing excluded)
    assert init_job["row_count"] == 2
    assert init_job["total"] == 2

    runtime.wait_for_job(timeout=10.0)
    status, _h, body = _http_request(server.url, "/api/slm/job")
    assert status == 200
    done_limited = json.loads(body)
    assert done_limited["status"] == "completed"
    assert done_limited["completed"] == 2
    assert len(done_limited["results"]) == 2
    ran_ids = {r["source_id"] for r in done_limited["results"]}
    assert "syn:slm:otp1" not in ran_ids
    assert "syn:slm:outgoing1" not in ran_ids

    # 2. Run full slice (limit=None) -> covers both labeled (4) and unlabeled (1: wallet1) rows
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/run-slice",
        method="POST",
        body={"filters": {}, "limit": None, "format": "format_b"},
        headers=same_origin,
    )
    assert status == 202
    runtime.wait_for_job(timeout=10.0)

    status, _h, body = _http_request(server.url, "/api/slm/job")
    assert status == 200
    full_job = json.loads(body)
    assert full_job["status"] == "completed"
    assert full_job["completed"] == 5
    assert full_job["exact_count"] == 4
    assert full_job["unlabeled_count"] == 1
    assert full_job["malformed_count"] == 0
    assert full_job["mismatch_count"] == 0

    # 3. Save labeled results to SQLite + aggregate-safe report.json (ZERO raw message text)
    status, headers, body = _http_request(
        server.url,
        "/api/slm/job/save",
        method="POST",
        body={},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    saved = json.loads(body)
    assert len(saved["saved_run_ids"]) == 1
    run_id = saved["saved_run_ids"][0]
    report_path = Path(saved["runs"][0]["report_path"])
    assert report_path.is_file()
    assert "PRIVATE_DATA/sms_processing/benchmarks/" in report_path.as_posix()
    raw_report = report_path.read_text(encoding="utf-8")
    for forbidden in (
        "Maple Roasters",
        "Harbor Bookstore",
        "Cedar Bakery",
        "Northstar Labs",
        "XX4321",
        "IBAN7721",
        "731904",
    ):
        assert forbidden not in raw_report

    # Saved run is persisted in SQLite and visible in GET /api/benchmarks
    status, _h, body = _http_request(server.url, "/api/benchmarks")
    assert status == 200
    run_ids = [r["run_id"] for r in json.loads(body)["runs"]]
    assert run_id in run_ids


def test_level2_concurrent_conflict_409_and_stop(slm_env: dict[str, Any]) -> None:
    server = slm_env["server"]
    runtime: StudioSlmRuntime = slm_env["runtime"]
    behavior = slm_env["behavior"]
    same_origin = slm_env["same_origin"]

    status, _h, _b = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-A-Q4_K_M.gguf"},
        headers=same_origin,
    )
    assert status == 200

    # Block the fake model on the first row so we can test 409 conflict & stop deterministically
    started_event = threading.Event()
    block_event = threading.Event()
    behavior["started_event"] = started_event
    behavior["block_event"] = block_event

    status, _h, _b = _http_request(
        server.url,
        "/api/slm/run-slice",
        method="POST",
        body={"filters": {}, "limit": None, "format": "format_a"},
        headers=same_origin,
    )
    assert status == 202
    assert started_event.wait(timeout=5.0), "worker did not start inference in time"

    # Concurrent start -> 409 Conflict
    status, headers, body = _http_request(
        server.url,
        "/api/slm/run-slice",
        method="POST",
        body={"filters": {}, "format": "format_a"},
        headers=same_origin,
    )
    assert status == 409
    _assert_security_headers(headers)
    assert "running" in json.loads(body)["error"].lower() or "busy" in json.loads(body)["error"].lower()

    # Concurrent run-sample -> 409 Conflict
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/run-sample",
        method="POST",
        body={"source_id": "syn:slm:card1", "format": "format_a"},
        headers=same_origin,
    )
    assert status == 409

    # Stop job cleanly, then release the blocked first row
    status, headers, _b = _http_request(
        server.url,
        "/api/slm/job/stop",
        method="POST",
        body={},
        headers=same_origin,
    )
    assert status == 200
    _assert_security_headers(headers)
    block_event.set()

    stopped_job = runtime.wait_for_job(timeout=5.0)
    assert stopped_job["status"] == "stopped"
    assert stopped_job["completed"] == 1
    assert stopped_job["completed"] < stopped_job["total"]


# ---------------------------------------------------------------------------
# 5. Level 3: Official studio-test Benchmark (fail-closed split isolation + auto-save)
# ---------------------------------------------------------------------------


def test_level3_benchmark_fail_closed_and_autosave(slm_env: dict[str, Any]) -> None:
    server = slm_env["server"]
    store: StudioStore = slm_env["store"]
    runtime: StudioSlmRuntime = slm_env["runtime"]
    same_origin = slm_env["same_origin"]

    # Load model A
    status, _h, _b = _http_request(
        server.url,
        "/api/slm/load",
        method="POST",
        body={"gguf": "Synth-SLM-A-Q4_K_M.gguf"},
        headers=same_origin,
    )
    assert status == 200

    # 1. Introduce a split-isolation leak: two rows sharing exact template in train & test
    store.upsert_sources(
        [
            {
                "source_id": "syn:slm:leak1",
                "dataset_origin": "synthetic_multi_channel",
                "source_channel": "sms",
                "sender": "SYN-LEAK",
                "sender_family": "synleak",
                "primary_currency": "INR",
                "received_at_iso": "2026-04-08T09:00:00Z",
                "split": "test",
                "text": "Alert: INR 1,250.00 debited from card XX4321 at Maple Roasters.",
            }
        ]
    )
    store._conn.execute("UPDATE sources SET split = 'train' WHERE source_id = 'syn:slm:card1'")
    store._conn.commit()

    status, _h, body = _http_request(
        server.url,
        "/api/slm/run-benchmark",
        method="POST",
        body={"format": "both"},
        headers=same_origin,
    )
    assert status == 400
    assert "isolation" in json.loads(body)["error"].lower()

    # 2. Repair splits cleanly via assign_stratified_splits and ensure labeled rows land in test
    assign_stratified_splits(store, train_ratio=0.4, val_ratio=0.2, test_ratio=0.4, seed=42, reset=True)
    # Guarantee at least one labeled row is in test while preserving isolation
    if not store.iter_labeled_rows(split="test"):
        store._conn.execute("UPDATE sources SET split = 'test' WHERE source_id = 'syn:slm:credit1'")
        store._conn.commit()

    status, headers, body = _http_request(
        server.url,
        "/api/slm/run-benchmark",
        method="POST",
        body={"format": "both", "grammar_enabled": True},
        headers=same_origin,
    )
    assert status == 202
    _assert_security_headers(headers)
    init_bench = json.loads(body)
    assert init_bench["kind"] == "benchmark"
    assert init_bench["formats"] == ["format_a_offsets", "format_b_text_only"]

    finished = runtime.wait_for_job(timeout=10.0)
    assert finished["status"] == "completed"
    assert len(finished["saved_run_ids"]) == 2

    # Both Format A and Format B runs auto-saved to SQLite and aggregate-safe report.json
    repo: Path = slm_env["repo"]
    status, _h, body = _http_request(server.url, "/api/benchmarks")
    assert status == 200
    runs = json.loads(body)["runs"]
    saved_by_id = {r["run_id"]: r for r in runs}
    for run_id in finished["saved_run_ids"]:
        assert run_id in saved_by_id
        assert saved_by_id[run_id]["dataset_source"] == "studio-test"
        assert saved_by_id[run_id]["split"] == "test"
        report_file = repo / "PRIVATE_DATA" / "sms_processing" / "benchmarks" / run_id / "report.json"
        assert report_file.is_file()
        raw = report_file.read_text(encoding="utf-8")
        for forbidden in ("Maple Roasters", "Harbor Bookstore", "Northstar Labs", "XX4321"):
            assert forbidden not in raw


# ---------------------------------------------------------------------------
# 6. Security: Cross-origin POST rejection (403) across all /api/slm/* routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/slm/load", {"gguf": "Synth-SLM-A-Q4_K_M.gguf"}),
        ("/api/slm/unload", {}),
        ("/api/slm/run-sample", {"source_id": "syn:slm:card1"}),
        ("/api/slm/run-slice", {"filters": {}}),
        ("/api/slm/run-benchmark", {"format": "both"}),
        ("/api/slm/job/stop", {}),
        ("/api/slm/job/save", {}),
    ],
)
def test_slm_post_endpoints_reject_cross_origin_403(
    slm_env: dict[str, Any],
    path: str,
    payload: dict[str, Any],
) -> None:
    server = slm_env["server"]
    status, headers, body = _http_request(
        server.url,
        path,
        method="POST",
        body=payload,
        headers={"Origin": "https://evil.example"},
    )
    assert status == 403
    _assert_security_headers(headers)
    assert "cross-origin" in json.loads(body)["error"].lower()
