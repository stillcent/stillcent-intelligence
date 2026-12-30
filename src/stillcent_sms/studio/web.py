"""Loopback-only HTTP server and REST API for StillCent Dataset Studio."""

from __future__ import annotations

import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from ..currency import ISO_MINOR_UNITS
from ..provenance import PrivateArtifactError, require_private_output
from .categorizer import CATEGORY_SPECS
from .ingest import assign_stratified_splits, export_colab_jsonl
from .slm_runtime import (
    SlmBusyError,
    SlmNotLoadedError,
    SlmRuntimeError,
    StudioSlmRuntime,
)
from .store import StudioStore
from .tokenizer import (
    build_and_validate_target,
    compute_analyzer_prefill,
    tokenize_for_editor,
)


MAX_REQUEST_BYTES = 1_000_000
ASSET_ROOT = Path(__file__).with_name("assets")
ALLOWED_ASSETS = frozenset({"index.html", "styles.css", "charts.js", "app.js"})
CSP_POLICY = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
_SAFE_EXPORT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class StudioWebServer:
    """Local loopback-only web server for the StillCent Dataset Studio UI."""

    def __init__(
        self,
        store: StudioStore,
        repo_root: Path,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        slm_runtime: StudioSlmRuntime | None = None,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("Dataset Studio server may bind only to 127.0.0.1")
        self.store = store
        self.repo_root = Path(repo_root).resolve()
        self.host = host
        self.slm_runtime = (
            slm_runtime if slm_runtime is not None else StudioSlmRuntime(self.repo_root)
        )
        self._server = ThreadingHTTPServer((host, port), self._handler_type())
        self.port = int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def serve_forever(self) -> None:
        self._server.serve_forever()

    def shutdown(self) -> None:
        self.slm_runtime.stop_job()
        self._server.shutdown()
        self._server.server_close()

    def close(self) -> None:
        self.slm_runtime.stop_job()
        self._server.server_close()

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        store = self.store
        repo_root = self.repo_root
        slm_runtime = self.slm_runtime

        class Handler(BaseHTTPRequestHandler):
            server_version = "StillCentDatasetStudio"
            sys_version = ""

            def log_message(self, _format: str, *_args: object) -> None:
                # Never log request URLs or query strings: they can contain private search terms.
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                query = parse_qs(parsed.query)

                if path == "/":
                    self._serve_asset("index.html")
                    return
                if path.startswith("/assets/"):
                    asset_name = path.removeprefix("/assets/")
                    self._serve_asset(asset_name)
                    return
                if path.startswith("/api/"):
                    self._handle_api_get(path, query)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._check_same_origin():
                    return
                parsed = urlparse(self.path)
                if not parsed.path.startswith("/api/"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})
                    return
                self._handle_api_post(parsed.path)

            def do_DELETE(self) -> None:  # noqa: N802
                if not self._check_same_origin():
                    return
                parsed = urlparse(self.path)
                if not parsed.path.startswith("/api/"):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})
                    return
                self._handle_api_delete(parsed.path)

            def _expected_origin(self) -> str:
                address, bound_port = self.server.server_address
                return f"http://{address}:{bound_port}"

            def _check_same_origin(self) -> bool:
                origin = self.headers.get("Origin")
                if origin is not None and origin != self._expected_origin():
                    self._send_json(
                        HTTPStatus.FORBIDDEN,
                        {"error": "cross-origin request rejected"},
                    )
                    return False
                return True

            def _handle_api_get(self, path: str, query: dict[str, list[str]]) -> None:
                try:
                    if path == "/api/overview":
                        overview = dict(store.overview_stats())
                        overview["currencies"] = sorted(ISO_MINOR_UNITS.keys())
                        overview["currency_minor_units"] = dict(ISO_MINOR_UNITS)
                        overview["category_specs"] = CATEGORY_SPECS
                        self._send_json(HTTPStatus.OK, overview)
                        return

                    if path == "/api/sources":
                        labeled = _parse_optional_bool(_one(query, "labeled"))
                        reps_only = _parse_optional_bool(_one(query, "representatives_only")) is True
                        limit = _parse_int(_one(query, "limit"), default=50, minimum=1, maximum=500)
                        offset = _parse_int(_one(query, "offset"), default=0, minimum=0)
                        result = store.query_sources(
                            macro_group=_one(query, "macro_group"),
                            category=_one(query, "category"),
                            prefilter_decision=_one(query, "prefilter_decision"),
                            split=_one(query, "split"),
                            source_channel=_one(query, "source_channel"),
                            sender_family=_one(query, "sender_family"),
                            received_month=_one(query, "received_month"),
                            dataset_origin=_one(query, "dataset_origin"),
                            labeled=labeled,
                            representatives_only=reps_only,
                            search=_one(query, "search"),
                            limit=limit,
                            offset=offset,
                        )
                        self._send_json(HTTPStatus.OK, result)
                        return

                    editor_source_id = _match_source_subpath(path, "editor")
                    if editor_source_id is not None:
                        source = store.get_source(editor_source_id)
                        if source is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": "source not found"})
                            return
                        tokens = tokenize_for_editor(source["text"])
                        response: dict[str, Any] = {
                            "source": source,
                            "tokens": tokens,
                            "label": source.get("label"),
                            "template_row_count": int(source.get("template_row_count", 1)),
                            "template_slm_count": int(source.get("template_slm_count", 0)),
                            "is_blinded_split": source.get("split") == "test",
                        }
                        if _one(query, "include_prefill") in {"1", "true", "True"}:
                            response["analyzer_prefill"] = compute_analyzer_prefill(
                                source["text"],
                                primary_currency=source.get("primary_currency") or "INR",
                            )
                        self._send_json(HTTPStatus.OK, response)
                        return

                    if path == "/api/benchmarks":
                        self._send_json(HTTPStatus.OK, {"runs": store.list_benchmark_runs()})
                        return

                    if path == "/api/slm/status":
                        self._send_json(HTTPStatus.OK, slm_runtime.full_status())
                        return

                    if path == "/api/slm/job":
                        self._send_json(HTTPStatus.OK, slm_runtime.get_job())
                        return

                    bench_errors_run_id = _match_benchmark_subpath(path, "errors")
                    if bench_errors_run_id is not None:
                        if store.get_benchmark_run(bench_errors_run_id) is None:
                            self._send_json(
                                HTTPStatus.NOT_FOUND, {"error": "benchmark run not found"}
                            )
                            return
                        limit = _parse_int(_one(query, "limit"), default=50, minimum=1, maximum=500)
                        offset = _parse_int(_one(query, "offset"), default=0, minimum=0)
                        error_type = _one(query, "error_type")
                        errors = store.get_benchmark_errors(
                            bench_errors_run_id,
                            limit=limit,
                            offset=offset,
                            error_type=error_type,
                        )
                        self._send_json(HTTPStatus.OK, errors)
                        return

                    bench_run_id = _match_benchmark_id(path)
                    if bench_run_id is not None:
                        run = store.get_benchmark_run(bench_run_id)
                        if run is None:
                            self._send_json(
                                HTTPStatus.NOT_FOUND, {"error": "benchmark run not found"}
                            )
                            return
                        self._send_json(HTTPStatus.OK, run)
                        return

                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})
                except SlmBusyError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (
                    SlmNotLoadedError,
                    SlmRuntimeError,
                    PrivateArtifactError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "local studio query failed"},
                    )

            def _handle_api_post(self, path: str) -> None:
                try:
                    validate_source_id = _match_source_subpath(path, "validate")
                    if validate_source_id is not None:
                        source = store.get_source(validate_source_id)
                        if source is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": "source not found"})
                            return
                        payload = self._read_json(allow_empty=False)
                        result = _run_target_validation(source, payload)
                        self._send_json(HTTPStatus.OK, result)
                        return

                    label_source_id = _match_source_subpath(path, "label")
                    if label_source_id is not None:
                        source = store.get_source(label_source_id)
                        if source is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": "source not found"})
                            return
                        payload = self._read_json(allow_empty=False)
                        if isinstance(payload.get("target"), dict):
                            target = payload["target"]
                        else:
                            validation = _run_target_validation(source, payload)
                            if not validation.get("valid") or not isinstance(
                                validation.get("target"), dict
                            ):
                                self._send_json(
                                    HTTPStatus.BAD_REQUEST,
                                    {"error": validation.get("error") or "invalid label target"},
                                )
                                return
                            target = validation["target"]

                        saved = store.save_label(
                            label_source_id,
                            target,
                            label_origin=str(payload.get("label_origin") or "human"),
                            notes=str(payload.get("notes") or ""),
                            used_analyzer_prefill=bool(
                                payload.get("used_analyzer_prefill", False)
                            ),
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {"source_id": label_source_id, "label": saved, "target": target},
                        )
                        return

                    if path == "/api/splits/assign":
                        payload = self._read_json(allow_empty=True)
                        kwargs: dict[str, Any] = {}
                        for key in ("train_ratio", "val_ratio", "test_ratio"):
                            if key in payload and payload[key] is not None:
                                kwargs[key] = float(payload[key])
                        if "seed" in payload and payload["seed"] is not None:
                            kwargs["seed"] = int(payload["seed"])
                        if "reset" in payload:
                            kwargs["reset"] = bool(payload["reset"])
                        summary = assign_stratified_splits(store, **kwargs)
                        self._send_json(HTTPStatus.OK, summary)
                        return

                    if path == "/api/export":
                        payload = self._read_json(allow_empty=True)
                        export_name = str(payload.get("name") or "colab_export").strip()
                        if not _SAFE_EXPORT_NAME_RE.fullmatch(export_name) or ".." in export_name:
                            raise ValueError("export name must be a safe directory name")
                        candidate = (
                            repo_root
                            / "PRIVATE_DATA"
                            / "sms_processing"
                            / "exports"
                            / export_name
                        )
                        output_dir = require_private_output(repo_root, candidate)
                        raw_formats = payload.get("formats")
                        if raw_formats is None:
                            formats = ("format_a", "format_b")
                        elif isinstance(raw_formats, list) and all(
                            isinstance(f, str) for f in raw_formats
                        ):
                            formats = tuple(raw_formats)
                        else:
                            raise ValueError("formats must be a list of strings")
                        manifest = export_colab_jsonl(
                            store,
                            repo_root,
                            output_dir,
                            formats=formats,
                            include_prefilter_excluded=bool(
                                payload.get("include_prefilter_excluded", False)
                            ),
                        )
                        self._send_json(HTTPStatus.OK, manifest)
                        return

                    if path == "/api/slm/load":
                        payload = self._read_json(allow_empty=False)
                        gguf = payload.get("gguf")
                        if not isinstance(gguf, str) or not gguf.strip():
                            raise ValueError("gguf is required")
                        n_ctx = (
                            int(payload["n_ctx"])
                            if payload.get("n_ctx") is not None
                            else 4096
                        )
                        n_gpu_layers = (
                            int(payload["n_gpu_layers"])
                            if payload.get("n_gpu_layers") is not None
                            else -1
                        )
                        seed = int(payload["seed"]) if payload.get("seed") is not None else 0
                        runtime_status = slm_runtime.load(
                            gguf,
                            n_ctx=n_ctx,
                            n_gpu_layers=n_gpu_layers,
                            seed=seed,
                        )
                        self._send_json(HTTPStatus.OK, {"runtime": runtime_status})
                        return

                    if path == "/api/slm/unload":
                        self._read_json(allow_empty=True)
                        runtime_status = slm_runtime.unload()
                        self._send_json(HTTPStatus.OK, {"runtime": runtime_status})
                        return

                    if path == "/api/slm/run-sample":
                        payload = self._read_json(allow_empty=False)
                        source_id = payload.get("source_id")
                        if not isinstance(source_id, str) or not source_id.strip():
                            raise ValueError("source_id is required")
                        source = store.get_source(source_id)
                        if source is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": "source not found"})
                            return
                        fmt = payload.get("format", "both")
                        grammar_enabled = bool(payload.get("grammar_enabled", True))
                        system_prompt = payload.get("system_prompt")
                        max_tokens = (
                            int(payload["max_tokens"])
                            if payload.get("max_tokens") is not None
                            else 512
                        )
                        result = slm_runtime.run_sample(
                            source,
                            fmt=fmt,
                            grammar_enabled=grammar_enabled,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens,
                        )
                        self._send_json(HTTPStatus.OK, result)
                        return

                    if path == "/api/slm/run-slice":
                        payload = self._read_json(allow_empty=True)
                        raw_filters = payload.get("filters")
                        if raw_filters is not None and not isinstance(raw_filters, dict):
                            raise ValueError("filters must be an object")
                        raw_limit = payload.get("limit")
                        limit = (
                            int(raw_limit)
                            if raw_limit is not None and raw_limit != ""
                            else None
                        )
                        fmt = payload.get("format", "format_a_offsets")
                        grammar_enabled = bool(payload.get("grammar_enabled", True))
                        system_prompt = payload.get("system_prompt")
                        max_tokens = (
                            int(payload["max_tokens"])
                            if payload.get("max_tokens") is not None
                            else 512
                        )
                        job = slm_runtime.start_slice_job(
                            store,
                            filters=raw_filters,
                            limit=limit,
                            fmt=fmt,
                            grammar_enabled=grammar_enabled,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens,
                        )
                        self._send_json(HTTPStatus.ACCEPTED, job)
                        return

                    if path == "/api/slm/run-benchmark":
                        payload = self._read_json(allow_empty=True)
                        fmt = payload.get("format", "both")
                        grammar_enabled = bool(payload.get("grammar_enabled", True))
                        system_prompt = payload.get("system_prompt")
                        max_tokens = (
                            int(payload["max_tokens"])
                            if payload.get("max_tokens") is not None
                            else 512
                        )
                        job = slm_runtime.start_benchmark_job(
                            store,
                            fmt=fmt,
                            grammar_enabled=grammar_enabled,
                            system_prompt=system_prompt,
                            max_tokens=max_tokens,
                        )
                        self._send_json(HTTPStatus.ACCEPTED, job)
                        return

                    if path == "/api/slm/job/stop":
                        self._read_json(allow_empty=True)
                        summary = slm_runtime.stop_job()
                        self._send_json(HTTPStatus.OK, summary)
                        return

                    if path == "/api/slm/job/save":
                        self._read_json(allow_empty=True)
                        saved = slm_runtime.save_job_to_benchmarks(store)
                        self._send_json(HTTPStatus.OK, saved)
                        return

                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})
                except SlmBusyError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (
                    SlmNotLoadedError,
                    SlmRuntimeError,
                    PrivateArtifactError,
                    KeyError,
                    TypeError,
                    ValueError,
                ) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "local studio operation failed"},
                    )

            def _handle_api_delete(self, path: str) -> None:
                try:
                    label_source_id = _match_source_subpath(path, "label")
                    if label_source_id is not None:
                        source = store.get_source(label_source_id)
                        if source is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": "source not found"})
                            return
                        deleted = store.delete_label(label_source_id)
                        self._send_json(
                            HTTPStatus.OK,
                            {"source_id": label_source_id, "deleted": bool(deleted)},
                        )
                        return
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "endpoint not found"})
                except (PrivateArtifactError, KeyError, TypeError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "local studio delete failed"},
                    )

            def _read_json(self, *, allow_empty: bool) -> dict[str, Any]:
                raw_length = self.headers.get("Content-Length")
                if raw_length is None or raw_length.strip() == "":
                    if allow_empty:
                        return {}
                    raise ValueError("request body is required")
                try:
                    length = int(raw_length)
                except ValueError as exc:
                    raise ValueError("request length is invalid") from exc
                if length == 0 and allow_empty:
                    return {}
                if length < 1 or length > MAX_REQUEST_BYTES:
                    raise ValueError("request size is invalid")
                content_type = self.headers.get("Content-Type", "")
                if content_type and not content_type.startswith("application/json"):
                    raise ValueError("application/json request required")
                body = self.rfile.read(length)
                try:
                    value = json.loads(body)
                except json.JSONDecodeError as exc:
                    raise ValueError("request JSON is malformed") from exc
                if not isinstance(value, dict):
                    raise ValueError("request JSON must be an object")
                return value

            def _serve_asset(self, name: str) -> None:
                if name not in ALLOWED_ASSETS:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset not found"})
                    return
                asset_path = ASSET_ROOT / name
                try:
                    payload = asset_path.read_bytes()
                except OSError:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "asset unavailable"},
                    )
                    return
                content_type = mimetypes.guess_type(asset_path.name)[0] or "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self._write_security_headers()
                self.send_header("Content-Type", f"{content_type}; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _send_json(self, status: HTTPStatus, value: Any) -> None:
                payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._write_security_headers()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _write_security_headers(self) -> None:
                self.send_header("Content-Security-Policy", CSP_POLICY)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Cache-Control", "no-store")

        return Handler


def _run_target_validation(source: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Invoke tokenizer.build_and_validate_target and normalize the JSON response."""
    decision = str(payload.get("decision") or "posted")
    primary_currency = str(
        payload.get("primary_currency") or source.get("primary_currency") or "INR"
    )
    amount_tokens = _to_int_tuple(payload.get("amount_tokens"))
    direction_tokens = _to_int_tuple(payload.get("direction_tokens"))
    account_tokens = _to_int_tuple(payload.get("account_tokens"))
    counterparty_tokens = _to_int_tuple(payload.get("counterparty_tokens"))

    try:
        result = build_and_validate_target(
            source["text"],
            decision=decision,
            amount_tokens=amount_tokens,
            amount_value=payload.get("amount_value"),
            currency=payload.get("currency"),
            direction_tokens=direction_tokens,
            direction=payload.get("direction"),
            account_tokens=account_tokens,
            account_reference=payload.get("account_reference"),
            counterparty_tokens=counterparty_tokens,
            counterparty_value=payload.get("counterparty_value"),
            primary_currency=primary_currency,
        )
    except ValueError as exc:
        return {
            "valid": False,
            "target": None,
            "error": str(exc),
            "inferred": {},
        }

    if isinstance(result, dict) and "valid" in result:
        return result
    return {
        "valid": True,
        "target": result,
        "error": None,
        "inferred": {},
    }


def _to_int_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("token indices must be a list of integers")
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("token indices must be integers")
        out.append(item)
    return tuple(out)


def _match_source_subpath(path: str, action: str) -> str | None:
    prefix = "/api/sources/"
    suffix = f"/{action}"
    if not (path.startswith(prefix) and path.endswith(suffix)):
        return None
    middle = path[len(prefix) : -len(suffix)]
    if not middle or "/" in middle:
        return None
    return unquote(middle)


def _match_benchmark_subpath(path: str, action: str) -> str | None:
    prefix = "/api/benchmarks/"
    suffix = f"/{action}"
    if not (path.startswith(prefix) and path.endswith(suffix)):
        return None
    middle = path[len(prefix) : -len(suffix)]
    if not middle or "/" in middle:
        return None
    return unquote(middle)


def _match_benchmark_id(path: str) -> str | None:
    prefix = "/api/benchmarks/"
    if not path.startswith(prefix):
        return None
    middle = path[len(prefix) :]
    if not middle or "/" in middle:
        return None
    return unquote(middle)


def _one(query: dict[str, list[str]], name: str) -> str | None:
    values = query.get(name, [])
    if len(values) > 1:
        raise ValueError(f"query parameter {name} may appear only once")
    if not values or values[0] == "":
        return None
    return values[0]


def _parse_optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    lower = value.strip().lower()
    if lower in {"1", "true", "yes"}:
        return True
    if lower in {"0", "false", "no"}:
        return False
    raise ValueError(f"invalid boolean parameter: {value}")


def _parse_int(
    value: str | None,
    *,
    default: int,
    minimum: int = 0,
    maximum: int | None = None,
) -> int:
    if value is None:
        return default
    parsed = int(value)
    if parsed < minimum:
        raise ValueError("numeric query parameter is below minimum")
    if maximum is not None and parsed > maximum:
        return maximum
    return parsed
