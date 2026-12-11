"""Host-side Unix-socket metered OpenAI proxy."""

from __future__ import annotations

from contextlib import contextmanager
import http.client
import json
from pathlib import Path
import socketserver
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

from http.server import BaseHTTPRequestHandler

from .health_gate import (
    FATAL_HTTP_CODES,
    MAX_TRIAL_OUTAGE_WALL_SECONDS,
    PROXY_RETRY_BACKOFFS,
    TRANSIENT_HTTP_CODES,
    UPSTREAM_REQUEST_TIMEOUT_SECONDS,
    UpstreamHealthGate,
    build_direct_opener,
)

CONTENT_FILTER_MARKERS = (
    "content_filter",
    "content_policy_violation",
    "content management policy",
    "safety_refusal",
)


def is_content_filtered(payload: Any) -> bool:
    """Detect provider content/safety filter responses in JSON payloads."""
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if isinstance(error, dict):
        text = " ".join(
            str(error.get(key) or "").lower() for key in ("code", "type", "message", "param")
        )
        if any(marker in text for marker in CONTENT_FILTER_MARKERS):
            return True
    choices = payload.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if str(choice.get("finish_reason") or "").lower() == "content_filter":
                return True
            msg = choice.get("message")
            if isinstance(msg, dict) and msg.get("refusal"):
                return True
    return False


class ModelGrant:
    """Per-trial metered model budget, reasoning lock, and cumulative outage tracker."""

    def __init__(
        self,
        model: str,
        *,
        reasoning_effort: str = "max",
        max_requests: int = 200,
        routes: tuple[str, ...] = ("/chat/completions",),
        max_outage_wall_seconds: float = MAX_TRIAL_OUTAGE_WALL_SECONDS,
    ) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_requests = int(max_requests)
        self.routes = set(routes)
        self.max_outage_wall_seconds = float(max_outage_wall_seconds)
        self.requests = 0
        self.statuses: dict[str, int] = {}
        self.usage: dict[str, int] = {}
        self.filtered = False
        self.request_limit_reached = False
        self.outage_wall_sec = 0.0
        self.gateway_contaminated = False
        self.transient_retries = 0
        self.lock = threading.Lock()

    def admit(self) -> tuple[int, str] | None:
        with self.lock:
            if self.filtered:
                return 403, "content_filter"
            if self.gateway_contaminated:
                return 503, "gateway_contaminated"
            if self.requests >= self.max_requests:
                self.request_limit_reached = True
                return 429, "request_limit_reached"
            self.requests += 1
            return None

    def record_outage_seconds(self, seconds: float) -> bool:
        """Accumulate wall seconds spent waiting on upstream outages; return True if
        contaminated."""
        with self.lock:
            self.outage_wall_sec += max(0.0, float(seconds))
            if self.max_outage_wall_seconds > 0 and (
                self.outage_wall_sec >= self.max_outage_wall_seconds
            ):
                self.gateway_contaminated = True
            return self.gateway_contaminated

    def record_retry(self) -> None:
        with self.lock:
            self.transient_retries += 1

    def observe(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        response = payload.get("response") or payload
        usage = response.get("usage") if isinstance(response, dict) else {}
        with self.lock:
            self.filtered |= is_content_filtered(payload)
            if isinstance(usage, dict):
                for key, value in usage.items():
                    if type(value) is int and value >= 0:
                        self.usage[key] = self.usage.get(key, 0) + value

    def record_status(self, status: int) -> None:
        with self.lock:
            self.statuses[str(status)] = self.statuses.get(str(status), 0) + 1

    def summary(self) -> dict[str, Any]:
        with self.lock:
            return {
                "model": self.model,
                "reasoning_effort": self.reasoning_effort,
                "requests": self.requests,
                "max_requests": self.max_requests,
                "request_limit_reached": self.request_limit_reached,
                "status_counts": dict(self.statuses),
                "usage": dict(self.usage),
                "content_filtered": self.filtered,
                "outage_wall_sec": round(self.outage_wall_sec, 3),
                "max_outage_wall_seconds": self.max_outage_wall_seconds,
                "gateway_contaminated": self.gateway_contaminated,
                "transient_retries": self.transient_retries,
            }


def _decode_json(data: bytes) -> Any:
    try:
        return json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _normalize_v1_base(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    return stripped if stripped.endswith("/v1") else f"{stripped}/v1"


@contextmanager
def model_gateway(
    socket_path: Path,
    grant: ModelGrant,
    base_url: str,
    api_key: str,
    *,
    health_gate: UpstreamHealthGate | None = None,
    retry_backoffs: tuple[float, ...] = PROXY_RETRY_BACKOFFS,
    upstream_timeout_sec: float = UPSTREAM_REQUEST_TIMEOUT_SECONDS,
):
    """Serve a host-only Unix socket proxy that locks target model, reasoning, and request cap."""
    upstream_base = _normalize_v1_base(base_url)
    opener = build_direct_opener(upstream_base)
    socket_path = Path(socket_path)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    socket_path.unlink(missing_ok=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def fail(self, status: int, code: str, message: str | None = None) -> None:
            body = json.dumps({"error": {"code": code, "message": message or code}}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0].removeprefix("/v1")
            if route not in grant.routes:
                self.fail(404, "unavailable_route")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= 32 * 1024 * 1024:
                self.fail(400, "invalid_request_size")
                return
            payload = _decode_json(self.rfile.read(size))
            if not isinstance(payload, dict):
                self.fail(400, "invalid_json")
                return
            requested_model = str(payload.get("model") or "").removeprefix("openai/")
            if requested_model and requested_model != grant.model:
                self.fail(400, "unexpected_model", f"Locked target model is {grant.model}")
                return
            rejected = grant.admit()
            if rejected is not None:
                self.fail(*rejected)
                return

            payload["model"] = grant.model
            if route == "/chat/completions" and grant.reasoning_effort:
                payload["reasoning_effort"] = grant.reasoning_effort
            encoded = json.dumps(payload).encode("utf-8")

            attempt = 0
            while True:
                t0 = time.monotonic()
                req = Request(
                    upstream_base + route,
                    data=encoded,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Accept-Encoding": "identity",
                    },
                    method="POST",
                )
                try:
                    response = opener.open(req, timeout=upstream_timeout_sec)
                    if health_gate is not None:
                        health_gate.report_healthy(grant.model)
                    with response:
                        self._forward_response(response)
                    return
                except HTTPError as err:
                    code = int(err.code)
                    body_bytes = err.read()
                    err_headers = err.headers
                    err.close()
                    grant.record_status(code)
                    parsed = _decode_json(body_bytes)
                    if is_content_filtered(parsed):
                        grant.observe(parsed)
                        self._send_raw(code, err_headers, body_bytes)
                        return
                    if code in FATAL_HTTP_CODES and health_gate is not None:
                        cls = health_gate.classify_http_status(grant.model, code)
                        if cls == "fatal_auth":
                            self._send_raw(code, err_headers, body_bytes)
                            return
                        if cls == "transient":
                            if not self._retry_after_outage(attempt, time.monotonic() - t0):
                                self._send_raw(503, None, body_bytes)
                                return
                            attempt += 1
                            continue
                    if code in TRANSIENT_HTTP_CODES:
                        if not self._retry_after_outage(attempt, time.monotonic() - t0):
                            self._send_raw(code, err_headers, body_bytes)
                            return
                        attempt += 1
                        continue
                    self._send_raw(code, err_headers, body_bytes)
                    return
                except (URLError, TimeoutError, OSError, http.client.HTTPException):
                    grant.record_status(502)
                    if not self._retry_after_outage(attempt, time.monotonic() - t0):
                        self.fail(502, "upstream_transport")
                        return
                    attempt += 1

        def _retry_after_outage(self, attempt: int, call_elapsed: float) -> bool:
            if attempt >= len(retry_backoffs):
                grant.record_outage_seconds(call_elapsed)
                return False
            if health_gate is not None:
                health_gate.report_transient(grant.model)
            delay = float(retry_backoffs[attempt])
            if grant.record_outage_seconds(call_elapsed):
                return False
            grant.record_retry()
            wait_start = time.monotonic()
            if health_gate is not None:
                ok = health_gate.wait_for_recovery_or_delay(grant.model, delay)
                waited = time.monotonic() - wait_start
                if grant.record_outage_seconds(waited) or not ok:
                    return False
            else:
                time.sleep(delay)
                if grant.record_outage_seconds(time.monotonic() - wait_start):
                    return False
            return True

        def _send_raw(self, status: int, headers: Any, body: bytes) -> None:
            content_type = (
                headers.get("Content-Type", "application/json")
                if headers is not None
                else "application/json"
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (OSError, http.client.HTTPException):
                self.close_connection = True

        def _forward_response(self, response: Any) -> None:
            grant.record_status(response.status)
            content_type = response.headers.get("Content-Type", "application/json")
            streaming = "text/event-stream" in content_type
            if not streaming:
                body = response.read()
                grant.observe(_decode_json(body))
                self._send_raw(response.status, response.headers, body)
                return
            self.send_response(response.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for line in response:
                    if line.startswith(b"data:"):
                        grant.observe(_decode_json(line[5:].strip()))
                    self.wfile.write(line)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException):
                self.close_connection = True

    with socketserver.ThreadingUnixStreamServer(str(socket_path), Handler) as server:
        server.daemon_threads = True
        socket_path.chmod(0o666)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join(timeout=10)
            socket_path.unlink(missing_ok=True)
