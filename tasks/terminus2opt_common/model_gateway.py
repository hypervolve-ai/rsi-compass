"""Host-side Unix-socket metered OpenAI proxy."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
import base64
import http.client
import json
import os
from pathlib import Path
import shutil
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


def _should_buffer_upstream_sse(route: str, payload: dict[str, Any]) -> bool:
    """Stream non-streaming /chat/completions upstream so L7 gateways do not 504 on slow turns."""
    return (
        route == "/chat/completions" and not payload.get("stream") and payload.get("n") in (None, 1)
    )


def _error_rejects_stream_options(code: int, raw_body: bytes) -> bool:
    """Detect HTTP 400 responses from upstreams that disallow stream or stream_options."""
    if code != 400 or not raw_body:
        return False
    lower = raw_body.decode("utf-8", errors="replace").lower()
    return "stream_options" in lower or "stream" in lower


def reassemble_chat_completion_sse(lines: Iterable[bytes | str]) -> dict[str, Any]:
    """Reassemble OpenAI chat.completion.chunk SSE lines into a chat.completion JSON dict."""
    meta: dict[str, Any] = {
        "id": "",
        "object": "chat.completion",
        "created": 0,
        "model": "",
    }
    usage: dict[str, Any] | None = None
    choices_state: dict[int, dict[str, Any]] = {}
    saw_chunk = False
    saw_done = False

    for raw_line in lines:
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line)
        ).strip()
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            saw_done = True
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        if "error" in chunk and not chunk.get("choices"):
            if is_content_filtered(chunk):
                return chunk
            raise http.client.IncompleteRead(b"")
        saw_chunk = True
        for key in ("id", "created", "model", "system_fingerprint", "service_tier"):
            if chunk.get(key) is not None:
                meta[key] = chunk[key]
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for item in chunk.get("choices") or ():
            if not isinstance(item, dict):
                continue
            idx = int(item.get("index", 0))
            state = choices_state.setdefault(
                idx,
                {
                    "role": None,
                    "content_parts": [],
                    "has_content": False,
                    "refusal_parts": [],
                    "reasoning_fields": {},
                    "tool_calls": {},
                    "function_call": None,
                    "finish_reason": None,
                    "stop_reason": None,
                    "logprobs": None,
                },
            )
            delta = item.get("delta")
            if isinstance(delta, dict):
                if delta.get("role"):
                    state["role"] = state["role"] or delta["role"]
                if isinstance(delta.get("content"), str):
                    state["has_content"] = True
                    state["content_parts"].append(delta["content"])
                if isinstance(delta.get("refusal"), str):
                    state["refusal_parts"].append(delta["refusal"])
                for rkey in ("reasoning", "reasoning_content"):
                    if isinstance(delta.get(rkey), str):
                        state["reasoning_fields"].setdefault(rkey, []).append(delta[rkey])
                for tc in delta.get("tool_calls") or ():
                    if not isinstance(tc, dict):
                        continue
                    tc_idx = int(tc.get("index", len(state["tool_calls"])))
                    tc_state = state["tool_calls"].setdefault(
                        tc_idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.get("id"):
                        tc_state["id"] = str(tc["id"])
                    if tc.get("type"):
                        tc_state["type"] = str(tc["type"])
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if isinstance(fn.get("name"), str):
                            tc_state["function"]["name"] += fn["name"]
                        if isinstance(fn.get("arguments"), str):
                            tc_state["function"]["arguments"] += fn["arguments"]
                fc = delta.get("function_call")
                if isinstance(fc, dict):
                    fc_state = state["function_call"] or {"name": "", "arguments": ""}
                    if isinstance(fc.get("name"), str):
                        fc_state["name"] += fc["name"]
                    if isinstance(fc.get("arguments"), str):
                        fc_state["arguments"] += fc["arguments"]
                    state["function_call"] = fc_state
            if item.get("finish_reason") is not None:
                state["finish_reason"] = item["finish_reason"]
            if item.get("stop_reason") is not None:
                state["stop_reason"] = item["stop_reason"]
            if item.get("logprobs") is not None:
                lp = item["logprobs"]
                if (
                    isinstance(lp, dict)
                    and isinstance(lp.get("content"), list)
                    and isinstance(state["logprobs"], dict)
                    and isinstance(state["logprobs"].get("content"), list)
                ):
                    state["logprobs"]["content"].extend(lp["content"])
                else:
                    state["logprobs"] = lp

    has_finished = any(st["finish_reason"] is not None for st in choices_state.values())
    if not saw_chunk or (not saw_done and not has_finished):
        raise http.client.IncompleteRead(b"")

    choices: list[dict[str, Any]] = []
    for idx in sorted(choices_state):
        st = choices_state[idx]
        has_tools = bool(st["tool_calls"]) or st["function_call"] is not None
        content: str | None = (
            "".join(st["content_parts"]) if st["has_content"] else (None if has_tools else "")
        )
        message: dict[str, Any] = {
            "role": st["role"] or "assistant",
            "content": content,
        }
        if st["refusal_parts"]:
            message["refusal"] = "".join(st["refusal_parts"])
        for rkey, parts in st["reasoning_fields"].items():
            message[rkey] = "".join(parts)
        if st["tool_calls"]:
            message["tool_calls"] = [st["tool_calls"][k] for k in sorted(st["tool_calls"])]
        if st["function_call"] is not None:
            message["function_call"] = st["function_call"]
        choice_out: dict[str, Any] = {
            "index": idx,
            "message": message,
            "logprobs": st["logprobs"],
            "finish_reason": st["finish_reason"],
        }
        if st["stop_reason"] is not None:
            choice_out["stop_reason"] = st["stop_reason"]
        choices.append(choice_out)

    result: dict[str, Any] = {**meta, "choices": choices}
    if usage is not None:
        result["usage"] = usage
    return result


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
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= 32 * 1024 * 1024:
                self.fail(400, "invalid_request_size")
                return
            raw_body = self.rfile.read(size)
            payload = _decode_json(raw_body)
            if not (isinstance(payload, dict) and payload.get("stream")):
                status, content_type, body = _execute_metered_post(
                    route,
                    raw_body,
                    grant=grant,
                    upstream_base=upstream_base,
                    api_key=api_key,
                    opener=opener,
                    health_gate=health_gate,
                    retry_backoffs=retry_backoffs,
                    upstream_timeout_sec=upstream_timeout_sec,
                )
                self._send_raw(status, {"Content-Type": content_type}, body)
                return
            if route not in grant.routes:
                self.fail(404, "unavailable_route")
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


def _execute_metered_post(
    route: str,
    raw_body: bytes,
    *,
    grant: ModelGrant,
    upstream_base: str,
    api_key: str,
    opener: Any,
    health_gate: UpstreamHealthGate | None,
    retry_backoffs: tuple[float, ...],
    upstream_timeout_sec: float,
) -> tuple[int, str, bytes]:
    """Execute one metered, model-locked POST request and return `(status, content_type, body)`."""

    def _err(status: int, code: str, message: str | None = None) -> tuple[int, str, bytes]:
        return (
            status,
            "application/json",
            json.dumps({"error": {"code": code, "message": message or code}}).encode("utf-8"),
        )

    def _retry(attempt: int, call_elapsed: float) -> bool:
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

    if route not in grant.routes:
        return _err(404, "unavailable_route")
    if not 0 < len(raw_body) <= 32 * 1024 * 1024:
        return _err(400, "invalid_request_size")
    payload = _decode_json(raw_body)
    if not isinstance(payload, dict):
        return _err(400, "invalid_json")
    requested_model = str(payload.get("model") or "").removeprefix("openai/")
    if requested_model and requested_model != grant.model:
        return _err(400, "unexpected_model", f"Locked target model is {grant.model}")
    rejected = grant.admit()
    if rejected is not None:
        return _err(*rejected)

    payload["model"] = grant.model
    if route == "/chat/completions" and grant.reasoning_effort:
        payload["reasoning_effort"] = grant.reasoning_effort
    buffer_sse = _should_buffer_upstream_sse(route, payload)

    def _wire_body() -> bytes:
        if buffer_sse:
            wire = {**payload, "stream": True, "stream_options": {"include_usage": True}}
            return json.dumps(wire).encode("utf-8")
        return json.dumps(payload).encode("utf-8")

    attempt = 0
    while True:
        t0 = time.monotonic()
        req = Request(
            upstream_base + route,
            data=_wire_body(),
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
                content_type = response.headers.get("Content-Type", "application/json")
                if buffer_sse and "text/event-stream" in content_type:
                    reassembled = reassemble_chat_completion_sse(response)
                    grant.record_status(response.status)
                    grant.observe(reassembled)
                    return (
                        int(response.status),
                        "application/json",
                        json.dumps(reassembled).encode("utf-8"),
                    )
                grant.record_status(response.status)
                body = response.read()
                if "text/event-stream" in content_type:
                    for line in body.splitlines():
                        if line.startswith(b"data:"):
                            grant.observe(_decode_json(line[5:].strip()))
                else:
                    grant.observe(_decode_json(body))
                return int(response.status), content_type, body
        except HTTPError as err:
            code = int(err.code)
            body_bytes = err.read()
            ctype = (
                err.headers.get("Content-Type", "application/json")
                if err.headers is not None
                else "application/json"
            )
            err.close()
            if buffer_sse and _error_rejects_stream_options(code, body_bytes):
                buffer_sse = False
                continue
            grant.record_status(code)
            parsed = _decode_json(body_bytes)
            if is_content_filtered(parsed):
                grant.observe(parsed)
                return code, ctype, body_bytes
            if code in FATAL_HTTP_CODES and health_gate is not None:
                cls = health_gate.classify_http_status(grant.model, code)
                if cls == "fatal_auth":
                    return code, ctype, body_bytes
                if cls == "transient":
                    if not _retry(attempt, time.monotonic() - t0):
                        return 503, "application/json", body_bytes
                    attempt += 1
                    continue
            if code in TRANSIENT_HTTP_CODES:
                if not _retry(attempt, time.monotonic() - t0):
                    return code, ctype, body_bytes
                attempt += 1
                continue
            return code, ctype, body_bytes
        except (URLError, TimeoutError, OSError, http.client.HTTPException):
            grant.record_status(502)
            if not _retry(attempt, time.monotonic() - t0):
                return _err(502, "upstream_transport")
            attempt += 1


@contextmanager
def model_gateway_mailbox(
    mailbox_dir: Path,
    grant: ModelGrant,
    base_url: str,
    api_key: str,
    *,
    health_gate: UpstreamHealthGate | None = None,
    retry_backoffs: tuple[float, ...] = PROXY_RETRY_BACKOFFS,
    upstream_timeout_sec: float = UPSTREAM_REQUEST_TIMEOUT_SECONDS,
):
    """Serve the metered model proxy over a shared-FS mailbox for remote cluster target pods."""
    upstream_base = _normalize_v1_base(base_url)
    opener = build_direct_opener(upstream_base)
    root = Path(mailbox_dir).resolve()
    if root.exists():
        shutil.rmtree(root)
    req_dir = root / "req"
    res_dir = root / "res"
    for directory in (root, req_dir, res_dir):
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o777)

    stop_event = threading.Event()
    seen: set[str] = set()

    def _handle(req_path: Path) -> None:
        try:
            doc = json.loads(req_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        req_id = str(doc.get("id") or req_path.stem)
        route = str(doc.get("path") or "").split("?", 1)[0].removeprefix("/v1")
        raw_body = base64.b64decode(doc.get("body_b64") or "")
        status, content_type, resp_bytes = _execute_metered_post(
            route,
            raw_body,
            grant=grant,
            upstream_base=upstream_base,
            api_key=api_key,
            opener=opener,
            health_gate=health_gate,
            retry_backoffs=retry_backoffs,
            upstream_timeout_sec=upstream_timeout_sec,
        )
        out = {
            "status": status,
            "content_type": content_type,
            "body_b64": base64.b64encode(resp_bytes).decode("ascii"),
        }
        res_path = res_dir / f"{req_id}.json"
        tmp_path = res_dir / f".{req_id}.tmp"
        tmp_path.write_text(json.dumps(out) + "\n", encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, res_path)

    def _loop() -> None:
        while not stop_event.is_set():
            try:
                entries = sorted(req_dir.glob("*.json"))
            except OSError:
                entries = []
            for entry in entries:
                if entry.name in seen:
                    continue
                seen.add(entry.name)
                threading.Thread(target=_handle, args=(entry,), daemon=True).start()
            stop_event.wait(0.05)

    thread = threading.Thread(target=_loop, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join(timeout=5.0)
