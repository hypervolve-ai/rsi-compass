"""Local Responses transport for the screened BioMysteryBench Codex trials."""

import hmac
import json
import math
import os
import re
import secrets
import shutil
import sys
from datetime import datetime, timezone
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, getproxies, proxy_bypass

from bmb_reliability import (
    CaseState, EvaluationFailure, Failure, http_failure, request_id, response_failure,
    retry_call, transport_failure,
)


VERSION = "0.171.0"
PORT = 8787
BASE_URL = f"http://bmb-egress:{PORT}/v1"
CLAUDE_BASE_URL = f"http://bmb-egress:{PORT}"
REQUEST_LIMIT_CODE = "bmb_model_request_limit"
BINARIES = ("codex", "codex-exec-server", "codex-code-mode-host")
INSTALLED = Path(f"/root/.codex/packages/standalone/releases/{VERSION}-x86_64-unknown-linux-musl/bin")
CLAUDE_REFUSAL_CODE = "claude_refusal_blocked"
FILTER_CODES = {"content_filter", "content_policy_violation", "responsibleaipolicyviolation", CLAUDE_REFUSAL_CODE}
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "cache_creation_input_tokens",
                "output_tokens", "reasoning_tokens", "total_tokens")
COST_HEADER = "x-litellm-response-cost"


def claude_gateway_refusal(message):
    return re.search(rf'''["'](?:type|code)["']\s*:\s*["']{CLAUDE_REFUSAL_CODE}["']''', str(message or "")) is not None


def native_config():
    return {
        "model_provider": "bmb_gateway",
        "model_providers": {"bmb_gateway": {
            "name": "BioMysteryBench relay", "base_url": BASE_URL, "wire_api": "responses",
            "env_key": "OPENAI_API_KEY", "supports_websockets": False,
        }},
    }


def prepare_runtime(directory, key, upstream, model, request_limit, *, claude_binary=None, managed=False):
    if claude_binary is None:
        for name in BINARIES:
            path = directory / name
            shutil.copyfile(INSTALLED / name, path)
            path.chmod(0o555)
    shutil.copyfile(Path(__file__), directory / "relay.py")
    shutil.copyfile(Path(__file__).with_name("bmb_reliability.py"), directory / "bmb_reliability.py")
    token = secrets.token_urlsafe(32)
    endpoint = urlsplit(upstream)
    proxy = getproxies().get(endpoint.scheme) if endpoint.hostname and not proxy_bypass(endpoint.hostname) else None
    config = directory / "gateway.json"
    config.touch(mode=0o600, exist_ok=False)
    config.write_text(json.dumps({
        "key": key, "upstream": upstream or "http://127.0.0.1:9/v1",
        "proxy": {endpoint.scheme: proxy} if proxy else {},
        "model": model, "token": token, "request_limit": request_limit,
        "messages": claude_binary is not None, "managed": managed,
    }))
    return token


def mount(source, target, *, read_only=True):
    return {
        "type": "bind", "source": str(source), "target": target,
        "read_only": read_only, "bind": {"create_host_path": False},
    }


def attach_runtime(compose, directory, *, claude_binary=None):
    main = compose["services"]["main"]
    volumes = main.setdefault("volumes", [])
    if claude_binary is None:
        volumes.extend(mount(directory / name, f"/usr/local/bin/{name}") for name in BINARIES)
    else:
        volumes.append(mount(claude_binary, "/usr/local/bin/claude"))
        main["environment"].update({
            "DISABLE_UPDATES": "1", "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "ENABLE_TOOL_SEARCH": "0",
        })
    for key in ("NO_PROXY", "no_proxy"):
        main["environment"][key] += ",bmb-egress"
    egress = compose["services"]["bmb-egress"]
    egress.setdefault("volumes", []).extend([
        mount(directory / "relay.py", "/opt/bmb-codex-runtime.py"),
        mount(directory / "bmb_reliability.py", "/opt/bmb_reliability.py"),
        mount(directory / "gateway.json", "/opt/bmb-codex-gateway.json"),
    ])
    command = egress["entrypoint"][-1]
    marker = "exec squid "
    if command.count(marker) != 1:
        raise ValueError("Unexpected BioMysteryBench egress entrypoint")
    egress["entrypoint"][-1] = command.replace(
        marker, "python3 -u /opt/bmb-codex-runtime.py /opt/bmb-codex-gateway.json &\n" + marker, 1,
    )
    egress["healthcheck"]["test"][-1] += f"; socket.create_connection(('127.0.0.1', {PORT}), 2).close()"


def attach_usage(compose, directory, *, retry_slots=None, native_project=None):
    directory.mkdir(parents=True, exist_ok=True)
    service = compose["services"]["bmb-egress"]
    service["volumes"].append(mount(directory, "/opt/bmb-usage", read_only=False))
    service["environment"]["BMB_CODEX_USAGE_LOG"] = "/opt/bmb-usage/requests.jsonl"
    if retry_slots is not None:
        service["volumes"].append(mount(retry_slots.resolve(strict=True), "/opt/bmb-retry-slots", read_only=False))
        service["environment"]["BMB_RETRY_SLOTS"] = "/opt/bmb-retry-slots"
    if native_project is not None:
        native_project.mkdir(parents=True, exist_ok=False)
        compose["services"]["main"]["volumes"].append(mount(
            native_project, "/logs/agent/sessions/projects/-workspace", read_only=False,
        ))
        service["volumes"].append(mount(native_project, "/opt/bmb-native-project"))
        service["environment"]["BMB_NATIVE_PROJECT"] = "/opt/bmb-native-project"


def record_usage(path, headers, payload, **context):
    if not isinstance(payload, dict):
        payload = {}
    usage = payload.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    output_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    input_details = input_details if isinstance(input_details, dict) else {}
    output_details = output_details if isinstance(output_details, dict) else {}
    tokens = {
        "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "cached_input_tokens": input_details.get("cached_tokens"),
        "cache_creation_input_tokens": input_details.get("cache_creation_tokens", input_details.get("cache_write_tokens")),
        "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
        "reasoning_tokens": output_details.get("reasoning_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }
    if "input_tokens" in usage and ("cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage):
        cached = usage.get("cache_read_input_tokens") or 0
        created = usage.get("cache_creation_input_tokens") or 0
        if type(tokens["input_tokens"]) is int and type(cached) is int and type(created) is int:
            tokens["input_tokens"] += cached + created
            tokens["cached_input_tokens"] = cached
            tokens["cache_creation_input_tokens"] = created
    tokens = {name: value if type(value) is int and value >= 0 else None for name, value in tokens.items()}
    if tokens["total_tokens"] is None and tokens["input_tokens"] is not None and tokens["output_tokens"] is not None:
        tokens["total_tokens"] = tokens["input_tokens"] + tokens["output_tokens"]
    cost = headers.get(COST_HEADER) if headers is not None else None
    cost = usage.get("cost_usd") if cost is None else cost
    try:
        cost = float(cost)
        if not math.isfinite(cost) or cost < 0:
            cost = None
    except (ValueError, TypeError):
        cost = None
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(), **context, **tokens,
        "reported_cost_usd": cost,
    }
    with path.open("a") as handle:
        handle.write(json.dumps(row) + "\n")


def usage_rows(directory):
    rows = []
    for path in directory.rglob("*.jsonl"):
        requests = {}
        for line in path.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            request = (row.get("session"), row.get("request"))
            if request == (None, None):
                rows.append(row)
            else:
                requests[request] = row
        rows.extend(requests.values())
    return rows


def summarize_usage(directory):
    groups = {}
    for role in ("target", "judge", "probe"):
        rows = usage_rows(directory / role)
        cost = [row["reported_cost_usd"] for row in rows if row["reported_cost_usd"] is not None]
        groups[role] = {
            "requests": len(rows),
            "requests_with_token_usage": sum(row["total_tokens"] is not None for row in rows),
            "requests_with_reported_cost": len(cost),
            "known_reported_cost_usd": math.fsum(cost) if cost else None,
            **{name: sum(row.get(name) or 0 for row in rows) for name in TOKEN_FIELDS},
        }
    return groups


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def filtered(event):
    def obj(value):
        return value if isinstance(value, dict) else {}

    event = obj(event)
    response = obj(event.get("response"))
    details = obj(response.get("incomplete_details") or event.get("incomplete_details"))
    error = obj(event.get("error") or response.get("error"))
    return (
        str(event.get("type", "")).startswith("response.refusal.")
        or obj(event.get("delta")).get("stop_reason") == "refusal"
        or obj(event.get("message")).get("stop_reason") == "refusal"
        or event.get("stop_reason") == "refusal"
        or str(details.get("reason", "")) in FILTER_CODES
        or str(error.get("code", "")).lower() in FILTER_CODES
        or str(error.get("type", "")).lower() in FILTER_CODES
        or any(obj(choice).get("finish_reason") in ("content_filter", "refusal") or
               obj(obj(choice).get("message")).get("refusal") for choice in (event.get("choices") or ()))
        or any(obj(content).get("type") == "refusal" for item in (event.get("output") or ())
               for content in (obj(item).get("content") or ()))
    )


class NativeTurnBudget:
    def __init__(self, path, bytes_before, limit):
        self.path = path
        self.offset = bytes_before
        self.limit = limit
        self.turns = 0
        self.file_id = None

    def read_turns(self):
        with self.path.open("rb") as history:
            stat = os.fstat(history.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if stat.st_size < self.offset or self.file_id not in (None, identity):
                raise ValueError("The live session history was replaced")
            self.file_id = identity
            history.seek(self.offset)
            while line := history.readline():
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                if event.get("type") == "user" and event.get("sessionId") == self.path.stem:
                    self.turns += 1
                self.offset = history.tell()
        return self.turns

    def permits_generation(self):
        # The CLI can record one more bookkeeping turn before it reports its stop.
        return self.read_turns() < self.limit


def stream_frames(response):
    """Yield complete SSE frames, including the original wire representation."""
    frame = bytearray()
    while line := response.readline(4 * 2**20):
        frame.extend(line)
        if len(frame) >= 4 * 2**20:
            raise ValueError("Oversized SSE frame")
        if line in (b"\n", b"\r\n"):
            yield bytes(frame)
            frame.clear()
    if frame:
        raise HTTPException("Truncated SSE frame")


def stream_event(frame):
    data = b"\n".join(line[5:].lstrip() for line in frame.splitlines() if line.startswith(b"data:"))
    if not data or data == b"[DONE]":
        return None, None
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("Invalid SSE event")
    kind = payload.get("type") or next(
        (line[6:].strip().decode("ascii") for line in frame.splitlines() if line.startswith(b"event:")), None,
    )
    return kind, payload


class ResponsesRelay(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, code, message):
        self.send_json(status, {"error": {"code": code, "type": code, "message": message}})

    def do_GET(self):
        if self.path == "/healthz":
            self.send_json(200, {"status": "ready"})
        else:
            self.error(404, "not_found", "Unknown endpoint")

    def do_POST(self):
        try:
            self.forward()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def forward(self):
        server = self.server
        config = server.config
        messages = config.get("messages", False)
        endpoints = (
            {"/v1/messages": "/messages", "/v1/messages/count_tokens": "/messages/count_tokens"}
            if messages else {"/v1/responses": "/responses", "/v1/responses/compact": "/responses/compact"}
        )
        path = urlsplit(self.path)
        target = endpoints.get(path.path)
        if target is None or (path.query and (not messages or path.query != "beta=true")):
            return self.error(404, "not_found", "Unknown endpoint")
        authorized = hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + config["token"])
        if messages:
            authorized |= hmac.compare_digest(self.headers.get("x-api-key", ""), config["token"])
        if not authorized:
            return self.error(401, "invalid_api_key", "Use the local trial credential")

        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 32 * 2**20:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if body["model"] != config["model"]:
                raise ValueError
            effort_key = "output_config" if messages else "reasoning"
            if target in {"/responses", "/messages"} and (body.get(effort_key) or {}).get("effort") != "max":
                return self.error(400, "reasoning_effort_mismatch", "This trial requires max reasoning effort")
            local_tools = {None, "custom"} if messages else {"function", "custom"}
            if any(tool.get("type") not in local_tools for tool in (body.get("tools") or [])):
                return self.error(400, "unsupported_tools", "This evaluation accepts local agent tools")
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.error(400, "invalid_request", "Invalid Responses request")

        upstream_headers = {"Authorization": "Bearer " + config["key"], "Content-Type": "application/json"}
        if messages:
            upstream_headers["anthropic-version"] = self.headers.get("anthropic-version", "2023-06-01")
            beta = self.headers.get("anthropic-beta")
            if beta and re.fullmatch(r"[-a-zA-Z0-9_, ]{1,2048}", beta):
                upstream_headers["anthropic-beta"] = beta
        query = "?" + path.query if path.query else ""
        request = Request(config["upstream"] + target + query, data=json.dumps(body).encode(), headers=upstream_headers)
        if config.get("managed"):
            return self.forward_managed(request, target)

        with server.lock:
            if server.blocked:
                return self.error(403, "content_filter", "Output blocked by content filtering policy")
            is_generation = target != "/messages/count_tokens"
            if is_generation and server.generations >= config["request_limit"]:
                return self.error(400, REQUEST_LIMIT_CODE, "The trial reached its model request budget")
            if is_generation and server.turn_budget is not None:
                try:
                    turn_available = server.turn_budget.permits_generation()
                except (OSError, ValueError, AttributeError):
                    return self.error(400, "bmb_turn_state_unavailable", "Could not verify the saved session turn budget")
                if not turn_available:
                    return self.error(400, REQUEST_LIMIT_CODE, "The trial reached its saved session turn budget")
            server.generations += int(is_generation)
            server.requests += 1
            number = server.requests
            tracking = {"request": number, "endpoint": target, "session": server.session, "model": config["model"]}
            if server.usage_path is not None:
                record_usage(server.usage_path, None, {}, **tracking, phase="started", http_status=None)

        self.forward_legacy_request(request, tracking)

    def forward_legacy_request(self, request, tracking):
        server = self.server
        status = None
        headers = None
        usage = {}
        error_code = None
        try:
            status, headers, usage, error_code = self.forward_upstream(request, tracking["request"])
        finally:
            if server.usage_path is not None:
                with server.lock:
                    failure = {"gateway_error_code": error_code} if error_code is not None else {}
                    record_usage(server.usage_path, headers, usage, **tracking, **failure, phase="finished", http_status=status)

    def managed_turns(self):
        server = self.server
        if server.native_project is None:
            return None
        sessions = sorted(server.native_project.glob("*.jsonl"))
        if not sessions and server.turn_budget is None and server.case_state.read()["turns_used"] == 0:
            return 0
        if len(sessions) != 1 or sessions[0].is_symlink():
            raise ValueError("Expected one live Claude Code session")
        if server.turn_budget is None:
            server.turn_budget = NativeTurnBudget(sessions[0], 0, server.config["request_limit"])
        if sessions[0] != server.turn_budget.path:
            raise ValueError("The active Claude Code session changed")
        return server.turn_budget.read_turns()

    def forward_managed(self, request, target):
        server = self.server
        state = server.case_state
        generation = target != "/messages/count_tokens"
        self.stream_started = False
        with server.forward_lock:
            logical = None
            try:
                logical = state.begin_request(generation)
                try:
                    turns = self.managed_turns() if generation else None
                except (OSError, ValueError) as error:
                    raise EvaluationFailure(Failure("configuration", "native_session_unavailable")) from error
                retry_call(lambda index: self.managed_request(request, target, logical, index, generation, turns),
                           state.remaining, server.retry_slots)
            except EvaluationFailure as error:
                failure = error.failure
                if generation or failure.kind == "safety":
                    state.fail(failure)
                if not self.stream_started:
                    status = 403 if failure.kind == "safety" else failure.http_status
                    if status is None or status < 400:
                        status = 502 if failure.can_resume else 400
                    self.error(status, failure.code, "The evaluation gateway ended this request")
                else:
                    self.close_connection = True
            finally:
                if logical is not None:
                    state.finish_request(logical)

    def managed_request(self, request, target, logical, retry, generation, turns):
        server = self.server
        state = server.case_state
        number, attempt = state.dispatch(logical, generation, turns)
        tracking = {
            "request": number, "endpoint": target, "model": server.config["model"],
            "session": "case", "attempt": attempt, "logical_request": logical, "retry": retry,
        }
        record_usage(server.usage_path, None, {}, **tracking, phase="started", http_status=None)
        headers, status, first_event, completion, failure = None, None, None, None, None
        usage = {}
        deadline = datetime.now(timezone.utc).timestamp() + state.remaining()
        try:
            opener = build_opener(ProxyHandler(server.config["proxy"]), NoRedirect())
            try:
                response = opener.open(request, timeout=max(0.1, min(180, state.remaining())))
            except HTTPError as error:
                headers, status = error.headers, error.code
                raise EvaluationFailure(http_failure(error)) from error
            except (URLError, OSError, HTTPException) as error:
                raise EvaluationFailure(transport_failure(error)) from error
            with response:
                headers, status = response.headers, response.status
                media = headers.get("Content-Type", "application/json")
                upstream_id = request_id(headers, None)
                if "text/event-stream" not in media:
                    wire = response.read(32 * 2**20 + 1)
                    if len(wire) > 32 * 2**20:
                        raise ValueError("Oversized gateway response")
                    usage = json.loads(wire)
                    if not isinstance(usage, dict):
                        raise ValueError("The gateway did not return an object")
                    if filtered(usage) or usage.get("error"):
                        kind = Failure("safety", "content_filter", status, upstream_id) if filtered(usage) else response_failure(status, headers, usage)
                        raise EvaluationFailure(kind)
                    self.start_stream(status, media)
                    self.wfile.write(wire)
                    completion = "json"
                    return

                for frame in stream_frames(response):
                    if datetime.now(timezone.utc).timestamp() >= deadline:
                        raise EvaluationFailure(Failure("budget", REQUEST_LIMIT_CODE, status, upstream_id))
                    kind, event = stream_event(frame)
                    if event is not None:
                        first_event = first_event or datetime.now(timezone.utc).isoformat()
                        payload = event.get("response") or event
                        if server.config.get("messages", False):
                            usage.setdefault("usage", {}).update((event.get("message") or {}).get("usage") or {})
                            usage["usage"].update(event.get("usage") or {})
                        elif payload.get("usage"):
                            usage = payload
                        if filtered(event) or filtered(payload):
                            raise EvaluationFailure(Failure("safety", "content_filter", status, upstream_id))
                        if kind in ("error", "response.failed"):
                            issue = response_failure(status, headers, payload)
                            if self.stream_started and issue.can_retry:
                                issue = Failure("stream_interrupted", issue.code, status, issue.request_id)
                            raise EvaluationFailure(issue)
                        if kind == "response.incomplete" and (payload.get("incomplete_details") or {}).get("reason") != "max_output_tokens":
                            raise EvaluationFailure(Failure("protocol", "incomplete_response", status, upstream_id))
                        if kind in ("message_stop", "response.completed", "response.incomplete"):
                            expected = ("message_stop",) if server.config.get("messages", False) else ("response.completed", "response.incomplete")
                            if kind in expected:
                                completion = kind
                    if not self.stream_started:
                        self.start_stream(status, media)
                    try:
                        self.wfile.write(frame)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError) as error:
                        raise EvaluationFailure(Failure("client_disconnected", "client_closed_stream", status, upstream_id)) from error
                    if completion:
                        break
                if completion is None:
                    raise EvaluationFailure(Failure("stream_interrupted", "stream_missing_terminal_event", status, upstream_id))
        except EvaluationFailure as error:
            failure = error.failure
            raise
        except (OSError, HTTPException, ValueError, AttributeError, TypeError) as error:
            if isinstance(error, (OSError, HTTPException)) and status is not None and "text/event-stream" in (headers.get("Content-Type") or ""):
                kind = "stream_interrupted"
            else:
                kind = "protocol" if isinstance(error, (ValueError, AttributeError, TypeError)) else "ambiguous_transport"
            code = "stream_read_failed" if kind == "stream_interrupted" else "response_not_complete"
            failure = Failure(kind, code, status, request_id(headers, None))
            raise EvaluationFailure(failure) from error
        finally:
            record_usage(server.usage_path, headers, usage, **tracking, phase="finished", http_status=status,
                         request_id=failure.request_id if failure and failure.request_id else request_id(headers, usage),
                         failure_kind=failure.kind if failure else None, gateway_error_code=failure.code if failure else None,
                         first_event_at=first_event, completion_event=completion, output_forwarded=self.stream_started)

    def start_stream(self, status, media):
        self.stream_started = True
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Connection", "close")
        self.end_headers()

    def forward_upstream(self, request, number):
        server = self.server
        try:
            response = build_opener(ProxyHandler(server.config["proxy"]), NoRedirect()).open(request, timeout=180)
        except HTTPError as error:
            headers = error.headers
            with error:
                try:
                    payload = json.loads(error.read(131072))
                    detail = payload.get("error") or {}
                    code = str(detail.get("code") or detail.get("type") or "upstream_error")
                except (ValueError, AttributeError, OSError):
                    payload = {}
                    detail = {}
                    code = "upstream_error"
            if filtered({"error": detail}):
                with server.lock:
                    server.blocked = True
                safe_code = "content_filter"
                self.error(403, safe_code, "Output blocked by content filtering policy")
            else:
                safe_code = code if re.fullmatch(r"[-A-Za-z0-9_.]{1,80}", code) else "upstream_error"
                print(f"upstream request {number} HTTP {error.code} ({safe_code})", flush=True)
                self.error(error.code, safe_code, "The configured model gateway rejected the request")
            return error.code, headers, payload, safe_code
        except (URLError, TimeoutError, OSError):
            print(f"upstream request {number} connection error", flush=True)
            self.error(502, "upstream_unavailable", "The configured model gateway is unavailable")
            return None, None, {}, "upstream_unavailable"

        with response:
            media = response.headers.get("Content-Type", "application/json")
            self.send_response(response.status)
            self.send_header("Content-Type", media)
            self.send_header("Connection", "close")
            self.end_headers()
            print(f"upstream request {number} HTTP {response.status}", flush=True)
            usage = {}
            try:
                if "text/event-stream" not in media:
                    data = response.read()
                    try:
                        usage = json.loads(data)
                    except ValueError:
                        pass
                    if isinstance(usage, dict) and filtered(usage):
                        with server.lock:
                            server.blocked = True
                    self.wfile.write(data)
                else:
                    for line in response:
                        if line.startswith(b"data:"):
                            try:
                                event = json.loads(line[5:])
                                if server.config.get("messages", False):
                                    message = event.get("message") or {}
                                    usage.setdefault("usage", {}).update(message.get("usage") or {})
                                    usage["usage"].update(event.get("usage") or {})
                                else:
                                    payload = event.get("response") or event
                                    if payload.get("usage"):
                                        usage = payload
                                if filtered(event):
                                    with server.lock:
                                        server.blocked = True
                            except (ValueError, AttributeError, TypeError):
                                pass
                        self.wfile.write(line)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            return response.status, response.headers, usage, None


def configure_server(server, config, env):
    server.config = config.copy()
    server.lock = Lock()
    server.forward_lock = Lock()
    usage_path = env.get("BMB_CODEX_USAGE_LOG")
    server.usage_path = Path(usage_path) if usage_path else None
    server.turn_budget = None
    if config.get("managed"):
        if server.usage_path is None:
            raise ValueError("A managed relay requires a writable case ledger")
        server.case_state = CaseState(server.usage_path.parent)
        server.retry_slots = Path(env["BMB_RETRY_SLOTS"]) if "BMB_RETRY_SLOTS" in env else None
        server.native_project = Path(env["BMB_NATIVE_PROJECT"]) if "BMB_NATIVE_PROJECT" in env else None
    else:
        if trial_limit := env.get("BMB_MODEL_REQUEST_LIMIT"):
            limit = int(trial_limit)
            if not 0 < limit <= config["request_limit"]:
                raise ValueError("The remaining trial request budget is invalid")
            server.config["request_limit"] = limit
        if session_path := env.get("BMB_NATIVE_SESSION_PATH"):
            server.turn_budget = NativeTurnBudget(
                Path(session_path), int(env["BMB_NATIVE_SESSION_BYTES"]), int(env["BMB_NATIVE_TURN_LIMIT"]),
            )
        server.session = secrets.token_hex(8)
        server.requests = 0
        server.generations = 0
        server.blocked = False


def serve(config_path):
    with ThreadingHTTPServer(("0.0.0.0", PORT), ResponsesRelay) as server:
        configure_server(server, json.loads(Path(config_path).read_text()), os.environ)
        server.serve_forever()


if __name__ == "__main__":
    serve(sys.argv[1])
