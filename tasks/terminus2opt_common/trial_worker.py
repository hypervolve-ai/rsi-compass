#!/usr/bin/env python3
"""Standalone target-container worker executing a Harbor BaseAgent over a Unix model socket."""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
import importlib
import inspect
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import socketserver
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from harbor.agents.base import BaseAgent
from harbor.agents.installed.base import AgentSafetyRefusalError
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from litellm import ContentPolicyViolationError

MAX_ARTIFACT_COLLECT_BYTES = 4 * 1024 * 1024
_WORKER_PATH_MARKERS = ("/opt/t2opt-worker-venv", "/meta-runtime")


def _sanitized_exec_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip worker-only venv/runtime entries so agent shell commands see the pure task env."""
    merged = dict(os.environ)
    for var in ("PYTHONPATH", "PATH"):
        raw = merged.get(var, "")
        if not raw:
            continue
        kept = [
            entry
            for entry in raw.split(":")
            if entry and not any(marker in entry for marker in _WORKER_PATH_MARKERS)
        ]
        if kept:
            merged[var] = ":".join(kept)
        elif var == "PYTHONPATH":
            merged.pop("PYTHONPATH", None)
    if extra_env:
        merged.update(extra_env)
    return merged


@contextmanager
def _local_model_url(socket_path: str):
    """Bridge the host-mounted Unix socket onto a local container loopback HTTP port."""

    class Bridge(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            with socket.socket(socket.AF_UNIX) as upstream:
                upstream.connect(socket_path)
                peers = {self.request: upstream, upstream: self.request}
                try:
                    while peers:
                        readable, _, _ = select.select(list(peers), [], [])
                        for source in readable:
                            destination = peers[source]
                            data = source.recv(64 * 1024)
                            if data:
                                destination.sendall(data)
                            else:
                                destination.shutdown(socket.SHUT_WR)
                                del peers[source]
                except OSError:
                    pass

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Bridge) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/v1"
        finally:
            server.shutdown()
            thread.join(timeout=5)


@contextmanager
def _local_model_url_mailbox(mailbox_dir: str):
    """Bridge a shared-FS model mailbox onto a local loopback HTTP port inside a remote pod."""
    root = Path(mailbox_dir)
    req_dir = root / "req"
    res_dir = root / "res"

    class MailboxHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            size = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(size) if size > 0 else b""
            req_id = uuid4().hex[:16]
            tmp = req_dir / f".{req_id}.tmp"
            req_file = req_dir / f"{req_id}.json"
            res_file = res_dir / f"{req_id}.json"
            tmp.write_text(
                json.dumps(
                    {
                        "id": req_id,
                        "path": self.path,
                        "body_b64": base64.b64encode(raw).decode("ascii"),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, req_file)
            deadline = time.monotonic() + 600.0
            while time.monotonic() < deadline:
                if res_file.is_file():
                    try:
                        resp = json.loads(res_file.read_text(encoding="utf-8"))
                        body = base64.b64decode(resp.get("body_b64") or "")
                        self.send_response(int(resp.get("status", 502)))
                        self.send_header(
                            "Content-Type", str(resp.get("content_type") or "application/json")
                        )
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    except (OSError, ValueError):
                        pass
                time.sleep(0.05)
            err = b'{"error":{"code":"mailbox_timeout","message":"Model proxy timed out"}}'
            self.send_response(504)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), MailboxHandler) as server:
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/v1"
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TaskEnvironment:
    """Minimal Harbor BaseEnvironment interface backed by local container bash execution."""

    default_user = None

    def __init__(self, trial: str, workspace: Path) -> None:
        self.session_id = trial
        self.workspace = workspace
        self.trial_paths = SimpleNamespace(agent_dir=Path("/tmp/harbor-trials") / trial / "agent")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        if user not in (None, "root", 0) and os.geteuid() == 0:
            raise ValueError("Task runtime requires the configured container user")
        proc = await asyncio.create_subprocess_exec(
            "/bin/bash",
            "-c",
            command,
            cwd=cwd or str(self.workspace),
            env=_sanitized_exec_env(env),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            async with asyncio.timeout(timeout_sec):
                stdout, stderr = await proc.communicate()
        except (TimeoutError, asyncio.CancelledError):
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
            raise
        return ExecResult(
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            return_code=proc.returncode if proc.returncode is not None else 1,
        )

    async def is_dir(self, path: str | Path) -> bool:
        return Path(path).is_dir()

    async def upload_file(self, source: str | Path, target: str | Path) -> None:
        src, dst = Path(source), Path(target)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)

    async def download_file(self, source: str | Path, target: str | Path) -> None:
        await self.upload_file(source, target)


def load_agent(candidate_dir: Path, import_path: str) -> type[BaseAgent]:
    module, separator, name = import_path.partition(":")
    if not separator or name != "AgentHarness":
        raise ValueError("Expected a candidate import path ending in :AgentHarness")
    sys.path.insert(0, str(candidate_dir))
    agent = getattr(importlib.import_module(module), name)
    if (
        not isinstance(agent, type)
        or not issubclass(agent, BaseAgent)
        or getattr(agent, "__abstractmethods__", ())
    ):
        raise TypeError("AgentHarness must be a concrete Harbor BaseAgent")
    return agent


def build_agent_kwargs(cls: type[BaseAgent], settings: dict[str, Any]) -> dict[str, Any]:
    options = {
        "reasoning_effort": settings.get("reasoning_effort", "max"),
        "max_turns": settings["max_turns"],
        "record_terminal_session": False,
    }
    options_model = getattr(cls, "options_model", None)
    fields = options_model.model_fields if options_model is not None else {}
    caps = getattr(cls, "capabilities", None)
    try:
        sig_params = {
            name
            for name, param in inspect.signature(cls.__init__).parameters.items()
            if name not in ("self", "logs_dir", "model_name")
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
    except (TypeError, ValueError):
        sig_params = set()
    kwargs = {
        key: value
        for key, value in options.items()
        if key in fields
        or key in sig_params
        or (key == "reasoning_effort" and getattr(caps, "reasoning_effort", False))
    }
    if getattr(cls, "MODEL_CONNECTION", None) is not None:
        kwargs["model_api_format"] = "openai_chat_completions"
    return kwargs


def _configure_no_proxy(base_url: str) -> None:
    host = (urlsplit(base_url).hostname or "").strip()
    existing = [
        item.strip() for item in (os.environ.get("NO_PROXY") or "").split(",") if item.strip()
    ]
    merged = ",".join(
        dict.fromkeys([*existing, "127.0.0.1", "localhost", *([host] if host else [])])
    )
    os.environ["NO_PROXY"] = merged
    os.environ["no_proxy"] = merged


def _collect_workspace_outputs(
    workspace: Path, artifacts_dir: Path, names: list[str]
) -> dict[str, int]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    collected: dict[str, int] = {}
    for fname in names:
        src = workspace / fname
        dst = artifacts_dir / fname
        if not src.is_file() or src.is_symlink():
            continue
        try:
            with src.open("rb") as stream:
                data = stream.read(MAX_ARTIFACT_COLLECT_BYTES)
        except OSError:
            continue
        if data or not dst.is_file():
            dst.write_bytes(data)
            collected[fname] = len(data)
    return collected


async def run_worker(settings: dict[str, Any], request: dict[str, Any]) -> int:
    candidate_dir = Path(settings["candidate_dir"])
    workspace = Path(settings["workspace"])
    logs_dir = Path(settings["logs_dir"])
    agent_logs = logs_dir / "agent"
    artifacts_dir = logs_dir / "artifacts"
    agent_logs.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    report_path = agent_logs / "meta-worker.json"
    context = AgentContext()
    status = "complete"
    error_text: str | None = None
    exit_code = 0

    try:
        cls = load_agent(candidate_dir, settings["import_path"])
    except Exception as error:
        report_path.write_text(
            json.dumps(
                {
                    "status": "invalid_candidate",
                    "error": f"{type(error).__name__}: {error}",
                    "context": {},
                }
            ),
            encoding="utf-8",
        )
        return 2

    socket_path = settings.get("model_socket")
    mailbox_dir = settings.get("model_mailbox")
    collect_files = list(settings.get("collect_workspace_files") or [])

    if mailbox_dir:
        model_ctx = _local_model_url_mailbox(mailbox_dir)
    elif socket_path:
        model_ctx = _local_model_url(socket_path)
    else:
        model_ctx = _noop_ctx(os.environ.get("OPENAI_BASE_URL", ""))

    with model_ctx as base_url:
        _configure_no_proxy(base_url)
        os.environ["OPENAI_BASE_URL"] = base_url
        os.environ["OPENAI_API_BASE"] = base_url
        os.environ["OPENAI_API_KEY"] = "metered-proxy-key"
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

        try:
            kwargs = build_agent_kwargs(cls, settings)
            agent = cls(logs_dir=agent_logs, model_name=f"openai/{settings['model']}", **kwargs)
            environment = TaskEnvironment(request["trial"], workspace=workspace)
            async with asyncio.timeout(settings["timeout_seconds"]):
                await agent.setup(environment)
                await agent.run(request["instruction"], environment, context)
        except (AgentSafetyRefusalError, ContentPolicyViolationError):
            status = "content_filter"
        except TimeoutError:
            status = "timeout"
        except Exception as error:
            status = (
                "terminal_error" if "Terminal" in type(error).__name__ else type(error).__name__
            )
            error_text = f"{type(error).__name__}: {error}"
            exit_code = 1
        finally:
            collected = (
                _collect_workspace_outputs(workspace, artifacts_dir, collect_files)
                if collect_files
                else {}
            )
            payload: dict[str, Any] = {
                "status": status,
                "context": context.model_dump(mode="json", exclude_none=True),
            }
            if collected:
                payload["collected_outputs"] = collected
            if error_text:
                payload["error"] = error_text
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return exit_code


@contextmanager
def _noop_ctx(value: str):
    yield value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--request", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    if args.check:
        cls = load_agent(Path(settings["candidate_dir"]), settings["import_path"])
        os.environ.setdefault("OPENAI_API_KEY", "dry-check")
        os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
        os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:1/v1")
        kwargs = build_agent_kwargs(cls, settings)
        cls(logs_dir=Path("/tmp/t2opt-check"), model_name=f"openai/{settings['model']}", **kwargs)
        return 0
    if args.request is None:
        parser.error("--request is required when --check is not set")
    request = json.loads(args.request.read_text(encoding="utf-8"))
    return asyncio.run(run_worker(settings, request))


if __name__ == "__main__":
    raise SystemExit(main())
