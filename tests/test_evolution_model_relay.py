"""Model-only transport for disconnected evolution; no external requests or credentials."""

from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time

import pytest

from evolution.skills_evolve.model_relay import model_gateway
from evolution.skills_evolve.environment import EvolutionEnvironment
from harbor.models.task.config import NetworkPolicy


@contextmanager
def upstream():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(
                (
                    self.path,
                    self.headers.get("Authorization"),
                    self.rfile.read(int(self.headers["Content-Length"])),
                )
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"text":"synthetic model output"}\n\n')
            self.wfile.flush()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join()


def request(mount, path, body):
    class Connection(HTTPConnection):
        def connect(self):
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.settimeout(5)
            self.sock.connect(str(Path(mount["source"]) / "endpoint.sock"))

    with closing(Connection("localhost")) as connection:
        connection.request(
            "POST",
            path,
            json.dumps(body),
            {"Authorization": "Bearer synthetic-key", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return response.status, response.read()


@pytest.mark.parametrize(
    "harness,path", [("claude", "/v1/messages?beta=true"), ("codex", "/v1/responses")]
)
def test_gateway_forwards_only_selected_api_and_keeps_stream_and_auth(harness, path):
    with upstream() as (url, calls):
        agent = {
            "base_url": url + ("/v1" if harness == "codex" else ""),
            "import_path": "infra.codex_agent:PreparedCodex"
            if harness == "codex"
            else "infra.claude_agent:PreparedClaude",
            "model_name": "fixture",
            "kwargs": {},
        }
        with model_gateway(agent, {}) as (selected, mount):
            assert mount["read_only"] and mount["target"] == "/run/model-api"
            assert selected["base_url"].startswith("http://127.0.0.1:8765")
            assert selected["kwargs"]["disable_web_search"] is True
            assert agent["base_url"].startswith(url)
            status, body = request(mount, path, {"model": "fixture", "stream": True})
            assert status == 200 and b"synthetic model output" in body
            assert calls[0][:2] == (path, "Bearer synthetic-key")
        assert not Path(mount["source"]).exists()


def test_gateway_rejects_other_models_history_urls_and_hosted_tools():
    with upstream() as (url, calls):
        agent = {
            "base_url": url,
            "import_path": "infra.claude_agent:PreparedClaude",
            "model_name": "fixture",
            "kwargs": {},
        }
        with model_gateway(agent, {}) as (_, mount):
            for path, body, expected in [
                ("/v1/messages", {"model": "other-model"}, 403),
                (
                    "/v1/messages",
                    {"model": "fixture", "tools": [{"type": "web_search_20250305"}]},
                    403,
                ),
                ("/v1/messages", {"model": "fixture", "tools": [{"type": "mcp"}]}, 403),
                ("/v1/history", {"model": "fixture"}, 403),
                ("http://elsewhere.invalid/v1/messages", {"model": "fixture"}, 403),
                ("/v1/messages", [], 400),
                ("/v1/messages", {"model": "fixture", "tools": [None]}, 400),
            ]:
                assert request(mount, path, body)[0] == expected
        assert calls == []


def test_gateway_drains_body_before_rejecting_disallowed_path():
    """Delayed body writes after headers on disallowed paths must still get 403, not
    BrokenPipeError."""
    with upstream() as (url, calls):
        agent = {
            "base_url": url,
            "import_path": "infra.claude_agent:PreparedClaude",
            "model_name": "fixture",
            "kwargs": {},
        }
        with model_gateway(agent, {}) as (_, mount):
            body = json.dumps({"model": "fixture"}).encode("utf-8")

            class SplitWriteConnection(HTTPConnection):
                def connect(self):
                    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    self.sock.settimeout(5)
                    self.sock.connect(str(Path(mount["source"]) / "endpoint.sock"))

            with closing(SplitWriteConnection("localhost")) as connection:
                connection.putrequest("POST", "/v1/history")
                connection.putheader("Authorization", "Bearer synthetic-key")
                connection.putheader("Content-Type", "application/json")
                connection.putheader("Content-Length", str(len(body)))
                connection.endheaders()
                time.sleep(0.05)
                connection.send(body)
                response = connection.getresponse()
                assert response.status == 403
        assert calls == []


@pytest.mark.parametrize(
    "mode,hosts,allowed",
    [
        ("no-network", [], True),
        ("allowlist", ["127.0.0.1"], True),
        ("allowlist", ["model.invalid"], False),
        ("allowlist", ["127.0.0.1", "model.invalid"], False),
        ("public", [], False),
    ],
)
def test_evolution_accepts_harbor_loopback_inference_but_never_opens_egress(mode, hosts, allowed):
    environment = object.__new__(EvolutionEnvironment)
    policy = NetworkPolicy(network_mode=mode, allowed_hosts=hosts)
    if allowed:
        environment.validate_network_policy_support(policy)
        assert environment._runtime_overlay()["services"]["main"]["network_mode"] == "none"
    else:
        with pytest.raises(ValueError, match="container-local"):
            environment.validate_network_policy_support(policy)
