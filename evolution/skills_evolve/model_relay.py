"""A fixed model API over a Unix socket for isolated Skills Evolve containers."""

import asyncio
from contextlib import contextmanager
from copy import deepcopy
import gzip
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import shutil
from socketserver import ThreadingMixIn, UnixStreamServer
import tempfile
import threading
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
    proxy_bypass_environment,
)

from infra.agent_runtime import cached_package, npm_artifact


REMOTE_PROXY = """import socket, socketserver, threading
class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.connect('/run/model-api/endpoint.sock')
            def copy(source, target):
                try:
                    while data := source.recv(65536): target.sendall(data)
                except OSError:
                    pass
                finally:
                    try: target.shutdown(socket.SHUT_WR)
                    except OSError: pass
            sender=threading.Thread(target=copy,args=(self.request,upstream),daemon=True)
            sender.start()
            copy(upstream,self.request)
class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
with Server(('127.0.0.1',8765),Relay) as server: server.serve_forever()
"""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def opener_for(url, env):
    bypass = proxy_bypass_environment(
        urlsplit(url).hostname or "", {"no": env.get("NO_PROXY") or env.get("no_proxy", "")}
    )
    proxies = (
        {}
        if bypass
        else {
            scheme: env.get(scheme.upper() + "_PROXY") or env.get(scheme + "_proxy")
            for scheme in ("http", "https")
        }
    )
    return build_opener(ProxyHandler({k: v for k, v in proxies.items() if v}), NoRedirect())


def prepare_offline_cli(agent, env):
    harness = "codex" if agent["import_path"].endswith("PreparedCodex") else "claude-code"
    artifact = npm_artifact(harness, agent["kwargs"]["version"])
    runtime = agent["kwargs"]["runtime"]
    artifact.update({key: runtime[key] for key in ("sha256", "archive_sha256", "tree_sha256")})
    identity = {"source": "npm", "harness": harness, **artifact}

    def download(destination):
        with (
            opener_for(artifact["url"], env).open(artifact["url"], timeout=60) as source,
            Path(destination).open("wb") as target,
        ):
            shutil.copyfileobj(source, target)

    async def prepare(destination):
        await asyncio.to_thread(download, destination)

    _, hit = asyncio.run(cached_package(Path(runtime["cache_dir"]), identity, prepare))
    return {"cache_hit": hit, "version": agent["kwargs"]["version"]}


@contextmanager
def model_gateway(agent, env):
    """Forward only this agent's Messages/Responses endpoints, without persisting credentials."""
    base = agent.get("base_url")
    if not base:
        raise ValueError("An explicit model base_url is required for isolated evolution")
    if urlsplit(base).scheme not in ("http", "https") or not urlsplit(base).hostname:
        raise ValueError("Evolution requires an HTTP(S) model endpoint")
    codex = agent["import_path"].endswith("PreparedCodex")
    allowed = {"/v1/responses"} if codex else {"/v1/messages", "/v1/messages/count_tokens"}
    opener = opener_for(base, env)

    class Handler(BaseHTTPRequestHandler):
        def _drain_small_body(self, limit: int = 64 * 1024) -> None:
            # Drain small declared request bodies before early 403 replies; otherwise closing
            # the Unix socket while a client is between header and body writes causes
            # BrokenPipeError instead of letting it read the 403 status.
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return
            if not 0 < length <= limit:
                return
            previous_timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(1.0)
                self.rfile.read(length)
            except OSError:
                pass
            finally:
                try:
                    self.connection.settimeout(previous_timeout)
                except OSError:
                    pass

        def do_POST(self):
            parsed = urlsplit(self.path)
            if parsed.scheme or parsed.netloc or parsed.path not in allowed:
                self._drain_small_body()
                self.send_error(403, "Only the selected model API is available")
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= length <= 64 * 1024**2:
                    raise ValueError("Invalid request size")
                raw = self.rfile.read(length)
                decoded = (
                    gzip.decompress(raw) if self.headers.get("Content-Encoding") == "gzip" else raw
                )
                body = json.loads(decoded)
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                tools = body.get("tools", [])
                if not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools):
                    raise ValueError("Invalid tools")
                if body.get("mcp_servers") or any(
                    str(tool.get("type", "")).startswith(("web_", "mcp")) for tool in tools
                ):
                    self.send_error(
                        403, "Hosted web and MCP tools are unavailable during evolution"
                    )
                    return
                if body.get("model") != agent["model_name"]:
                    self.send_error(403, "Only the frozen research model is available")
                    return
            except (ValueError, TypeError, OSError):
                self.send_error(400, "Invalid model request")
                return
            suffix = self.path.removeprefix("/v1") if codex else self.path
            url = base.rstrip("/") + suffix
            excluded = {
                "host",
                "content-length",
                "connection",
                "proxy-authorization",
                "proxy-connection",
                "transfer-encoding",
            }
            headers = {
                key: value for key, value in self.headers.items() if key.lower() not in excluded
            }
            request = Request(url, data=raw, headers=headers, method="POST")
            try:
                try:
                    response = opener.open(request, timeout=120)
                except HTTPError as error:
                    response = error
                with response:
                    self.send_response(response.status)
                    for key in ("Content-Type", "Content-Encoding"):
                        if response.headers.get(key):
                            self.send_header(key, response.headers[key])
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while chunk := response.read1(65536):
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (OSError, ValueError):
                self.close_connection = True

        def log_message(self, *args):
            pass  # Native CLI logs own the conversation; never duplicate auth headers or bodies.

    class Server(ThreadingMixIn, UnixStreamServer):
        daemon_threads = True

    # Unix socket names are limited to 108 bytes on Linux; campaign paths are often much longer.
    with tempfile.TemporaryDirectory(prefix="hvb-model-", dir="/tmp") as directory:
        Path(directory).chmod(0o755)
        socket = Path(directory) / "endpoint.sock"
        with Server(str(socket), Handler) as server:
            socket.chmod(0o666)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            selected = deepcopy(agent)
            selected["base_url"] = "http://127.0.0.1:8765" + ("/v1" if codex else "")
            selected["kwargs"]["disable_web_search"] = True
            try:
                yield (
                    selected,
                    {
                        "type": "bind",
                        "source": directory,
                        "target": "/run/model-api",
                        "read_only": True,
                    },
                )
            finally:
                server.shutdown()
                thread.join()
