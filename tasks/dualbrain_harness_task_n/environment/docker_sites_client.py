"""Task-side site controls and loopback forwards; no access to the Docker API."""

import argparse
import json
import os
from pathlib import Path
import select
import socket
import socketserver
import threading
import time
from uuid import uuid4

CONTROL_DIR = Path("/run/cua-sites")
CONTROL_SOCKET = CONTROL_DIR / "control.sock"
TARGETS_FILE = CONTROL_DIR / "targets.json"


def _request_mailbox(payload):
    req_id = uuid4().hex[:16]
    req_dir = CONTROL_DIR / "req"
    res_path = CONTROL_DIR / "res" / f"{req_id}.json"
    tmp_path = req_dir / f".{req_id}.tmp"
    req_path = req_dir / f"{req_id}.json"
    tmp_path.write_text(json.dumps({"id": req_id, "payload": payload}) + "\n", encoding="utf-8")
    os.replace(tmp_path, req_path)
    deadline = time.monotonic() + 1800.0
    while time.monotonic() < deadline:
        if res_path.is_file():
            try:
                return json.loads(res_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        time.sleep(0.1)
    raise TimeoutError(f"Website manager request timed out: {payload.get('action')}")


def request(action, instance=None, sites=None):
    payload = {"action": action}
    if instance is not None:
        payload.update(instance=instance, sites=sites)
    if CONTROL_SOCKET.exists():
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(900)
            connection.connect(str(CONTROL_SOCKET))
            connection.sendall(json.dumps(payload).encode() + b"\n")
            response = json.loads(connection.makefile("rb").readline(65536))
    else:
        response = _request_mailbox(payload)
    if not response.get("ok"):
        raise RuntimeError(response.get("error", "Invalid website manager response"))
    return response["result"]


def forward():
    namespace = os.environ["CUA_SITE_NAMESPACE"]
    instances = [int(value) for value in os.environ["CUA_ALLOWED"].split()]
    catalog_path = Path(__file__).resolve().with_name("site-images.json")
    if not catalog_path.is_file():
        catalog_path = Path("/opt/site-images.json")
    catalog = json.loads(catalog_path.read_text())

    def _resolve_target(local_port, default_target):
        if TARGETS_FILE.is_file():
            try:
                mapping = json.loads(TARGETS_FILE.read_text(encoding="utf-8"))
                override = mapping.get(str(local_port))
                if isinstance(override, list) and len(override) == 2:
                    return (str(override[0]), int(override[1]))
            except (OSError, ValueError):
                pass
        return default_target

    class Forward(socketserver.BaseRequestHandler):
        def handle(self):
            target = _resolve_target(self.server.local_port, self.server.target)
            try:
                with socket.create_connection(target, timeout=10) as upstream:
                    while True:
                        readable, _, _ = select.select([self.request, upstream], [], [], 120)
                        if not readable:
                            return
                        for source in readable:
                            data = source.recv(65536)
                            if not data:
                                return
                            (upstream if source is self.request else self.request).sendall(data)
            except OSError:
                return

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    servers = []
    try:
        for instance in instances:
            for site, item in catalog["sites"].items():
                local_port = item["base_port"] + 100 * instance
                server = Server(("127.0.0.1", local_port), Forward)
                server.local_port = local_port
                server.target = (f"{namespace}-{site}-{instance}", item["port"])
                threading.Thread(target=server.serve_forever, daemon=True).start()
                servers.append(server)
        Path("/run/cua-forward-ready").touch()
        threading.Event().wait()
    finally:
        Path("/run/cua-forward-ready").unlink(missing_ok=True)
        for server in servers:
            server.shutdown()
            server.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "down", "ready", "status", "cleanup", "forward"))
    parser.add_argument("sites", nargs="*")
    args = parser.parse_args()
    if args.action == "forward":
        return forward()
    if args.action in ("ready", "status", "cleanup"):
        print(json.dumps(request(args.action)))
        return
    sites = ["reddit" if name == "forum" else name for name in args.sites]
    sites = sites or (
        ["reddit", "shopping", "shopping_admin"]
        if args.action == "up"
        else ["reddit", "shopping", "shopping_admin", "gitlab"]
    )
    instances = (
        [int(os.environ.get("INSTANCE", "0"))]
        if args.action == "up" or "INSTANCE" in os.environ
        else [int(i) for i in os.environ["CUA_ALLOWED"].split()]
    )
    for instance in instances:
        print(
            json.dumps(request("reset" if args.action == "up" else "down", instance, sites)),
            flush=True,
        )


if __name__ == "__main__":
    main()
