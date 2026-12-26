"""Zero-dependency shared-filesystem mailbox RPC worker and async host client.

Runs inside any remote cluster container (both CPU `env-gateway` sandboxes and GPU `gpu-proxy`
jobs) over a per-phase shared directory mounted at `/run/hb-rpc`. Because control messages and
file transfers flow through atomic POSIX files on shared storage:
- Long-running commands never hit HTTP/Ingress idle timeouts.
- Network-isolated containers (`unshare -rn`, loopback-only) remain fully controllable without
  open ports or Pod IP routing.
- Optional allowlist egress runs a trusted HTTP/CONNECT proxy outside `unshare -rn` over a Unix
  domain socket, enforcing kernel network isolation without `CAP_NET_ADMIN`.
"""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable, Mapping, Sequence
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import threading
import time
from typing import Any
from uuid import uuid4

from harbor.environments.base import ExecResult

WORKER_SCRIPT = '''#!/usr/bin/env python3
"""In-container shared-FS mailbox RPC worker (Python 3 stdlib only)."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
import fnmatch
import ipaddress
import json
import os
from pathlib import Path
import pwd
import select
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

SIOCGIFFLAGS = 0x8913
SIOCSIFFLAGS = 0x8914
IFF_UP = 0x1
CLONE_NEWUSER = 0x10000000
CLONE_NEWNET = 0x40000000
PR_SET_CHILD_SUBREAPER = 36
MAX_IDENTITY_ID_MAP = 4294967295


def _identity_map_count(raw_map: str, *, cap: int = MAX_IDENTITY_ID_MAP) -> int:
    """Return an identity 0..N ID range available in the parent user namespace (1 if unprivileged)."""
    for line in raw_map.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            inside, outside, length = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if inside == 0 and outside == 0 and length > 1:
            return min(length, cap)
    return 1


def _write_child_id_maps(
    proc_dir: Path,
    *,
    uid_range: int,
    gid_range: int,
    fallback_uid: int,
    fallback_gid: int,
) -> str:
    """Map full container UID/GID range into an isolated user+net namespace when CAP_SETUID allows."""
    if uid_range > 1 and gid_range > 1:
        uid_written = False
        try:
            (proc_dir / "uid_map").write_text(f"0 0 {uid_range}\\n", encoding="utf-8")
            uid_written = True
            (proc_dir / "gid_map").write_text(f"0 0 {gid_range}\\n", encoding="utf-8")
            return "identity"
        except OSError:
            if uid_written:
                try:
                    (proc_dir / "setgroups").write_text("deny\\n", encoding="utf-8")
                except OSError:
                    pass
                (proc_dir / "gid_map").write_text(f"0 {fallback_gid} 1\\n", encoding="utf-8")
                return "single"
    try:
        (proc_dir / "setgroups").write_text("deny\\n", encoding="utf-8")
    except OSError:
        pass
    (proc_dir / "uid_map").write_text(f"0 {fallback_uid} 1\\n", encoding="utf-8")
    (proc_dir / "gid_map").write_text(f"0 {fallback_gid} 1\\n", encoding="utf-8")
    return "single"


def _spawn_in_isolated_netns(child_args: list[str]) -> int:
    """Launch worker inside CLONE_NEWUSER|CLONE_NEWNET preserving multi-UID maps when root."""
    c2p_r, c2p_w = os.pipe()
    p2c_r, p2c_w = os.pipe()
    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                __file__,
                *child_args,
                "--netns-ready-fd",
                str(c2p_w),
                "--netns-go-fd",
                str(p2c_r),
            ],
            pass_fds=(c2p_w, p2c_r),
        )
        os.close(c2p_w)
        c2p_w = -1
        os.close(p2c_r)
        p2c_r = -1

        status = os.read(c2p_r, 16)
        os.close(c2p_r)
        c2p_r = -1
        if status != b"OK":
            os.close(p2c_w)
            p2c_w = -1
            proc.wait()
            proc = None
            return subprocess.run(
                ["unshare", "-rn", sys.executable, "-u", __file__, *child_args],
                check=False,
            ).returncode

        if os.geteuid() == 0:
            try:
                uid_range = _identity_map_count(Path("/proc/self/uid_map").read_text(encoding="utf-8"))
                gid_range = _identity_map_count(Path("/proc/self/gid_map").read_text(encoding="utf-8"))
            except OSError:
                uid_range = gid_range = 1
        else:
            uid_range = gid_range = 1

        _write_child_id_maps(
            Path(f"/proc/{proc.pid}"),
            uid_range=uid_range,
            gid_range=gid_range,
            fallback_uid=os.getuid(),
            fallback_gid=os.getgid(),
        )
        os.write(p2c_w, b"GO")
        os.close(p2c_w)
        p2c_w = -1
        return proc.wait()
    finally:
        for fd in (c2p_r, c2p_w, p2c_r, p2c_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait()


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _list_netns_interfaces() -> list[str]:
    """List interfaces in the calling process's active kernel network namespace.

    Reads `socket.if_nameindex()` / `/proc/self/net/dev` rather than `/sys/class/net`, because
    `/sys/class/net` reflects the parent mount namespace's sysfs after `unshare -rn`.
    """
    try:
        names = sorted({name for _, name in socket.if_nameindex()})
        if names:
            return names
    except OSError:
        pass
    proc_dev = Path("/proc/self/net/dev")
    if proc_dev.is_file():
        names = []
        for line in proc_dev.read_text(encoding="utf-8", errors="replace").splitlines()[2:]:
            iface, sep, _ = line.partition(":")
            if sep and iface.strip():
                names.append(iface.strip())
        if names:
            return sorted(set(names))
    return ["lo"]


def _bring_up_loopback() -> list[str]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ifr = struct.pack("16sH14s", b"lo", 0, b"")
        flags = struct.unpack("16sH14s", fcntl.ioctl(sock.fileno(), SIOCGIFFLAGS, ifr))[1]
        fcntl.ioctl(
            sock.fileno(),
            SIOCSIFFLAGS,
            struct.pack("16sH14s", b"lo", flags | IFF_UP, b""),
        )
    finally:
        sock.close()
    return _list_netns_interfaces()


def _host_matches_allowlist(host: str, allowed_hosts: list[str]) -> bool:
    candidate = host.strip().lower().rstrip(".")
    if not candidate:
        return False
    candidate_ip = None
    try:
        candidate_ip = ipaddress.ip_address(candidate)
    except ValueError:
        pass
    for raw_entry in allowed_hosts:
        entry = str(raw_entry).strip().lower().rstrip(".")
        if not entry:
            continue
        if "/" in entry and candidate_ip is not None:
            try:
                if candidate_ip in ipaddress.ip_network(entry, strict=False):
                    return True
            except ValueError:
                pass
            continue
        if entry.startswith("*."):
            suffix = entry[1:]
            if candidate.endswith(suffix) and len(candidate) > len(suffix):
                return True
            continue
        if candidate == entry:
            return True
    return False


def _pipe_sockets(client: socket.socket, upstream: socket.socket) -> None:
    peers = {client: upstream, upstream: client}
    try:
        while peers:
            readable, _, _ = select.select(list(peers), [], [], 120.0)
            if not readable:
                continue
            for src in readable:
                dst = peers.get(src)
                if dst is None:
                    continue
                data = src.recv(65536)
                if not data:
                    try:
                        dst.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
                    peers.pop(src, None)
                    continue
                dst.sendall(data)
    except OSError:
        pass


def _load_active_policy(policy_file: Path | None, fallback_mode: str, fallback_hosts: list[str]):
    if policy_file is not None and policy_file.is_file():
        try:
            data = json.loads(policy_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return (
                    str(data.get("network_mode") or fallback_mode),
                    list(data.get("allowed_hosts") or []),
                )
        except (OSError, ValueError):
            pass
    return fallback_mode, fallback_hosts


def _make_http_proxy_handler(
    allowed_hosts: list[str],
    *,
    policy_file: Path | None = None,
    initial_mode: str = "allowlist",
):
    """Build a reusable HTTP/CONNECT proxy handler honoring optional dynamic NetworkPolicy."""

    class HttpProxyHandler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            self.request.settimeout(30.0)
            buf = b""
            try:
                while b"\\r\\n\\r\\n" not in buf and len(buf) < 65536:
                    chunk = self.request.recv(4096)
                    if not chunk:
                        return
                    buf += chunk
            except OSError:
                return
            head, sep, rest = buf.partition(b"\\r\\n\\r\\n")
            if not sep:
                return
            lines = head.decode("iso-8859-1", errors="replace").split("\\r\\n")
            if not lines:
                return
            parts = lines[0].split(" ", 2)
            if len(parts) != 3:
                self.request.sendall(b"HTTP/1.1 400 Bad Request\\r\\nConnection: close\\r\\n\\r\\n")
                return
            method, target, version = parts
            host = ""
            port = 80
            forward_bytes = b""
            if method.upper() == "CONNECT":
                host_part, _, port_part = target.rpartition(":")
                host = host_part.strip("[]") if host_part else target.strip("[]")
                port = int(port_part) if port_part.isdigit() else 443
            else:
                parsed = urlsplit(target)
                host = (parsed.hostname or "").strip()
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                req_path = parsed.path or "/"
                if parsed.query:
                    req_path += "?" + parsed.query
                new_headers = [f"{method} {req_path} {version}"]
                has_conn = False
                for hdr in lines[1:]:
                    low = hdr.lower()
                    if low.startswith("proxy-connection:"):
                        continue
                    if low.startswith("connection:"):
                        new_headers.append("Connection: close")
                        has_conn = True
                        continue
                    new_headers.append(hdr)
                if not has_conn:
                    new_headers.append("Connection: close")
                forward_bytes = (
                    ("\\r\\n".join(new_headers) + "\\r\\n\\r\\n").encode("iso-8859-1") + rest
                )
            active_mode, active_hosts = _load_active_policy(
                policy_file, initial_mode, allowed_hosts
            )
            if active_mode == "no-network" or (
                active_mode == "allowlist" and not _host_matches_allowlist(host, active_hosts)
            ):
                self.request.sendall(
                    b"HTTP/1.1 403 Forbidden\\r\\nContent-Type: text/plain\\r\\nConnection: close\\r\\n\\r\\n"
                    b"Blocked by network egress policy\\n"
                )
                return
            try:
                upstream = socket.create_connection((host, port), timeout=30.0)
            except OSError as exc:
                msg = (
                    f"HTTP/1.1 502 Bad Gateway\\r\\nConnection: close\\r\\n\\r\\n{exc}\\n"
                ).encode("utf-8", "replace")
                self.request.sendall(msg)
                return
            with upstream:
                self.request.settimeout(None)
                upstream.settimeout(None)
                if method.upper() == "CONNECT":
                    self.request.sendall(b"HTTP/1.1 200 Connection Established\\r\\n\\r\\n")
                    if rest:
                        upstream.sendall(rest)
                else:
                    upstream.sendall(forward_bytes)
                _pipe_sockets(self.request, upstream)

    return HttpProxyHandler


def _start_outer_allowlist_proxy(
    sock_path: Path,
    allowed_hosts: list[str],
    *,
    policy_file: Path | None = None,
    initial_mode: str = "allowlist",
):
    """Serve an HTTP/CONNECT proxy on a Unix socket outside the isolated netns.

    When `policy_file` is provided (typically on a kernel read-only mount owned by the host),
    the active policy (`public`, `allowlist`, or `no-network`) is reloaded on every connection
    so Harbor can switch phases dynamically without `CAP_NET_ADMIN`.
    """
    if sock_path.exists():
        sock_path.unlink()
    handler = _make_http_proxy_handler(
        allowed_hosts,
        policy_file=policy_file,
        initial_mode=initial_mode,
    )

    class UnixServer(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True
        allow_reuse_address = True

    server = UnixServer(str(sock_path), handler)
    os.chmod(sock_path, 0o666)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _start_local_forward_proxy(
    port: int,
    allowed_hosts: list[str],
    *,
    policy_file: Path | None = None,
    initial_mode: str = "public",
):
    """Serve an explicit loopback HTTP/CONNECT proxy on `127.0.0.1:<port>` without mutating env."""
    handler = _make_http_proxy_handler(
        allowed_hosts,
        policy_file=policy_file,
        initial_mode=initial_mode,
    )

    class TcpServer(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = TcpServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _start_inner_loopback_bridge(sock_path: Path, port: int = 0):
    """Bridge `127.0.0.1:<port>` inside netns to the outer allowlist Unix socket."""

    class BridgeHandler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                    upstream.connect(str(sock_path))
                    _pipe_sockets(self.request, upstream)
            except OSError:
                return

    class TcpServer(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = TcpServer(("127.0.0.1", port), BridgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _write_chunk(directory: Path, seq: int, payload: bytes) -> None:
    tmp = directory / f".{seq:08d}.tmp"
    dst = directory / f"{seq:08d}.bin"
    tmp.write_bytes(payload)
    os.chmod(tmp, 0o666)
    os.replace(tmp, dst)


def _touch_marker(path: Path) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(b"")
    os.chmod(tmp, 0o666)
    os.replace(tmp, path)


def _start_mailbox_egress_bridge(egress_dir: Path, stop_event: threading.Event, port: int = 0):
    """Bridge `127.0.0.1:<port>` HTTP/CONNECT proxy over shared-FS to host `HostEgressRelay`."""
    open_dir = egress_dir / "open"
    conns_dir = egress_dir / "conns"
    for directory in (egress_dir, open_dir, conns_dir):
        directory.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(directory, 0o777)
        except OSError:
            pass

    class MailboxProxyHandler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            self.request.settimeout(30.0)
            buf = b""
            try:
                while b"\\r\\n\\r\\n" not in buf and len(buf) < 65536:
                    chunk = self.request.recv(4096)
                    if not chunk:
                        return
                    buf += chunk
            except OSError:
                return
            head, sep, rest = buf.partition(b"\\r\\n\\r\\n")
            if not sep:
                return
            lines = head.decode("iso-8859-1", errors="replace").split("\\r\\n")
            if not lines:
                return
            parts = lines[0].split(" ", 2)
            if len(parts) != 3:
                self.request.sendall(b"HTTP/1.1 400 Bad Request\\r\\nConnection: close\\r\\n\\r\\n")
                return
            method, target, version = parts
            if method.upper() == "CONNECT":
                host_part, _, port_part = target.rpartition(":")
                host = host_part.strip("[]") if host_part else target.strip("[]")
                port = int(port_part) if port_part.isdigit() else 443
                initial = rest
            else:
                parsed = urlsplit(target)
                host = (parsed.hostname or "").strip()
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                req_path = parsed.path or "/"
                if parsed.query:
                    req_path += "?" + parsed.query
                new_headers = [f"{method} {req_path} {version}"]
                has_conn = False
                for hdr in lines[1:]:
                    low = hdr.lower()
                    if low.startswith("proxy-connection:"):
                        continue
                    if low.startswith("connection:"):
                        has_conn = True
                        new_headers.append("Connection: close")
                        continue
                    new_headers.append(hdr)
                if not has_conn:
                    new_headers.append("Connection: close")
                initial = ("\\r\\n".join(new_headers) + "\\r\\n\\r\\n").encode("iso-8859-1") + rest

            conn_id = uuid4().hex[:16]
            conn_dir = conns_dir / conn_id
            c2s_dir = conn_dir / "c2s"
            s2c_dir = conn_dir / "s2c"
            for d in (conn_dir, c2s_dir, s2c_dir):
                d.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(d, 0o777)
                except OSError:
                    pass
            _atomic_write_json(
                open_dir / f"{conn_id}.json",
                {
                    "id": conn_id,
                    "method": method.upper(),
                    "host": host,
                    "port": port,
                    "initial_b64": base64.b64encode(initial).decode("ascii"),
                },
            )
            meta_path = conn_dir / "meta.json"
            deadline = time.monotonic() + 45.0
            meta = None
            while time.monotonic() < deadline and not stop_event.is_set():
                if meta_path.is_file():
                    try:
                        meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        break
                    except (OSError, ValueError):
                        pass
                time.sleep(0.015)
            if meta is None:
                try:
                    self.request.sendall(
                        b"HTTP/1.1 504 Gateway Timeout\\r\\nConnection: close\\r\\n\\r\\n"
                        b"Host egress relay timed out\\n"
                    )
                except OSError:
                    pass
                return
            if not meta.get("ok"):
                status = int(meta.get("status") or 502)
                reason = "Forbidden" if status == 403 else "Bad Gateway"
                err_body = (str(meta.get("error") or "Egress error") + "\\n").encode("utf-8", "replace")
                try:
                    self.request.sendall(
                        f"HTTP/1.1 {status} {reason}\\r\\nContent-Type: text/plain\\r\\n"
                        f"Content-Length: {len(err_body)}\\r\\nConnection: close\\r\\n\\r\\n".encode(
                            "ascii"
                        )
                        + err_body
                    )
                except OSError:
                    pass
                return

            if method.upper() == "CONNECT":
                try:
                    self.request.sendall(b"HTTP/1.1 200 Connection Established\\r\\n\\r\\n")
                except OSError:
                    _touch_marker(conn_dir / "closed")
                    return

            done = threading.Event()

            def _pump_c2s() -> None:
                seq = 1
                self.request.settimeout(1.0)
                try:
                    while not done.is_set() and not stop_event.is_set():
                        try:
                            data = self.request.recv(65536)
                        except TimeoutError:
                            continue
                        except OSError:
                            break
                        if not data:
                            break
                        _write_chunk(c2s_dir, seq, data)
                        seq += 1
                finally:
                    try:
                        _touch_marker(c2s_dir / "eof")
                    except OSError:
                        pass

            c2s_thread = threading.Thread(target=_pump_c2s, daemon=True)
            c2s_thread.start()
            s2c_seq = 1
            eof_path = s2c_dir / "eof"
            try:
                while not stop_event.is_set():
                    chunk_path = s2c_dir / f"{s2c_seq:08d}.bin"
                    if chunk_path.is_file():
                        try:
                            data = chunk_path.read_bytes()
                        except OSError:
                            time.sleep(0.01)
                            continue
                        if data:
                            self.request.sendall(data)
                        s2c_seq += 1
                        continue
                    if eof_path.is_file():
                        break
                    time.sleep(0.01)
            except OSError:
                pass
            finally:
                done.set()
                try:
                    self.request.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                try:
                    _touch_marker(conn_dir / "closed")
                except OSError:
                    pass
                c2s_thread.join(timeout=2.0)

    class TcpServer(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = TcpServer(("127.0.0.1", port), MailboxProxyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _resolve_user_preexec(user: str | int | None):
    if user is None:
        return None
    if isinstance(user, int):
        target_uid = user
        try:
            entry = pwd.getpwuid(target_uid)
            target_gid = entry.pw_gid
            target_home = entry.pw_dir
            target_name = entry.pw_name
        except KeyError:
            target_gid = target_uid
            target_home = None
            target_name = None
    else:
        raw = str(user).strip()
        if not raw:
            return None
        if raw.isdigit():
            return _resolve_user_preexec(int(raw))
        entry = pwd.getpwnam(raw)
        target_uid = entry.pw_uid
        target_gid = entry.pw_gid
        target_home = entry.pw_dir
        target_name = entry.pw_name
    if target_uid == os.geteuid():
        return None
    return target_uid, target_gid, target_home, target_name


def _copy_with_exclusions(src: Path, dst: Path, exclude: list[str]) -> None:
    if dst.exists():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if src.is_file() or src.is_symlink():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst, follow_symlinks=False)
        try:
            os.chmod(dst, dst.stat().st_mode | 0o444)
        except OSError:
            pass
        return
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        kept_dirs = []
        for d in dirs:
            rel = (rel_root / d).as_posix()
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(d, pat) for pat in exclude):
                continue
            kept_dirs.append(d)
            target_dir = dst / rel
            target_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(target_dir, 0o755)
            except OSError:
                pass
        dirs[:] = kept_dirs
        for f in files:
            rel = (rel_root / f).as_posix()
            if any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(f, pat) for pat in exclude):
                continue
            src_file = Path(root) / f
            dst_file = dst / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if src_file.is_symlink():
                os.symlink(os.readlink(src_file), dst_file)
            else:
                shutil.copy2(src_file, dst_file)
                try:
                    os.chmod(dst_file, dst_file.stat().st_mode | 0o444)
                except OSError:
                    pass


def _run_worker(rpc_dir: Path, config: dict, allowlist_socket: str | None) -> int:
    # Keep container-created subdirectories inside shared trial storage writable by the host UID
    # so host-side artifact pruning and trial cleanup succeed across container/host UID boundaries.
    os.umask(0o000)
    req_dir = rpc_dir / "req"
    res_dir = rpc_dir / "res"
    out_dir = rpc_dir / "out"
    cancel_dir = rpc_dir / "cancel"
    for directory in (req_dir, res_dir, out_dir, cancel_dir):
        directory.mkdir(parents=True, exist_ok=True)

    network_mode = str(config.get("network_mode") or "public")
    use_netns = bool(config.get("use_netns")) or network_mode in ("no-network", "allowlist")
    interfaces: list[str] = []
    if use_netns:
        interfaces = _bring_up_loopback()
        non_lo = [name for name in interfaces if name != "lo"]
        if non_lo:
            raise RuntimeError(
                f"Network isolation verification failed; non-loopback interfaces present: {non_lo}"
            )
    else:
        interfaces = _list_netns_interfaces()

    base_env = dict(os.environ)
    for key, value in (config.get("base_env") or {}).items():
        base_env[str(key)] = str(value)

    stop_event = threading.Event()
    bridge_server = None
    allowlist_proxy_port = None
    local_proxy_port = None
    egress_mode = str(config.get("egress_mode") or "none")
    requested_local_port = config.get("local_proxy_port")
    bind_port = int(requested_local_port) if requested_local_port else 0
    if egress_mode == "host":
        bridge_server, allowlist_proxy_port = _start_mailbox_egress_bridge(
            rpc_dir / "egress", stop_event, port=bind_port
        )
        local_proxy_port = allowlist_proxy_port
    elif allowlist_socket:
        bridge_server, allowlist_proxy_port = _start_inner_loopback_bridge(
            Path(allowlist_socket), port=bind_port
        )
        local_proxy_port = allowlist_proxy_port
    elif bind_port and not use_netns and network_mode != "no-network":
        bridge_server, local_proxy_port = _start_local_forward_proxy(
            bind_port,
            list(config.get("allowed_hosts") or []),
            initial_mode=network_mode,
        )
    if allowlist_proxy_port is not None:
        proxy_url = f"http://127.0.0.1:{allowlist_proxy_port}"
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            base_env[var] = proxy_url
        base_env["NO_PROXY"] = "localhost,127.0.0.1,::1"
        base_env["no_proxy"] = "localhost,127.0.0.1,::1"

    default_cwd = config.get("default_cwd") or "/app/work"
    active_procs: dict[str, subprocess.Popen] = {}
    procs_lock = threading.Lock()

    # Container pods without an init reaper (PID 1 is often bash/sh) leave orphaned grandchildren
    # (e.g. vLLM EngineCore or multiprocessing.resource_tracker) in zombie state; psutil.wait_procs
    # treats unreaped zombies as still alive. Acting as a subreaper and reaping only adopted zombie
    # PIDs outside active_procs avoids stealing exit codes from worker-owned Popen handles.
    def _enable_subreaper() -> bool:
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            return int(libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)) == 0
        except (AttributeError, OSError):
            return False

    def _reap_orphaned_zombies() -> None:
        my_pid = os.getpid()
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return
        while not stop_event.is_set():
            try:
                entries = os.listdir("/proc")
            except OSError:
                entries = []
            for name in entries:
                if not name.isdigit():
                    continue
                try:
                    stat_text = Path(f"/proc/{name}/stat").read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                rparen = stat_text.rfind(")")
                if rparen < 0:
                    continue
                fields = stat_text[rparen + 2 :].split()
                if len(fields) < 2 or fields[0] != "Z":
                    continue
                try:
                    ppid = int(fields[1])
                except ValueError:
                    continue
                if ppid != my_pid:
                    continue
                pid = int(name)
                with procs_lock:
                    owned_pids = {p.pid for p in active_procs.values()}
                    if pid in owned_pids:
                        continue
                    try:
                        os.waitpid(pid, os.WNOHANG)
                    except (ChildProcessError, OSError):
                        pass
            stop_event.wait(0.1)

    if _enable_subreaper():
        reaper_thread = threading.Thread(target=_reap_orphaned_zombies, daemon=True)
        reaper_thread.start()

    def _heartbeat_loop() -> None:
        hb_path = rpc_dir / "heartbeat.json"
        while not stop_event.is_set():
            try:
                _atomic_write_json(hb_path, {"pid": os.getpid(), "ts": time.time()})
            except OSError:
                pass
            stop_event.wait(3.0)

    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb_thread.start()

    _atomic_write_json(
        rpc_dir / "ready.json",
        {
            "pid": os.getpid(),
            "uid": os.geteuid(),
            "cwd": default_cwd,
            "network_mode": network_mode,
            "interfaces": interfaces,
            "allowlist_proxy_port": allowlist_proxy_port,
            "local_proxy_port": local_proxy_port,
            "started_at": time.time(),
        },
    )

    shell_bin = "/bin/bash" if Path("/bin/bash").is_file() else "/bin/sh"

    def _ensure_host_readable(root: Path) -> None:
        if not root.is_dir():
            return
        for dirpath, dirnames, filenames in os.walk(root):
            try:
                st = os.lstat(dirpath)
                if (st.st_mode & 0o005) != 0o005:
                    os.chmod(dirpath, (st.st_mode & 0o7777) | 0o055)
            except OSError:
                pass
            for name in filenames:
                p = Path(dirpath) / name
                try:
                    st = os.lstat(p)
                    if not os.path.islink(p) and (st.st_mode & 0o004) != 0o004:
                        os.chmod(p, (st.st_mode & 0o7777) | 0o044)
                except OSError:
                    pass

    def _kill_pg(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass

    def _handle_request(req_path: Path) -> None:
        try:
            req = json.loads(req_path.read_text(encoding="utf-8"))
        except Exception:
            return
        req_id = str(req["id"])
        op = str(req.get("op") or "exec")
        res_path = res_dir / f"{req_id}.json"
        try:
            if op == "is_dir":
                _atomic_write_json(res_path, {"ok": True, "value": Path(req["path"]).is_dir()})
                return
            if op == "is_file":
                _atomic_write_json(res_path, {"ok": True, "value": Path(req["path"]).is_file()})
                return
            if op == "copy_in":
                src = Path(req["src"])
                dst = Path(req["dst"])
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst, follow_symlinks=False)
                _atomic_write_json(res_path, {"ok": True})
                return
            if op == "copy_out":
                src = Path(req["src"])
                dst = Path(req["dst"])
                exclude = list(req.get("exclude") or [])
                if not src.exists():
                    _atomic_write_json(res_path, {"ok": False, "error": f"Path not found: {src}"})
                    return
                _copy_with_exclusions(src, dst, exclude)
                _atomic_write_json(res_path, {"ok": True})
                return
            if op == "exec":
                command = str(req["command"])
                cwd = req.get("cwd") or default_cwd
                if cwd and not Path(cwd).is_dir():
                    cwd = "/"
                env = dict(base_env)
                for key, value in (req.get("env") or {}).items():
                    if value is None:
                        env.pop(str(key), None)
                    else:
                        env[str(key)] = str(value)
                if allowlist_proxy_port is not None:
                    proxy_url = f"http://127.0.0.1:{allowlist_proxy_port}"
                    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                        env[var] = proxy_url
                    env["NO_PROXY"] = "localhost,127.0.0.1,::1"
                    env["no_proxy"] = "localhost,127.0.0.1,::1"
                user_spec = _resolve_user_preexec(req.get("user"))
                argv = [shell_bin, "-c", command]
                if user_spec is not None:
                    uid, gid, home, uname = user_spec
                    if home:
                        env["HOME"] = home
                    if uname:
                        env["USER"] = uname
                        env["LOGNAME"] = uname

                    def _drop_privs() -> None:
                        os.setsid()
                        os.setgid(gid)
                        os.setuid(uid)

                    preexec = _drop_privs
                    new_session = False
                else:
                    preexec = None
                    new_session = True

                stdout_path = out_dir / f"{req_id}.stdout"
                stderr_path = out_dir / f"{req_id}.stderr"
                timeout_sec = req.get("timeout_sec")
                deadline = (
                    time.monotonic() + float(timeout_sec)
                    if timeout_sec is not None and float(timeout_sec) > 0
                    else None
                )
                cancel_path = cancel_dir / req_id
                timed_out = False
                cancelled = False
                with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
                    with procs_lock:
                        proc = subprocess.Popen(
                            argv,
                            cwd=cwd,
                            env=env,
                            stdout=out_f,
                            stderr=err_f,
                            start_new_session=new_session,
                            preexec_fn=preexec,
                        )
                        active_procs[req_id] = proc
                    try:
                        while proc.poll() is None:
                            if stop_event.is_set() or cancel_path.exists():
                                cancelled = True
                                _kill_pg(proc)
                                break
                            if deadline is not None and time.monotonic() >= deadline:
                                timed_out = True
                                _kill_pg(proc)
                                break
                            time.sleep(0.05)
                        rc = proc.wait()
                    finally:
                        with procs_lock:
                            active_procs.pop(req_id, None)
                try:
                    os.chmod(stdout_path, 0o644)
                    os.chmod(stderr_path, 0o644)
                except OSError:
                    pass
                host_readable = config.get("host_readable_dirs")
                if host_readable is None:
                    host_readable = ("/logs/agent", "/logs/verifier", "/logs/artifacts")
                for log_root in host_readable:
                    _ensure_host_readable(Path(log_root))
                _atomic_write_json(
                    res_path,
                    {
                        "ok": True,
                        "return_code": rc,
                        "timed_out": timed_out,
                        "cancelled": cancelled,
                    },
                )
                return
            _atomic_write_json(res_path, {"ok": False, "error": f"Unknown op: {op}"})
        except Exception as exc:
            _atomic_write_json(
                res_path,
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
            )

    seen: set[str] = set()
    shutdown_path = rpc_dir / "shutdown"
    executor = ThreadPoolExecutor(max_workers=16)
    try:
        while not shutdown_path.exists() and not stop_event.is_set():
            try:
                entries = sorted(req_dir.glob("*.json"))
            except OSError:
                entries = []
            for entry in entries:
                name = entry.name
                if name in seen:
                    continue
                seen.add(name)
                executor.submit(_handle_request, entry)
            time.sleep(0.05)
    finally:
        stop_event.set()
        with procs_lock:
            lingering = list(active_procs.values())
        for proc in lingering:
            _kill_pg(proc)
        executor.shutdown(wait=False)
        if bridge_server is not None:
            bridge_server.shutdown()
            bridge_server.server_close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rpc-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--in-netns", action="store_true")
    parser.add_argument("--allowlist-socket", default=None)
    parser.add_argument("--netns-ready-fd", type=int, default=None)
    parser.add_argument("--netns-go-fd", type=int, default=None)
    args = parser.parse_args()

    if args.netns_ready_fd is not None and args.netns_go_fd is not None:
        libc = ctypes.CDLL(None, use_errno=True)
        rc = libc.unshare(CLONE_NEWUSER | CLONE_NEWNET)
        if rc != 0:
            try:
                os.write(args.netns_ready_fd, b"ERR")
            finally:
                os.close(args.netns_ready_fd)
                os.close(args.netns_go_fd)
            return 125
        os.write(args.netns_ready_fd, b"OK")
        os.close(args.netns_ready_fd)
        ack = b""
        while len(ack) < 2:
            chunk = os.read(args.netns_go_fd, 2 - len(ack))
            if not chunk:
                break
            ack += chunk
        os.close(args.netns_go_fd)
        if ack != b"GO":
            return 125
        os.setgid(0)
        os.setuid(0)
        args.in_netns = True

    rpc_dir = Path(args.rpc_dir)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    network_mode = str(config.get("network_mode") or "public")
    egress_mode = str(config.get("egress_mode") or "none")
    use_pod_proxy = (
        egress_mode != "host"
        and (bool(config.get("use_egress_proxy")) or network_mode == "allowlist")
    )
    use_netns = bool(config.get("use_netns")) or network_mode in ("no-network", "allowlist")

    if not args.in_netns and use_netns:
        child_args = [
            "--rpc-dir",
            str(rpc_dir),
            "--config",
            str(args.config),
            "--in-netns",
        ]
        if use_pod_proxy:
            allowed_hosts = list(config.get("allowed_hosts") or [])
            policy_raw = config.get("policy_file")
            policy_file = Path(policy_raw) if policy_raw else None
            sock_path = Path(f"/tmp/hb-allowlist-{os.getpid()}.sock")
            proxy_server = _start_outer_allowlist_proxy(
                sock_path,
                allowed_hosts,
                policy_file=policy_file,
                initial_mode=network_mode,
            )
            try:
                return _spawn_in_isolated_netns(
                    [*child_args, "--allowlist-socket", str(sock_path)]
                )
            finally:
                proxy_server.shutdown()
                proxy_server.server_close()
                if sock_path.exists():
                    sock_path.unlink(missing_ok=True)
        return _spawn_in_isolated_netns(child_args)

    return _run_worker(rpc_dir, config, args.allowlist_socket)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def stage_rpc_worker(
    host_rpc_dir: Path,
    *,
    base_env: Mapping[str, str] | None = None,
    default_cwd: str | None = "/app/work",
    network_mode: str = "public",
    allowed_hosts: Sequence[str] = (),
    use_netns: bool | None = None,
    use_egress_proxy: bool | None = None,
    egress_mode: str = "none",
    policy_file: str | None = None,
    local_proxy_port: int | None = None,
    host_readable_dirs: Sequence[str] | None = None,
) -> Path:
    """Materialize the worker script and config inside `host_rpc_dir` on shared storage."""
    root = Path(host_rpc_dir).resolve()
    if root.exists():
        shutil.rmtree(root)
    subdirs = ["req", "res", "out", "cancel", "transfer"]
    if egress_mode == "host":
        subdirs.extend(["egress", "egress/open", "egress/conns"])
    for sub in subdirs:
        (root / sub).mkdir(parents=True, exist_ok=True)
        os.chmod(root / sub, 0o777)
    os.chmod(root, 0o777)

    worker_path = root / "worker.py"
    worker_path.write_text(WORKER_SCRIPT, encoding="utf-8")
    os.chmod(worker_path, 0o755)

    config_path = root / "worker-config.json"
    config = {
        "base_env": {str(k): str(v) for k, v in (base_env or {}).items()},
        "default_cwd": default_cwd or "/app/work",
        "network_mode": network_mode,
        "allowed_hosts": list(allowed_hosts),
        "use_netns": (
            bool(use_netns)
            if use_netns is not None
            else network_mode in ("no-network", "allowlist")
        ),
        "use_egress_proxy": (
            bool(use_egress_proxy) if use_egress_proxy is not None else network_mode == "allowlist"
        ),
        "egress_mode": egress_mode,
        "policy_file": policy_file,
        "local_proxy_port": local_proxy_port,
        "host_readable_dirs": list(host_readable_dirs) if host_readable_dirs is not None else None,
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    os.chmod(config_path, 0o644)
    return worker_path


class MailboxClient:
    """Host-side async client for an in-container `remote_exec_worker.py` instance."""

    def __init__(
        self,
        host_rpc_dir: Path,
        container_rpc_dir: str = "/run/hb-rpc",
        *,
        poll_interval: float = 0.05,
        heartbeat_stale_sec: float = 90.0,
        liveness_check: Callable[[], str | None] | None = None,
    ) -> None:
        self.host_rpc_dir = Path(host_rpc_dir).resolve()
        self.container_rpc_dir = container_rpc_dir.rstrip("/")
        self.poll_interval = poll_interval
        self.heartbeat_stale_sec = heartbeat_stale_sec
        self._liveness_check = liveness_check

    async def wait_ready(self, *, timeout_sec: float = 600.0) -> dict[str, Any]:
        """Wait until the remote worker writes `ready.json` or fail if the pod dies."""
        ready_path = self.host_rpc_dir / "ready.json"
        deadline = time.monotonic() + timeout_sec
        last_check = 0.0
        while time.monotonic() < deadline:
            if ready_path.is_file():
                try:
                    return json.loads(ready_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
            now = time.monotonic()
            if self._liveness_check is not None and now - last_check >= 3.0:
                last_check = now
                dead_reason = await asyncio.to_thread(self._liveness_check)
                if dead_reason:
                    raise RuntimeError(f"Remote worker terminated before ready: {dead_reason}")
            await asyncio.sleep(min(0.25, max(0.05, self.poll_interval)))
        raise TimeoutError(f"Remote worker did not become ready within {timeout_sec:.0f}s")

    def _submit_request(self, payload: dict[str, Any]) -> tuple[str, Path]:
        req_id = payload["id"]
        req_path = self.host_rpc_dir / "req" / f"{req_id}.json"
        tmp_path = self.host_rpc_dir / "req" / f".{req_id}.tmp"
        tmp_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, req_path)
        return req_id, self.host_rpc_dir / "res" / f"{req_id}.json"

    async def _call(
        self,
        payload: dict[str, Any],
        *,
        wait_timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        req_id = str(payload.get("id") or uuid4().hex[:16])
        payload = {**payload, "id": req_id}
        _, res_path = await asyncio.to_thread(self._submit_request, payload)
        deadline = (
            time.monotonic() + wait_timeout_sec
            if wait_timeout_sec is not None and wait_timeout_sec > 0
            else None
        )
        hb_path = self.host_rpc_dir / "heartbeat.json"
        last_liveness = 0.0
        try:
            while True:
                if res_path.is_file():
                    try:
                        return json.loads(res_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        pass
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    cancel_file = self.host_rpc_dir / "cancel" / req_id
                    cancel_file.touch()
                    raise TimeoutError(
                        f"Remote RPC request {req_id} timed out after {wait_timeout_sec:.0f}s"
                    )
                if now - last_liveness >= 5.0:
                    last_liveness = now
                    if self._liveness_check is not None:
                        dead_reason = await asyncio.to_thread(self._liveness_check)
                        if dead_reason:
                            raise RuntimeError(
                                f"Remote container exited unexpectedly: {dead_reason}"
                            )
                    elif hb_path.is_file():
                        try:
                            hb = json.loads(hb_path.read_text(encoding="utf-8"))
                            if time.time() - float(hb.get("ts", 0)) > self.heartbeat_stale_sec:
                                raise RuntimeError("Remote worker heartbeat became stale")
                        except (OSError, ValueError):
                            pass
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            cancel_file = self.host_rpc_dir / "cancel" / req_id
            try:
                cancel_file.touch()
            except OSError:
                pass
            raise

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_sec: int | float | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        """Execute a shell command inside the remote container and return Harbor `ExecResult`."""
        req_id = uuid4().hex[:16]
        wait_cap = (float(timeout_sec) + 60.0) if timeout_sec is not None else None
        response = await self._call(
            {
                "id": req_id,
                "op": "exec",
                "command": command,
                "cwd": cwd,
                "env": dict(env) if env else None,
                "timeout_sec": timeout_sec,
                "user": user,
            },
            wait_timeout_sec=wait_cap,
        )
        if not response.get("ok"):
            raise RuntimeError(f"Remote exec failed: {response.get('error', 'unknown error')}")
        out_path = self.host_rpc_dir / "out" / f"{req_id}.stdout"
        err_path = self.host_rpc_dir / "out" / f"{req_id}.stderr"
        stdout = (
            out_path.read_text(encoding="utf-8", errors="replace") if out_path.is_file() else ""
        )
        stderr = (
            err_path.read_text(encoding="utf-8", errors="replace") if err_path.is_file() else ""
        )
        if response.get("timed_out"):
            return ExecResult(return_code=124, stdout=stdout, stderr=stderr)
        return ExecResult(
            return_code=int(response.get("return_code", 1)),
            stdout=stdout,
            stderr=stderr,
        )

    async def is_dir(self, path: str) -> bool:
        response = await self._call({"op": "is_dir", "path": str(path)}, wait_timeout_sec=60.0)
        return bool(response.get("ok") and response.get("value"))

    async def is_file(self, path: str) -> bool:
        response = await self._call({"op": "is_file", "path": str(path)}, wait_timeout_sec=60.0)
        return bool(response.get("ok") and response.get("value"))

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        src = Path(source_path)
        token = uuid4().hex[:12]
        staged_host = self.host_rpc_dir / "transfer" / f"up-{token}-{src.name}"
        staged_container = f"{self.container_rpc_dir}/transfer/up-{token}-{src.name}"
        await asyncio.to_thread(shutil.copy2, src, staged_host)
        await asyncio.to_thread(os.chmod, staged_host, staged_host.stat().st_mode | 0o444)
        try:
            response = await self._call(
                {"op": "copy_in", "src": staged_container, "dst": str(target_path)},
                wait_timeout_sec=300.0,
            )
            if not response.get("ok"):
                raise RuntimeError(f"Remote upload_file failed: {response.get('error')}")
        finally:
            staged_host.unlink(missing_ok=True)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        src = Path(source_dir)
        token = uuid4().hex[:12]
        staged_host = self.host_rpc_dir / "transfer" / f"updir-{token}"
        staged_container = f"{self.container_rpc_dir}/transfer/updir-{token}"

        def _stage() -> None:
            shutil.copytree(src, staged_host, symlinks=True)
            for root, dirs, files in os.walk(staged_host):
                os.chmod(root, 0o755)
                for name in dirs:
                    p = os.path.join(root, name)
                    if not os.path.islink(p):
                        os.chmod(p, os.stat(p).st_mode | 0o555)
                for name in files:
                    p = os.path.join(root, name)
                    if not os.path.islink(p):
                        os.chmod(p, os.stat(p).st_mode | 0o444)

        await asyncio.to_thread(_stage)
        try:
            response = await self._call(
                {"op": "copy_in", "src": staged_container, "dst": str(target_dir)},
                wait_timeout_sec=600.0,
            )
            if not response.get("ok"):
                raise RuntimeError(f"Remote upload_dir failed: {response.get('error')}")
        finally:
            await asyncio.to_thread(shutil.rmtree, staged_host, True)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        dst = Path(target_path)
        token = uuid4().hex[:12]
        staged_host = self.host_rpc_dir / "transfer" / f"dl-{token}"
        staged_container = f"{self.container_rpc_dir}/transfer/dl-{token}"
        try:
            response = await self._call(
                {"op": "copy_out", "src": str(source_path), "dst": staged_container},
                wait_timeout_sec=300.0,
            )
            if not response.get("ok"):
                raise RuntimeError(f"Remote download_file failed: {response.get('error')}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(shutil.copy2, staged_host, dst)
        finally:
            staged_host.unlink(missing_ok=True)

    async def download_dir(
        self,
        source_dir: str,
        target_dir: Path | str,
        *,
        exclude: Sequence[str] = (),
    ) -> None:
        dst = Path(target_dir)
        token = uuid4().hex[:12]
        staged_host = self.host_rpc_dir / "transfer" / f"dldir-{token}"
        staged_container = f"{self.container_rpc_dir}/transfer/dldir-{token}"
        try:
            response = await self._call(
                {
                    "op": "copy_out",
                    "src": str(source_dir),
                    "dst": staged_container,
                    "exclude": list(exclude),
                },
                wait_timeout_sec=600.0,
            )
            if not response.get("ok"):
                raise RuntimeError(f"Remote download_dir failed: {response.get('error')}")
            dst.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(
                shutil.copytree, staged_host, dst, symlinks=True, dirs_exist_ok=True
            )
        finally:
            await asyncio.to_thread(shutil.rmtree, staged_host, True)

    def request_shutdown(self) -> None:
        """Signal the remote worker to terminate child process groups and exit cleanly."""
        try:
            (self.host_rpc_dir / "shutdown").touch()
        except OSError:
            pass


def _host_matches_allowlist_rule(host: str, allowed_hosts: Sequence[str]) -> bool:
    """Match a hostname or IPv4 address against Harbor `NetworkPolicy.allowed_hosts`."""
    candidate = host.strip().lower().rstrip(".")
    if not candidate:
        return False
    candidate_ip = None
    try:
        candidate_ip = ipaddress.ip_address(candidate)
    except ValueError:
        pass
    for raw_entry in allowed_hosts:
        entry = str(raw_entry).strip().lower().rstrip(".")
        if not entry:
            continue
        if "/" in entry and candidate_ip is not None:
            try:
                if candidate_ip in ipaddress.ip_network(entry, strict=False):
                    return True
            except ValueError:
                pass
            continue
        if entry.startswith("*."):
            suffix = entry[1:]
            if candidate.endswith(suffix) and len(candidate) > len(suffix):
                return True
            continue
        if candidate == entry:
            return True
    return False


def _is_loopback_target(host: str) -> bool:
    lowered = host.strip().lower().rstrip(".")
    if lowered in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(lowered).is_loopback
    except ValueError:
        return False


class HostEgressRelay:
    """Host-side HTTP/CONNECT TCP relay over shared storage for air-gapped remote pods.

    Enforces live `NetworkPolicy` (`public`, `allowlist`, `no-network`) strictly on the trusted
    host process so untrusted containers inside isolated compute VLANs or `unshare -rn` can reach
    only policy-approved endpoints (such as model APIs) without VPNs or container privileges.
    """

    def __init__(
        self,
        host_rpc_dir: Path,
        *,
        network_mode: str = "public",
        allowed_hosts: Sequence[str] = (),
    ) -> None:
        self.egress_dir = Path(host_rpc_dir).resolve() / "egress"
        self.open_dir = self.egress_dir / "open"
        self.conns_dir = self.egress_dir / "conns"
        self._lock = threading.Lock()
        self._network_mode = str(network_mode or "public")
        self._allowed_hosts = tuple(str(h) for h in allowed_hosts)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_sockets: set[socket.socket] = set()

    def set_policy(self, network_mode: str, allowed_hosts: Sequence[str] = ()) -> None:
        """Update the enforced egress policy dynamically in memory."""
        with self._lock:
            self._network_mode = str(network_mode or "public")
            self._allowed_hosts = tuple(str(h) for h in allowed_hosts)

    def _check_policy(self, host: str) -> tuple[bool, str]:
        with self._lock:
            mode = self._network_mode
            allowed = self._allowed_hosts
        if mode == "no-network":
            return False, "Blocked by network egress policy (no-network)"
        if _is_loopback_target(host) and not _host_matches_allowlist_rule(host, allowed):
            return False, "Refusing loopback egress from remote container"
        if mode == "allowlist" and not _host_matches_allowlist_rule(host, allowed):
            return False, f"Host {host!r} blocked by network egress allowlist"
        return True, ""

    def start(self) -> None:
        if self._thread is not None:
            return
        for directory in (self.egress_dir, self.open_dir, self.conns_dir):
            directory.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(directory, 0o777)
            except OSError:
                pass
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._accept_loop,
            name="hb-host-egress-relay",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            sockets = list(self._active_sockets)
        for sock in sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _write_meta(self, conn_dir: Path, payload: dict[str, Any]) -> None:
        tmp = conn_dir / ".meta.json.tmp"
        dst = conn_dir / "meta.json"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.chmod(tmp, 0o666)
        os.replace(tmp, dst)

    def _write_s2c_chunk(self, s2c_dir: Path, seq: int, payload: bytes) -> None:
        tmp = s2c_dir / f".{seq:08d}.tmp"
        dst = s2c_dir / f"{seq:08d}.bin"
        tmp.write_bytes(payload)
        os.chmod(tmp, 0o666)
        os.replace(tmp, dst)

    def _touch_s2c_eof(self, s2c_dir: Path) -> None:
        tmp = s2c_dir / ".eof.tmp"
        dst = s2c_dir / "eof"
        tmp.write_bytes(b"")
        os.chmod(tmp, 0o666)
        os.replace(tmp, dst)

    def _handle_connection(self, req: dict[str, Any]) -> None:
        conn_id = str(req.get("id") or "")
        host = str(req.get("host") or "").strip()
        port = int(req.get("port") or 0)
        initial = base64.b64decode(str(req.get("initial_b64") or ""))
        conn_dir = self.conns_dir / conn_id
        c2s_dir = conn_dir / "c2s"
        s2c_dir = conn_dir / "s2c"
        if not conn_dir.is_dir():
            return

        allowed, reason = self._check_policy(host)
        if not allowed:
            self._write_meta(conn_dir, {"ok": False, "status": 403, "error": reason})
            return

        try:
            upstream = socket.create_connection((host, port), timeout=30.0)
        except OSError as exc:
            self._write_meta(conn_dir, {"ok": False, "status": 502, "error": str(exc)})
            return

        with self._lock:
            self._active_sockets.add(upstream)
        try:
            self._write_meta(conn_dir, {"ok": True})
            if initial:
                upstream.sendall(initial)

            closed_marker = conn_dir / "closed"
            c2s_eof = c2s_dir / "eof"

            def _pump_c2s() -> None:
                seq = 1
                try:
                    while not self._stop.is_set() and not closed_marker.is_file():
                        chunk_path = c2s_dir / f"{seq:08d}.bin"
                        if chunk_path.is_file():
                            try:
                                data = chunk_path.read_bytes()
                            except OSError:
                                time.sleep(0.01)
                                continue
                            if data:
                                upstream.sendall(data)
                            seq += 1
                            continue
                        if c2s_eof.is_file():
                            try:
                                upstream.shutdown(socket.SHUT_WR)
                            except OSError:
                                pass
                            break
                        time.sleep(0.01)
                except OSError:
                    pass

            c2s_thread = threading.Thread(target=_pump_c2s, daemon=True)
            c2s_thread.start()

            upstream.settimeout(1.0)
            s2c_seq = 1
            try:
                while not self._stop.is_set() and not closed_marker.is_file():
                    try:
                        data = upstream.recv(65536)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not data:
                        break
                    self._write_s2c_chunk(s2c_dir, s2c_seq, data)
                    s2c_seq += 1
            finally:
                try:
                    self._touch_s2c_eof(s2c_dir)
                except OSError:
                    pass
                c2s_thread.join(timeout=2.0)
        finally:
            with self._lock:
                self._active_sockets.discard(upstream)
            try:
                upstream.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        seen: set[str] = set()
        while not self._stop.is_set():
            try:
                entries = sorted(self.open_dir.glob("*.json"))
            except OSError:
                entries = []
            for entry in entries:
                if entry.name in seen:
                    continue
                seen.add(entry.name)
                try:
                    req = json.loads(entry.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                threading.Thread(
                    target=self._handle_connection,
                    args=(req,),
                    daemon=True,
                ).start()
            self._stop.wait(0.015)
