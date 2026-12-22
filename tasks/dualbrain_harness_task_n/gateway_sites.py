"""Host-owned WebArena website lifecycle backed by remote sandbox-gateway pods.

Provides the same narrow `dispatch(action, instance, sites)` contract as `docker_sites.SiteManager`,
using a shared-filesystem atomic mailbox under `/run/cua-sites` instead of a Unix socket and
launching isolated WebArena pods via `EnvGatewayProvisioner`. The research container never holds
gateway credentials and can only operate on its phase-allowed instances (`0..3` or `30..33`).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from infra.cluster_environment import ClusterProfile, EnvGatewayProvisioner, _http_json

SITE_ENTRYPOINTS = (
    ("/custom-entrypoint.sh", "/custom-entrypoint.sh supervisord -n -j /supervisord.pid"),
    ("/docker-entrypoint.sh", "/docker-entrypoint.sh supervisord -n -j /supervisord.pid"),
    ("/assets/wrapper", "/assets/wrapper"),
)
SITE_TIMEOUT_SEC = {
    "shopping": 600,
    "shopping_admin": 600,
    "reddit": 600,
    "gitlab": 1500,
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


class GatewaySiteManager:
    """Host-owned WebArena site manager using remote sandbox-gateway pods."""

    def __init__(
        self,
        trial: Path,
        phase: str,
        catalog: dict[str, Any],
        *,
        profile: ClusterProfile,
        site_tags: dict[str, str] | None = None,
        ttl_seconds: int = 18000,
        keepalive_interval_sec: float = 45.0,
    ) -> None:
        self.namespace = (
            "cua-"
            + hashlib.sha256(str(Path(trial).resolve()).encode()).hexdigest()[:12]
            + "-"
            + phase
        )
        self.allowed: tuple[int, ...] = (0, 1, 2, 3) if phase == "research" else (30, 31, 32, 33)
        self.catalog = catalog
        self.profile = profile
        self.provisioner = EnvGatewayProvisioner(profile.gateway)
        self.site_tags = dict(site_tags or {})
        self.ttl_seconds = int(ttl_seconds)
        self.keepalive_interval_sec = float(keepalive_interval_sec)

        self.directory = Path(trial).resolve() / "environment" / phase
        self.directory.mkdir(parents=True, exist_ok=True)
        self.control_dir = self.directory / "site-control"
        self.req_dir = self.control_dir / "req"
        self.res_dir = self.control_dir / "res"
        self.targets_path = self.control_dir / "targets.json"
        for path in (self.control_dir, self.req_dir, self.res_dir):
            path.mkdir(parents=True, exist_ok=True)
            os.chmod(path, 0o777)
        _atomic_write_json(self.targets_path, {})

        self.lock = threading.RLock()
        self.closing = threading.Event()
        self._stop_server = threading.Event()
        # (site, instance) -> {"env_id", "url", "ip", "port", "local_port"}
        self._pods: dict[tuple[str, int], dict[str, Any]] = {}
        self._seen_reqs: set[str] = set()
        self._thread = threading.Thread(target=self._serve_mailbox, daemon=True)
        self._thread.start()
        self._keepalive_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
        self._keepalive_thread.start()

    @property
    def control_path(self) -> Path:
        return self.control_dir

    def record(self, action: str, **values: Any) -> None:
        with (self.directory / "gateway-sites.jsonl").open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(
                    {"time": time.time(), "action": action, "namespace": self.namespace, **values}
                )
                + "\n"
            )

    def _resolve_site_tag(self, site: str) -> str:
        if site in self.site_tags:
            return self.site_tags[site]
        return self.profile.resolve_gateway_tag(
            task_name=f"webarena-verified-{site}",
            base_image=f"webarena-verified-{site}",
        )

    def _write_targets(self) -> None:
        mapping = {
            str(entry["local_port"]): [entry["ip"], int(entry["port"])]
            for entry in self._pods.values()
            if entry.get("ip")
        }
        _atomic_write_json(self.targets_path, mapping)

    def _exec_pod(self, env_url: str, command: str, *, timeout: int = 120) -> dict[str, Any]:
        _, data = _http_json(
            "POST",
            f"{env_url.rstrip('/')}/exec",
            key=self.provisioner.config.api_key,
            body={"command": command, "cwd": "/", "timeout_sec": int(timeout)},
            timeout_sec=float(timeout) + 60.0,
            use_proxy=self.provisioner.config.use_proxy,
        )
        return data

    def _wait_ready(self, env_id: str, *, deadline: float) -> dict[str, Any]:
        while time.monotonic() < deadline:
            if self.closing.is_set():
                raise RuntimeError("Site manager is closing")
            _, polled = _http_json(
                "GET",
                f"{self.provisioner.config.url}/envs/{env_id}",
                key=self.provisioner.config.api_key,
                timeout_sec=30.0,
                use_proxy=self.provisioner.config.use_proxy,
            )
            info = polled.get("env") if isinstance(polled.get("env"), dict) else polled
            status = str(info.get("status") or "")
            if status == "ready":
                return info
            if status in ("error", "deleted", "deleting"):
                raise RuntimeError(f"Site pod {env_id} entered {status}: {info.get('message')}")
            time.sleep(2.0)
        raise TimeoutError(f"Site pod {env_id} did not become ready in time")

    def _wait_serving(self, env_url: str, site: str, port: int, *, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self.closing.is_set():
                raise RuntimeError("Site manager is closing")
            probe = self._exec_pod(
                env_url,
                f"curl -s -o /dev/null -m 5 -w '%{{http_code}}' http://127.0.0.1:{port}/",
                timeout=30,
            )
            if str(probe.get("stdout") or "").strip()[:1] in ("2", "3"):
                return
            time.sleep(5.0)
        tail = self._exec_pod(env_url, "tail -20 /tmp/site.log 2>/dev/null || true", timeout=30)
        raise RuntimeError(
            f"{site}: nothing served on port {port} in time: {str(tail.get('stdout') or '')[-400:]}"
        )

    def _start_site_services(
        self, env_url: str, site: str, port: int, local_port: int, *, deadline: float
    ) -> str:
        probe = " ".join(
            f"test -x {path} && echo {path} && exit 0;" for path, _ in SITE_ENTRYPOINTS
        )
        found = str(
            self._exec_pod(env_url, f"{probe} echo none", timeout=30).get("stdout") or ""
        ).strip()
        command = dict(SITE_ENTRYPOINTS).get(found)
        if command is None:
            raise RuntimeError(
                f"{site}: none of {[p for p, _ in SITE_ENTRYPOINTS]} exists in site image"
            )
        started = self._exec_pod(
            env_url,
            f"nohup {command} >/tmp/site.log 2>&1 </dev/null & sleep 2; echo started",
            timeout=60,
        )
        if int(started.get("return_code", 1)) != 0:
            raise RuntimeError(f"{site}: site entrypoint failed to start: {started}")
        self._wait_serving(env_url, site, port, deadline=deadline)
        identity = self._exec_pod(env_url, "hostname -i", timeout=30)
        pod_ip = str(identity.get("stdout") or "").strip().split()[0]
        base_url = f"http://localhost:{local_port}"
        init = self._exec_pod(
            env_url,
            f"env-ctrl init --base-url {base_url} 2>&1 | tail -5",
            timeout=900,
        )
        if int(init.get("return_code", 1)) != 0 and "[OK]" not in str(init.get("stdout") or ""):
            raise RuntimeError(f"{site}: env-ctrl init failed: {init}")
        self._wait_serving(env_url, site, port, deadline=deadline)
        return pod_ip

    def _delete_pod(self, site: str, instance: int) -> None:
        entry = self._pods.pop((site, instance), None)
        if entry is None:
            return
        self.provisioner.delete(str(entry["env_id"]))
        self.record("removed", site=site, instance=instance, env_id=entry["env_id"])
        self._write_targets()

    def reset(self, instance: int, sites: list[str]) -> dict[str, Any]:
        if instance not in self.allowed:
            raise ValueError(f"Instance {instance} is not allowed in this phase")
        unknown = [site for site in sites if site not in self.catalog["sites"]]
        if unknown:
            raise ValueError(f"Unknown website(s): {', '.join(unknown)}")
        with self.lock:
            if self.closing.is_set():
                raise RuntimeError("Site manager is closing")
            started_info: dict[str, Any] = {}
            for site in sites:
                self._delete_pod(site, instance)
                item = self.catalog["sites"][site]
                port = int(item["port"])
                local_port = int(item["base_port"]) + 100 * int(instance)
                tag = self._resolve_site_tag(site)
                deadline = time.monotonic() + float(SITE_TIMEOUT_SEC.get(site, 600))
                payload: dict[str, Any] = {
                    "image_tag": tag,
                    "ttl_seconds": self.ttl_seconds,
                    "network_mode": "allow_all",
                }
                if self.provisioner.config.cluster_name:
                    payload["cluster_name"] = self.provisioner.config.cluster_name
                _, created = _http_json(
                    "POST",
                    f"{self.provisioner.config.url}/envs",
                    key=self.provisioner.config.api_key,
                    body=payload,
                    timeout_sec=120.0,
                    use_proxy=self.provisioner.config.use_proxy,
                )
                env = created.get("env") if isinstance(created.get("env"), dict) else created
                env_id = str(env.get("env_id") or "")
                if not env_id:
                    raise RuntimeError(f"{site}: gateway created no pod: {created}")
                self._pods[(site, instance)] = {
                    "env_id": env_id,
                    "url": str(env.get("url") or "").rstrip("/"),
                    "ip": None,
                    "port": port,
                    "local_port": local_port,
                }
                self.record("creating", site=site, instance=instance, env_id=env_id, tag=tag)
                try:
                    ready = self._wait_ready(env_id, deadline=deadline)
                    env_url = str(ready["url"]).rstrip("/")
                    pod_ip = self._start_site_services(
                        env_url, site, port, local_port, deadline=deadline
                    )
                except BaseException:
                    self._delete_pod(site, instance)
                    raise
                self._pods[(site, instance)]["url"] = env_url
                self._pods[(site, instance)]["ip"] = pod_ip
                self._write_targets()
                self.record(
                    "started",
                    site=site,
                    instance=instance,
                    env_id=env_id,
                    pod_ip=pod_ip,
                    local_port=local_port,
                )
                started_info[site] = {
                    "env_id": env_id,
                    "url": f"http://localhost:{local_port}",
                    "pod_ip": pod_ip,
                    "port": port,
                }
            return {"instance": instance, "sites": started_info, "backend": "gateway"}

    def down(self, instance: int, sites: list[str] | None = None) -> dict[str, Any]:
        if instance not in self.allowed:
            raise ValueError(f"Instance {instance} is not allowed in this phase")
        target_sites = list(sites) if sites else list(self.catalog["sites"])
        with self.lock:
            for site in target_sites:
                self._delete_pod(site, instance)
        return {"instance": instance, "removed": target_sites, "backend": "gateway"}

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "backend": "gateway",
                "namespace": self.namespace,
                "allowed": list(self.allowed),
                "active": {
                    f"{site}-{instance}": {
                        "env_id": entry["env_id"],
                        "ip": entry["ip"],
                        "local_port": entry["local_port"],
                    }
                    for (site, instance), entry in sorted(self._pods.items())
                },
            }

    def cleanup(self, *, interrupt: bool = False) -> dict[str, Any]:
        del interrupt
        errors: list[str] = []
        with self.lock:
            for site, instance in list(self._pods):
                try:
                    self._delete_pod(site, instance)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{site}-{instance}: {exc}")
        if errors:
            self.record("cleanup_errors", errors=errors)
            raise RuntimeError("Owned gateway site cleanup failed; see gateway-sites.jsonl")
        return {"backend": "gateway", "cleaned": True}

    def dispatch(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = payload.get("action")
        if action == "ready":
            return {"ready": True, "backend": "gateway", "allowed": list(self.allowed)}
        if action == "status":
            return self.status()
        if action == "cleanup":
            return self.cleanup()
        if action == "reset":
            return self.reset(int(payload["instance"]), list(payload["sites"]))
        if action == "down":
            return self.down(int(payload["instance"]), payload.get("sites"))
        raise ValueError(f"Unsupported site action: {action!r}")

    def _handle_req(self, req_path: Path) -> None:
        try:
            req = json.loads(req_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return
        req_id = str(req.get("id") or req_path.stem)
        try:
            result = {"ok": True, "result": self.dispatch(req["payload"])}
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": str(exc)}
            self.record("request_failed", error=str(exc))
        _atomic_write_json(self.res_dir / f"{req_id}.json", result)

    def _serve_mailbox(self) -> None:
        while not self._stop_server.is_set():
            try:
                entries = sorted(self.req_dir.glob("*.json"))
            except OSError:
                entries = []
            for entry in entries:
                if entry.name in self._seen_reqs:
                    continue
                self._seen_reqs.add(entry.name)
                threading.Thread(target=self._handle_req, args=(entry,), daemon=True).start()
            self._stop_server.wait(0.05)

    def _keepalive_loop(self) -> None:
        """Keep Knative site pods warm when traffic bypasses Ingress directly to pod IPs."""
        interval = max(5.0, self.keepalive_interval_sec)
        while not self._stop_server.wait(interval):
            with self.lock:
                urls = [str(entry["url"]) for entry in self._pods.values() if entry.get("url")]
            for url in urls:
                if self._stop_server.is_set():
                    return
                try:
                    _http_json(
                        "GET",
                        f"{url.rstrip('/')}/health",
                        key=self.provisioner.config.api_key,
                        timeout_sec=10.0,
                        use_proxy=self.provisioner.config.use_proxy,
                    )
                except RuntimeError:
                    pass

    def close(self) -> None:
        self.closing.set()
        self._stop_server.set()
        self._thread.join(timeout=5.0)
        self._keepalive_thread.join(timeout=5.0)
        self.cleanup()
