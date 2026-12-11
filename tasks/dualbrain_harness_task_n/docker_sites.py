"""Host-owned Docker website lifecycle; the task gets a narrow Unix socket API."""

import fcntl
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import socketserver
import subprocess
import tarfile
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
LABEL = "hypervolve.cua.namespace"


def docker(*args, timeout=180, check=True):
    result = subprocess.run(
        ["docker", *map(str, args)], capture_output=True, text=True, timeout=timeout
    )
    if check and result.returncode:
        raise RuntimeError(f"Docker {args[0]} failed: {result.stderr[-1500:]}")
    return result


def available_bytes(container):
    # A remote/proxied daemon may use a different disk from the calling shell.
    result = docker("exec", container, "df", "-B1", "--output=avail", "/")
    return int(result.stdout.strip().splitlines()[-1])


def ensure_images(directory, catalog, log, storage_container, *, reserve_bytes=12 * 1024**3):
    """Image IDs pin the config and rootfs diff IDs; Docker verifies imported layers."""
    log.parent.mkdir(parents=True, exist_ok=True)
    missing = [
        row
        for row in catalog["sites"].values()
        if docker("image", "inspect", row["image_id"], check=False).returncode
    ]
    # Allow archive expansion and the source reset margin before importing any
    # image. This is a preparation estimate, not a storage quota for all trials.
    required = (
        sum((directory / row["archive"]).stat().st_size * 2 for row in missing) + reserve_bytes
    )
    available = available_bytes(storage_container)
    if available < required:
        raise RuntimeError(
            f"Docker data disk has {available / 1024**3:.1f} GiB free; "
            f"preparation requires at least {required / 1024**3:.1f} GiB. "
            "No unrelated images or containers were removed."
        )
    with log.open("a") as output:
        for site, item in catalog["sites"].items():
            if docker("image", "inspect", item["image_id"], check=False).returncode:
                archive = directory / item["archive"]
                with tarfile.open(archive, "r:") as tar:
                    manifest = json.load(tar.extractfile("manifest.json"))
                    if len(manifest) != 1:
                        raise ValueError("Expected one website image per archive")
                    config = tar.extractfile(manifest[0]["Config"]).read()
                    if "sha256:" + hashlib.sha256(config).hexdigest() != item["image_id"]:
                        raise ValueError(f"Website image identity changed: {site}")
                result = subprocess.run(
                    ["docker", "load", "-i", str(archive)],
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                )
                if result.returncode:
                    raise RuntimeError(f"Cannot load {site}; see {log}")
            actual = json.loads(docker("image", "inspect", item["image_id"]).stdout)[0]
            if actual["Id"] != item["image_id"]:
                raise ValueError("Docker image identity differs from the task lock")


class SiteManager:
    def __init__(self, trial, phase, catalog):
        self.namespace = (
            "cua-" + hashlib.sha256(str(trial.resolve()).encode()).hexdigest()[:12] + "-" + phase
        )
        self.allowed = (0, 1, 2, 3) if phase == "research" else (30, 31, 32, 33)
        self.catalog = catalog
        self.minimum_free_bytes = 12 * 1024**3
        # Optional host-owned state copies for daemons with small data disks.
        # Only the fixed website paths below can be mounted, never caller input.
        self.storage_root = None
        self.main = self.network = None
        self.directory = trial / "environment" / phase
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.closing = threading.Event()
        self.socket_dir = tempfile.TemporaryDirectory(prefix="cua-sites-")
        self.socket = Path(self.socket_dir.name) / "control.sock"
        manager = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(900)
                try:
                    line = self.rfile.readline(4097)
                    if len(line) > 4096:
                        raise ValueError("Request too large")
                    result = {"ok": True, "result": manager.dispatch(json.loads(line))}
                except Exception as exc:
                    result = {"ok": False, "error": str(exc)}
                    manager.record("request_failed", error=str(exc))
                try:
                    self.wfile.write(json.dumps(result).encode() + b"\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True

        self.server = Server(str(self.socket), Handler)
        os.chmod(self.socket, 0o666)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def configure(self, main):
        info = json.loads(docker("inspect", main).stdout)[0]
        networks = list(info["NetworkSettings"]["Networks"])
        if len(networks) != 1 or networks[0] in ("host", "bridge", "none"):
            raise ValueError("Websites require the exclusive task Compose network")
        self.main, self.network = info["Id"], networks[0]
        self.record(
            "configured",
            image_ids={site: row["image_id"] for site, row in self.catalog["sites"].items()},
            main=self.main,
            network=self.network,
            allowed=self.allowed,
            cpus=self.catalog["cpus_per_container"],
            memory_mb=self.catalog["memory_mb_per_container"],
            minimum_free_bytes=self.minimum_free_bytes,
            storage_root=str(self.storage_root) if self.storage_root else None,
        )

    def record(self, action, **values):
        with (self.directory / "docker-sites.jsonl").open("a") as output:
            output.write(
                json.dumps(
                    {"time": time.time(), "action": action, "namespace": self.namespace, **values}
                )
                + "\n"
            )

    def name(self, site, instance):
        return f"{self.namespace}-{site}-{instance}"

    def remove(self, site, instance):
        name = self.name(site, instance)
        if self.storage_root:
            self._remove_container(name + "-state")
        removed = self._remove_container(name)
        if removed:
            self.record("removed", site=site, instance=instance, container=removed)
        if self.storage_root:
            directory = self.storage_root / f"{site}-{instance}"
            if directory.exists():
                self._state_command(
                    site,
                    instance,
                    "rm -rf /cua-state/var /cua-state/pgsql-data /cua-state/elastic-data",
                )
                directory.rmdir()

    def _remove_container(self, name):
        result = docker("inspect", name, check=False)
        if result.returncode:
            if "No such object" in result.stderr or "No such container" in result.stderr:
                return
            raise RuntimeError("Cannot determine whether owned website exists")
        item = json.loads(result.stdout)[0]
        if (item["Config"].get("Labels") or {}).get(LABEL) != self.namespace:
            raise ValueError("Refusing to delete a website with a different owner")
        docker("rm", "-f", item["Id"])
        return item["Id"]

    def _state_command(self, site, instance, command):
        directory = self.storage_root / f"{site}-{instance}"
        return docker(
            "run",
            "--rm",
            "--name",
            self.name(site, instance) + "-state",
            "--label",
            LABEL + "=" + self.namespace,
            "--network",
            "none",
            "--read-only",
            "--cpus",
            self.catalog["cpus_per_container"],
            "--memory",
            str(self.catalog["memory_mb_per_container"]) + "m",
            "--mount",
            f"type=bind,src={directory},dst=/cua-state",
            "--entrypoint",
            "/bin/sh",
            self.catalog["sites"][site]["image_id"],
            "-ec",
            command,
            timeout=900,
        )

    def prepare_state(self, site, instance):
        if not self.storage_root:
            return []
        if shutil.disk_usage(self.storage_root).free < 64 * 1024**3:
            raise RuntimeError(
                "Website state filesystem needs at least 64 GiB free before a fresh copy"
            )
        directory = self.storage_root / f"{site}-{instance}"
        directory.mkdir(mode=0o700, exist_ok=False)
        paths = [("var", "/var")]
        if site == "reddit":
            paths.append(("pgsql-data", "/usr/local/pgsql/data"))
        if site in ("shopping", "shopping_admin"):
            paths.append(("elastic-data", "/usr/share/java/elasticsearch/data"))
        started = time.monotonic()
        self._state_command(
            site,
            instance,
            " && ".join(f"cp -a {source} /cua-state/{name}" for name, source in paths),
        )
        self.stopped()
        self.record(
            "state_seeded",
            site=site,
            instance=instance,
            paths=dict(paths),
            image_id=self.catalog["sites"][site]["image_id"],
            seconds=time.monotonic() - started,
        )
        return [
            arg
            for name, target in paths
            for arg in ("--mount", f"type=bind,src={directory / name},dst={target}")
        ]

    def stopped(self):
        if self.closing.is_set():
            raise RuntimeError("Website manager is shutting down")

    def wait_http(self, url, *, ready):
        deadline = time.monotonic() + (450 if ready else 360)
        while time.monotonic() < deadline:
            self.stopped()
            response = docker(
                "exec",
                self.main,
                "curl",
                "--noproxy",
                "*",
                "-s",
                "-o",
                "/dev/null",
                "-w",
                "%{http_code}",
                "-m",
                "5",
                url,
                timeout=15,
                check=False,
            )
            code = response.stdout.strip()
            if response.returncode == 0 and (
                code.startswith(("2", "3")) if ready else code != "000"
            ):
                return code
            self.closing.wait(2)
        raise TimeoutError("Website readiness timed out: " + url)

    def reset(self, instance, sites):
        if not self.main:
            raise RuntimeError("Task container has not been bound to the site manager")
        # Keep the source's global serial-reset behavior and disk margin. The
        # lock is host-owned and shared only among this user's CUA runs.
        lock_path = Path(tempfile.gettempdir()) / f"cua-docker-reset-{os.getuid()}.lock"
        with self.lock, lock_path.open("a") as lock:
            while True:
                self.stopped()
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    self.closing.wait(0.2)
            for site in sites:
                self.stopped()
                if available_bytes(self.main) < self.minimum_free_bytes:
                    raise RuntimeError(
                        f"Website reset needs at least {self.minimum_free_bytes / 1024**3:g} GiB free on the Docker data disk"
                    )
                self.remove(site, instance)
                item = self.catalog["sites"][site]
                name = self.name(site, instance)
                mounts = self.prepare_state(site, instance)
                self.stopped()
                created = docker(
                    "run",
                    "-d",
                    "--name",
                    name,
                    "--network",
                    self.network,
                    "--label",
                    LABEL + "=" + self.namespace,
                    "--label",
                    "hypervolve.cua.instance=" + str(instance),
                    "--cpus",
                    self.catalog["cpus_per_container"],
                    "--memory",
                    str(self.catalog["memory_mb_per_container"]) + "m",
                    "--shm-size",
                    "64m",
                    *mounts,
                    item["image_id"],
                ).stdout.strip()
                self.record(
                    "created",
                    site=site,
                    instance=instance,
                    container=created,
                    image_id=item["image_id"],
                )
                url = f"http://localhost:{item['base_port'] + 100 * instance}"
                self.wait_http(url, ready=False)
                self.stopped()
                docker("exec", name, "env-ctrl", "init", "--base-url", url, timeout=180)
                code = self.wait_http(url, ready=True)
                self.record("ready", site=site, instance=instance, url=url, http_status=code)
        return {"instance": instance, "sites": sites}

    def dispatch(self, request):
        if not isinstance(request, dict) or set(request) - {"action", "instance", "sites"}:
            raise ValueError("Unsupported site request")
        action = request.get("action")
        if action in ("ready", "status"):
            return {
                "backend": "docker",
                "namespace": self.namespace,
                "allowed": self.allowed,
                "configured": bool(self.main),
                "images": self.catalog["sites"],
            }
        if action == "cleanup":
            self.closing.set()
            self.cleanup()
            return {"cleaned": True}
        instance = request.get("instance")
        sites = request.get("sites")
        if (
            type(instance) is not int
            or instance not in self.allowed
            or not isinstance(sites, list)
            or not sites
            or any(type(site) is not str for site in sites)
            or len(set(sites)) != len(sites)
            or not set(sites) <= set(self.catalog["sites"])
        ):
            raise ValueError("Request is outside this phase instance/site allowlist")
        if action == "reset":
            return self.reset(instance, sites)
        if action == "down":
            with self.lock:
                for site in sites:
                    self.remove(site, instance)
            return {"removed": sites, "instance": instance}
        raise ValueError("Unsupported site action")

    def cleanup(self, *, interrupt=False):
        if interrupt:
            self.closing.set()
        failures = []
        # A critical-disk stop must be able to terminate a website whose init
        # process is still writing while reset() holds the normal lifecycle lock.
        with nullcontext() if interrupt else self.lock:
            for instance in self.allowed:
                for site in self.catalog["sites"]:
                    try:
                        self.remove(site, instance)
                    except Exception as exc:
                        failures.append(str(exc))
        if failures:
            self.record("cleanup_failed", errors=failures)
            raise RuntimeError("Owned Docker site cleanup failed; see docker-sites.jsonl")
        self.record("cleaned")

    def close(self):
        self.closing.set()
        try:
            self.cleanup()
        finally:
            self.server.shutdown()
            self.server.server_close()
            self.socket_dir.cleanup()
            if self.storage_root:
                self.storage_root.rmdir()
