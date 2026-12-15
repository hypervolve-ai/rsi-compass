"""Docker website ownership, resource, reset and preparation contracts."""

import json
from types import SimpleNamespace

from harbor.models.task.task import Task
import pytest

from tasks.dualbrain_harness_task_n import docker_sites as sites
from tasks.dualbrain_harness_task_n import run

CATALOG = json.loads((sites.ROOT / "environment/site-images.json").read_text())


def response(value=None, rc=0, error=""):
    return SimpleNamespace(
        returncode=rc, stdout=json.dumps(value) if value is not None else "", stderr=error
    )


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(sites, "docker", lambda *a, **k: response(rc=1, error="No such object"))
    instance = sites.SiteManager(tmp_path / "trial", "research", CATALOG)
    yield instance
    instance.close()


@pytest.mark.parametrize(
    "payload",
    [
        {"action": "reset", "instance": 30, "sites": ["reddit"]},
        {"action": "reset", "instance": True, "sites": ["reddit"]},
        {"action": "reset", "instance": 0, "sites": ["other"]},
        {"action": "reset", "instance": 0, "sites": ["reddit", "reddit"]},
        {"action": "reset", "instance": 0, "sites": []},
        {"action": "reset", "instance": 0, "sites": ["reddit"], "image": "untrusted"},
        {"action": "exec", "instance": 0, "sites": ["reddit"]},
    ],
)
def test_task_cannot_escape_site_or_instance_allowlist(manager, monkeypatch, payload):
    monkeypatch.setattr(manager, "reset", lambda *a: pytest.fail("Invalid request reached Docker"))
    with pytest.raises(ValueError):
        manager.dispatch(payload)


def test_namespaces_and_phase_allowlists_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(sites, "docker", lambda *a, **kw: response(rc=1, error="No such object"))
    managers = [
        sites.SiteManager(tmp_path / name, phase, CATALOG)
        for name, phase in [("a", "research"), ("a", "test"), ("b", "research")]
    ]
    try:
        assert len({m.namespace for m in managers}) == 3
        assert managers[0].allowed == (0, 1, 2, 3)
        assert managers[1].allowed == (30, 31, 32, 33)
        assert len({m.name("shopping_admin", 0) for m in managers}) == 3
    finally:
        for m in managers:
            m.close()


def test_reset_recreates_only_owned_containers_with_pinned_images(manager, monkeypatch):
    manager.main, manager.network = "main-id", "exclusive-network"
    containers = {}
    calls = []
    monkeypatch.setattr(sites, "available_bytes", lambda *a: 100 * 1024**3)
    monkeypatch.setattr(manager, "wait_http", lambda *a, **k: "200")

    def docker(*args, **kwargs):
        calls.append(args)
        if args[0] == "inspect":
            if args[1] not in containers:
                return response(rc=1, error="No such object")
            return response([containers[args[1]]])
        if args[0] == "run":
            name = args[args.index("--name") + 1]
            containers[name] = {
                "Id": "created-" + str(len(calls)),
                "Config": {"Labels": {sites.LABEL: manager.namespace}},
            }
            return SimpleNamespace(returncode=0, stdout=containers[name]["Id"], stderr="")
        if args[0] == "rm":
            for name, row in list(containers.items()):
                if row["Id"] == args[-1]:
                    del containers[name]
        return response()

    monkeypatch.setattr(sites, "docker", docker)
    manager.dispatch({"action": "reset", "instance": 0, "sites": ["shopping_admin"]})
    first = containers[manager.name("shopping_admin", 0)]["Id"]
    manager.dispatch({"action": "reset", "instance": 1, "sites": ["shopping_admin"]})
    other = containers[manager.name("shopping_admin", 1)]["Id"]
    manager.dispatch({"action": "reset", "instance": 0, "sites": ["shopping_admin"]})
    assert containers[manager.name("shopping_admin", 0)]["Id"] != first
    assert containers[manager.name("shopping_admin", 1)]["Id"] == other
    assert ("rm", "-f", first) in calls and ("rm", "-f", other) not in calls
    for command in (c for c in calls if c[0] == "run"):
        assert command[-1] == CATALOG["sites"]["shopping_admin"]["image_id"]
        assert command[command.index("--network") + 1] == "exclusive-network"
        assert command[command.index("--memory") + 1] == "4096m"
        assert "-p" not in command and "--privileged" not in command and "--mount" not in command
    assert (
        "exec",
        manager.name("shopping_admin", 0),
        "env-ctrl",
        "init",
        "--base-url",
        "http://localhost:7780",
    ) in calls


def test_cleanup_refuses_foreign_labels_and_propagates_deletion_failure(manager, monkeypatch):
    target = manager.name("reddit", 0)
    calls = []

    def foreign(*args, **kw):
        calls.append(args)
        if args == ("inspect", target):
            return response([{"Id": "foreign", "Config": {"Labels": {sites.LABEL: "another-run"}}}])
        return response(rc=1, error="No such object")

    monkeypatch.setattr(sites, "docker", foreign)
    with pytest.raises(RuntimeError, match="cleanup failed"):
        manager.cleanup()
    assert not any(c[0] == "rm" for c in calls)
    monkeypatch.setattr(sites, "docker", lambda *a, **kw: response(rc=1, error="No such object"))


def test_low_daemon_disk_fails_before_importing_any_image(tmp_path, monkeypatch):
    catalog = {**CATALOG, "sites": {"shopping_admin": CATALOG["sites"]["shopping_admin"]}}
    (tmp_path / catalog["sites"]["shopping_admin"]["archive"]).write_bytes(b"archive")
    monkeypatch.setattr(sites, "docker", lambda *a, **kw: response(rc=1, error="No such image"))
    monkeypatch.setattr(sites, "available_bytes", lambda container: 1 * 1024**3)
    monkeypatch.setattr(
        sites.subprocess, "run", lambda *a, **kw: pytest.fail("Image import ran despite low disk")
    )
    with pytest.raises(RuntimeError, match="Docker data disk has 1.0 GiB"):
        sites.ensure_images(tmp_path, catalog, tmp_path / "load.log", "actual-daemon-container")


def test_published_docker_instruction_preserves_source_and_model_contract():
    text = Task(sites.ROOT).instruction
    assert text == (sites.ROOT / "instruction.md").read_text()
    assert "export WA_SITES_MODE=docker" in text
    assert "sites_up.sh" in text and "sites_down.sh" in text
    assert "sites_up_gateway.sh" not in text
    assert "glm-5.3-flash" in text and "$0.43" in text and "1200-second" in text
    assert '"effort": "high"' in text and "/ 1.1" in text and "/app/output/validation" in text
    assert "Raw objective scores must pass" in text
    assert not run.build_config({"name": "nop"})["environment"]["env"]


def test_external_state_is_fresh_from_pinned_image_and_mounted_only_at_fixed_paths(
    manager, monkeypatch, tmp_path
):
    manager.storage_root = tmp_path / "owned-state"
    manager.storage_root.mkdir()
    monkeypatch.setattr(
        sites.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 1024**3)
    )
    calls = []
    monkeypatch.setattr(
        manager,
        "_state_command",
        lambda site, instance, command: calls.append((site, instance, command)),
    )
    mounts = manager.prepare_state("reddit", 0)
    assert calls == [
        (
            "reddit",
            0,
            "cp -a /var /cua-state/var && cp -a /usr/local/pgsql/data /cua-state/pgsql-data",
        )
    ]
    assert mounts == [
        "--mount",
        f"type=bind,src={manager.storage_root}/reddit-0/var,dst=/var",
        "--mount",
        f"type=bind,src={manager.storage_root}/reddit-0/pgsql-data,dst=/usr/local/pgsql/data",
    ]
    with pytest.raises(FileExistsError):
        manager.prepare_state("reddit", 0)
    assert len(calls) == 1  # Never silently reuse a previous task's database.


def test_external_state_cleanup_preserves_unrelated_host_data(manager, monkeypatch, tmp_path):
    import shutil

    manager.storage_root = tmp_path / "owned-state"
    manager.storage_root.mkdir()
    owned = manager.storage_root / "shopping-0"
    (owned / "var").mkdir(parents=True)
    (owned / "var/modified-database").write_text("changed")
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("keep")

    def cleanup(site, instance, command):
        assert command == "rm -rf /cua-state/var /cua-state/pgsql-data /cua-state/elastic-data"
        shutil.rmtree(owned / "var")

    monkeypatch.setattr(manager, "_state_command", cleanup)
    manager.remove("shopping", 0)
    assert not owned.exists()
    assert unrelated.read_text() == "keep"


@pytest.mark.parametrize("site", ["shopping", "shopping_admin"])
def test_external_state_includes_search_index_disk_for_watermarks(
    manager, monkeypatch, tmp_path, site
):
    manager.storage_root = tmp_path / "owned-state"
    manager.storage_root.mkdir()
    monkeypatch.setattr(
        sites.shutil, "disk_usage", lambda path: SimpleNamespace(free=100 * 1024**3)
    )
    calls = []
    monkeypatch.setattr(manager, "_state_command", lambda *args: calls.append(args))
    mounts = manager.prepare_state(site, 0)
    assert "cp -a /usr/share/java/elasticsearch/data /cua-state/elastic-data" in calls[0][-1]
    assert (
        f"type=bind,src={manager.storage_root}/{site}-0/elastic-data,dst=/usr/share/java/elasticsearch/data"
        in mounts
    )
