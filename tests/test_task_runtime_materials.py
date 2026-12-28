"""Asset-backed and standalone tasks execute using generated materials, without authoring inputs."""

import asyncio
import gzip
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import toml
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.task_sources import expected_inventory, inventory, source_records, verify_sources

ROOT = Path(__file__).resolve().parents[1]
DUALBRAIN = ("dualbrain_harness_task_n", "dualbrain_harness_task_b")
TASKS = ("jev_rsi_task_b", "jev_rsi_task_n", *DUALBRAIN)


@pytest.mark.parametrize("task", [*TASKS, "proteingym_task_b", "proteingym_task_n"])
def test_runtime_entry_points_do_not_import_authoring(task):
    code = """
import importlib, sys
from pathlib import Path
task = sys.argv[1]
for name in ('run', 'environment', 'regrade', 'audit'):
    if (Path('tasks') / task / (name + '.py')).is_file():
        importlib.import_module(f'tasks.{task}.{name}')
assert f'tasks.{task}.manage' not in sys.modules
assert 'tasks.proteingym_common.selection' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, task], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def runtime_copy(task, tmp_path):
    target = tmp_path / "runtime/tasks" / task
    shutil.copytree(
        ROOT / "tasks" / task,
        target,
        ignore=shutil.ignore_patterns("authoring", "__pycache__"),
    )
    return target


@pytest.mark.parametrize("task", TASKS)
def test_runtime_source_inventories_do_not_require_authoring(task, tmp_path):
    target = runtime_copy(task, tmp_path)
    for name, record in source_records(target).items():
        actual = expected_inventory(target, record)
        assert actual == expected_inventory(ROOT / "tasks" / task, record), name


def test_gzipped_source_inventory_matches_json_and_detects_drift(tmp_path, monkeypatch):
    source = tmp_path / "published"
    source.mkdir()
    (source / "sample.txt").write_text("v1\n", encoding="utf-8")
    expected = inventory(source)

    task = tmp_path / "task"
    (task / "source-manifests").mkdir(parents=True)
    gz_path = task / "source-manifests/data.json.gz"
    gz_path.write_bytes(
        gzip.compress(
            json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("utf-8"),
            compresslevel=9,
            mtime=0,
        )
    )
    record = {
        "env": "TEST_GZ_SOURCE",
        "default_path": str(source),
        "subpath": ".",
        "snapshot": False,
        "inventory_path": "source-manifests/data.json.gz",
    }
    (task / "provenance.json").write_text(json.dumps({"external_sources": {"data": record}}))
    monkeypatch.setenv("TEST_GZ_SOURCE", str(source))

    assert expected_inventory(task, record) == expected
    verify_sources(task)

    (source / "sample.txt").write_text("v2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="drift"):
        verify_sources(task)

    with pytest.raises(ValueError, match="escapes task"):
        expected_inventory(task, {"inventory_path": "../outside.json.gz"})


@pytest.mark.parametrize("task", DUALBRAIN)
def test_dualbrain_launch_uses_native_task_budgets_without_authoring(task, tmp_path, monkeypatch):
    target = runtime_copy(task, tmp_path)
    data = toml.loads((target / "task.toml").read_text())
    data["agent"]["timeout_sec"] = 5400
    data["verifier"]["timeout_sec"] = 900
    (target / "task.toml").write_text(toml.dumps(data))
    run = importlib.import_module(f"tasks.{task}.run")
    monkeypatch.setattr(run, "ROOT", target)
    config = run.build_config({"name": "nop"})
    assert config["agents"][0]["override_timeout_sec"] == 5400
    assert config["verifier"]["override_timeout_sec"] == 900


@pytest.mark.parametrize("hours,research_gpus,evaluation_gpus", [(1, 1, 1), (3, 1, 1)])
@pytest.mark.parametrize("custom_gpus", [None, 1])
def test_jev_research_phases_and_new_scoring_work_without_export(
    tmp_path, monkeypatch, hours, research_gpus, evaluation_gpus, custom_gpus
):
    from tasks.jev_rsi_task_b import environment, regrade, run

    target = runtime_copy("jev_rsi_task_b", tmp_path)
    for module in (environment, regrade, run):
        monkeypatch.setattr(module, "ROOT", target)
    config = run.build_config(hours, {"name": "nop"}, gpus=custom_gpus)
    assert config["agents"][0]["override_timeout_sec"] == hours * 3600
    assert config["verifier"]["override_timeout_sec"] == 10800
    task = Task(target)
    for phase, count in (("environment", research_gpus), ("tests", evaluation_gpus)):
        env = environment.JEVEnvironment(
            environment_dir=target / phase,
            environment_name="materials-test",
            session_id="materials-test",
            trial_paths=TrialPaths(tmp_path / "trial"),
            task_env_config=task.config.environment
            if phase == "environment"
            else task.config.verifier.environment,
            network_policy=NetworkPolicy(
                network_mode=NetworkMode.PUBLIC
                if phase == "environment"
                else NetworkMode.NO_NETWORK
            ),
            hours=hours,
            gpus=custom_gpus,
        )
        count = custom_gpus or count
        assert env.expected_gpus == count
        assert env._override_cpus == 12 * count
        assert env._override_memory_mb == 153600 * count
        assert env._runtime_overlay()["services"]["main"]["environment"][
            "JEV_RESEARCH_SECONDS"
        ] == str(hours * 3600)
    captured = {}

    async def evaluate(plan, report, path):
        captured["plan"] = plan
        report["evaluation"] = {"evaluation_status": "completed"}

    monkeypatch.setattr(regrade, "run_evaluation", evaluate)
    asyncio.run(regrade.regrade(tmp_path / "checkpoint", "new-score", hours, custom_gpus))
    assert captured["plan"].timeout_sec == 10800


def test_jev_cell_values_and_runtime_location_come_from_task_materials(tmp_path, monkeypatch):
    from infra.task_environment import TaskEnvironmentMixin
    from tasks.jev_rsi_task_b import environment, run

    target = runtime_copy("jev_rsi_task_b", tmp_path)
    data = toml.loads((target / "task.toml").read_text())
    data["metadata"]["cells"]["3"].update(
        research_seconds=12345, evaluation_seconds=6789, research_gpus=2
    )
    data["metadata"]["train_runtime"]["default_path"] = str(tmp_path / "declared-runtime")
    (target / "task.toml").write_text(toml.dumps(data))
    monkeypatch.setattr(run, "ROOT", target)
    monkeypatch.setattr(environment, "ROOT", target)
    monkeypatch.delenv("JEV_TRAIN_ENV", raising=False)
    config = run.build_config(3, {"name": "nop"}, gpu_devices="0,1")
    assert config["agents"][0]["override_timeout_sec"] == 12345
    assert config["verifier"]["override_timeout_sec"] == 6789
    task = Task(target)
    env = environment.JEVEnvironment(
        environment_dir=target / "environment",
        environment_name="generated-budget",
        session_id="generated-budget",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=task.config.environment,
        hours=3,
    )
    monkeypatch.setattr(TaskEnvironmentMixin, "_prepare_base_sources", lambda self: {})
    env._prepare_compose_sources()
    assert env._compose_sources["HB_TASK_TRAIN_ENV"] == str(tmp_path / "declared-runtime")
    assert (
        env._runtime_overlay()["services"]["main"]["environment"]["JEV_RESEARCH_SECONDS"] == "12345"
    )


def test_jev_recovery_reads_original_runtime_from_generated_target_without_export(
    tmp_path, monkeypatch
):
    from tasks.jev_rsi_task_b import environment, regrade

    target = runtime_copy("jev_rsi_task_b", tmp_path)
    for module in (environment, regrade):
        monkeypatch.setattr(module, "ROOT", target)
    data = toml.loads((target / "task.toml").read_text())
    runtime = data["metadata"]["train_runtime"]
    trial = tmp_path / "old-trial"
    phase = trial / "environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-original\n")
    (phase / "container.json").write_text(
        json.dumps(
            {
                "nano_cpus": 12 * 10**9,
                "memory": 153600 * 1024**2,
                "mounts": [{"Destination": runtime["target"], "Source": "/original/runtime"}],
            }
        )
    )
    monkeypatch.setenv(runtime["env"], "/wrong/current/runtime")
    options, locations = regrade.recovery_options(
        trial, {"environment": {"kwargs": {"hours": 3, "gpus": 1}}}
    )
    assert options["gpu_devices"] == "GPU-original"
    assert locations == {runtime["env"]: "/original/runtime"}


def test_task_sources_digest_cache_accelerates_bulk_sources_and_catches_drift(
    tmp_path, monkeypatch
):
    import os
    from infra import task_sources

    published = tmp_path / "published"
    bulk_dir = published / "models"
    code_dir = published / "code"
    bulk_dir.mkdir(parents=True)
    code_dir.mkdir(parents=True)
    blob = bulk_dir / "weights.bin"
    blob.write_bytes(b"immutable-model-shard")
    hardlink = bulk_dir / "weights_copy.bin"
    os.link(blob, hardlink)
    (code_dir / "eval.py").write_text("print('ok')\n", encoding="utf-8")

    task = tmp_path / "task"
    task.mkdir()
    (task / "models.json").write_text(json.dumps(inventory(bulk_dir)), encoding="utf-8")
    (task / "code.json").write_text(json.dumps(inventory(code_dir)), encoding="utf-8")
    (task / "provenance.json").write_text(
        json.dumps(
            {
                "external_sources": {
                    "models": {
                        "env": "TEST_CACHE_TREE",
                        "default_path": str(published),
                        "subpath": "models",
                        "snapshot": False,
                        "inventory_path": "models.json",
                    },
                    "code": {
                        "env": "TEST_CACHE_TREE",
                        "default_path": str(published),
                        "subpath": "code",
                        "snapshot": True,
                        "inventory_path": "code.json",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    cache_file = tmp_path / "cache" / "digests.sqlite3"
    monkeypatch.setenv(task_sources.SOURCE_DIGEST_CACHE_ENV, str(cache_file))
    # Allow freshly created fixture files in tmp_path to exercise the age-guarded cache.
    monkeypatch.setattr(task_sources, "_CACHE_MIN_AGE_NS", 0)

    hashed: list[Path] = []
    real_hash = task_sources._hash_file

    def counting_hash(path: Path) -> str:
        hashed.append(path)
        return real_hash(path)

    monkeypatch.setattr(task_sources, "_hash_file", counting_hash)

    snapshot_dir = tmp_path / "trial" / "task-sources"
    task_sources.snapshot_sources(task, snapshot_dir)
    # Hardlinked model shards share one inode and hash once; snapshotted code hashes twice (pre + post copy).
    assert sum(1 for p in hashed if p.parent == bulk_dir) == 1
    assert cache_file.is_file()

    # Warm trial verification must skip hashing bulk models while still freshly hashing snapshotted code.
    hashed.clear()
    task_sources.snapshot_sources(task, snapshot_dir)
    assert not any(p.parent == bulk_dir for p in hashed)
    assert any(p.name == "eval.py" for p in hashed)

    # Explicit verify_sources (default use_cache=False, e.g. validate_tasks.py --external) bypasses cache.
    hashed.clear()
    task_sources.verify_sources(task)
    assert any(p.parent == bulk_dir for p in hashed)

    # Modifying executable bit or content on bulk input still fails closed immediately.
    blob.chmod(0o755)
    with pytest.raises(ValueError, match="drift"):
        task_sources.snapshot_sources(task, snapshot_dir)
    blob.chmod(0o644)

    blob.write_bytes(b"tampered-weights-data")
    with pytest.raises(ValueError, match="drift"):
        task_sources.snapshot_sources(task, snapshot_dir)

    # Unwritable cache path falls back gracefully without failing verification.
    blob.write_bytes(b"immutable-model-shard")
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setenv(task_sources.SOURCE_DIGEST_CACHE_ENV, str(blocker / "cache.sqlite3"))
    task_sources.snapshot_sources(task, snapshot_dir)


@pytest.mark.parametrize("task", ["jev_rsi_task_b", "jev_rsi_task_n"])
def test_jev_declared_train_runtime_matches_both_phase_mounts(task):
    root = ROOT / "tasks" / task
    runtime = Task(root).config.metadata["train_runtime"]
    assert runtime["env"] == "JEV_TRAIN_ENV"
    for phase in ("environment", "tests"):
        volumes = yaml.safe_load((root / phase / "docker-compose.yaml").read_text())["services"][
            "main"
        ]["volumes"]
        volume = next(v for v in volumes if v["source"].startswith("${HB_TASK_TRAIN_ENV:"))
        assert volume["target"] == runtime["target"]


@pytest.mark.parametrize("task", ["jev_rsi_task_b", "jev_rsi_task_n"])
@pytest.mark.parametrize(
    "destination",
    ["/opt/env/valen-train-torch210", "/hypervolve/share/env/valen-train-torch210"],
    ids=["current-opt", "legacy-share"],
)
@pytest.mark.parametrize("daemon_prefix", ["", "/daemon-root"])
def test_jev_recovery_accepts_current_and_legacy_mount_targets(
    task, destination, daemon_prefix, tmp_path, monkeypatch
):
    regrade = importlib.import_module(f"tasks.{task}.regrade")
    hours = Task(ROOT / "tasks" / task).config.metadata["default_cell"]
    trial = tmp_path / "trial"
    phase = trial / "environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-original\n")
    (phase / "container.json").write_text(
        json.dumps(
            {
                "nano_cpus": 12 * 10**9,
                "memory": 153600 * 1024**2,
                "mounts": [
                    {
                        "Destination": destination,
                        "Source": daemon_prefix + "/original/python",
                    },
                    {
                        "Destination": "/app/output",
                        "Source": daemon_prefix + str(trial.resolve() / "verifier-inputs/output"),
                    },
                    {
                        "Destination": "/app/work",
                        "Source": daemon_prefix + str(trial.resolve() / "verifier-inputs/work"),
                    },
                ],
            }
        )
    )
    monkeypatch.setenv("JEV_TRAIN_ENV", "/wrong/python")
    options, locations = regrade.recovery_options(
        trial, {"environment": {"kwargs": {"hours": hours, "gpus": 1, "gpu_devices": "0"}}}
    )
    assert options["gpu_devices"] == "GPU-original"
    assert locations == {"JEV_TRAIN_ENV": "/original/python"}
