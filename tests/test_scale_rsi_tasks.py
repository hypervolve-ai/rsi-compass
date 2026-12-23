"""Contract, isolation, asset, launcher, and cluster-routing tests for Scale RSI Bench tasks."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
from pathlib import Path

from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
import pytest

from infra.cluster_environment import ClusterSandboxEnvironment
from infra.sandbox_bootstrap import parse_dockerfile_bootstrap
from infra.task_environment import (
    COMPOSED_ENVIRONMENT_IMPORT_PATH,
    TaskEnvironmentMixin,
    compose_task_environment,
)
from tasks.scale_rsi_common import assets as asset_tools
from tasks.scale_rsi_common import paths as asset_paths
from tasks.scale_rsi_common.spec import SPECS, UPSTREAM_COMMIT

ROOT = Path(__file__).resolve().parents[1]
SCALE_RSI_TASKS = sorted(SPECS)


def _create_fake_prepared_assets(spec, dest_root: Path) -> Path:
    dest_root.mkdir(parents=True, exist_ok=True)
    research = asset_paths.research_dir(dest_root)
    hidden = asset_paths.hidden_dir(dest_root)
    research.mkdir(parents=True, exist_ok=True)
    hidden.mkdir(parents=True, exist_ok=True)
    (research / "timer.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (hidden / "test.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    if spec.has_shared_models:
        model_dir = asset_paths.models_dir(dest_root) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text("{}\n", encoding="utf-8")
    if spec.has_py_overlay:
        site_dir = asset_paths.pyoverlay_dir(dest_root) / "site-packages"
        site_dir.mkdir(parents=True, exist_ok=True)
        (site_dir / "marker.py").write_text("OK = True\n", encoding="utf-8")
    inv = asset_tools._build_inventory(spec, dest_root)
    asset_paths.inventory_path(dest_root).write_text(
        json.dumps(inv, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return dest_root


def test_ten_unique_domains_covered_with_pinned_upstream():
    assert len(SPECS) == 10
    categories = [spec.category for spec in SPECS.values()]
    assert len(set(categories)) == 10
    assert set(categories) == {
        "Alignment",
        "Applied",
        "Architecture",
        "Data",
        "Evals",
        "Harness Optimization",
        "Infra & Systems",
        "Multimodal",
        "Post-training",
        "Pre-training",
    }
    for task_name, spec in SPECS.items():
        task_dir = ROOT / "tasks" / task_name
        assert not hasattr(spec, "uses_prebuilt_research_workspace")
        assert (task_dir / "task.toml").is_file()
        assert (task_dir / "instruction.md").is_file()
        assert (task_dir / "UPSTREAM_LICENSE.txt").is_file()
        assert (task_dir / "solution/solve.sh").is_file()
        assert (task_dir / "prepare_assets.py").is_file()
        prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
        assert prov["upstream"]["commit"] == UPSTREAM_COMMIT
        assert prov["upstream"]["category"] == spec.category


@pytest.mark.parametrize("task_name", SCALE_RSI_TASKS)
def test_dockerfile_bootstrap_and_harbor_metadata(task_name):
    spec = SPECS[task_name]
    task_dir = ROOT / "tasks" / task_name
    task = Task(task_dir)
    assert task.config.agent.timeout_sec == spec.research_timeout_sec
    assert task.config.verifier.timeout_sec == spec.verifier_timeout_sec
    assert task.config.environment.gpus == spec.gpus_research
    assert task.config.verifier.environment is not None
    assert task.config.verifier.environment.gpus == spec.gpus_verifier
    assert task.config.artifacts == ["/workspace/submission"]

    boot = parse_dockerfile_bootstrap(task_dir / "environment")
    assert boot.base_image == spec.base_image
    assert boot.workdir == "/workspace"
    assert boot.entrypoint == ("/opt/entrypoint.sh",)
    assert boot.entrypoint_is_daemon is False
    targets = {item.target for item in boot.copies}
    assert {
        "/opt/entrypoint.sh",
        "/opt/scale_rsi_bootstrap.py",
        "/opt/scale-rsi-bootstrap.json",
        "/opt/finish_research.py",
    }.issubset(targets)


@pytest.mark.parametrize("task_name", SCALE_RSI_TASKS)
def test_phase_mount_isolation_and_cluster_driver_routing(task_name, tmp_path):
    spec = SPECS[task_name]
    assets_root = _create_fake_prepared_assets(spec, tmp_path / "assets" / task_name)
    task_dir = ROOT / "tasks" / task_name
    task = Task(task_dir)
    env_mod = importlib.import_module(f"tasks.{task_name}.environment")
    composed_cls = compose_task_environment(env_mod.ScaleRsiTaskMixin, ClusterSandboxEnvironment)

    # Research phase: sees research/ + submission, NEVER hidden/.
    research_env = composed_cls(
        environment_dir=task_dir / "environment",
        environment_name="test-research",
        session_id="test-research",
        trial_paths=TrialPaths(tmp_path / "trial-r"),
        task_env_config=task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        assets=assets_root,
    )
    research_spec = research_env._prepare_phase_runtime()
    assert "HB_TASK_SOURCE_RESEARCH" in research_spec.source_vars
    assert "HB_TASK_SOURCE_HIDDEN" not in research_spec.source_vars
    assert "HB_TASK_SUBMISSION_DIR" in research_spec.source_vars
    assert ("HB_TASK_SOURCE_MODELS" in research_spec.source_vars) is spec.has_shared_models
    assert ("HB_TASK_SOURCE_PYOVERLAY" in research_spec.source_vars) is spec.has_py_overlay
    expected_r_driver = "gpu-proxy" if spec.gpus_research > 0 else "gateway"
    assert research_env._select_driver(research_spec) == expected_r_driver

    # Verifier phase: sees hidden/ + sanitized submission, NEVER research/.
    verifier_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="test-verifier",
        session_id="test-verifier",
        trial_paths=TrialPaths(tmp_path / "trial-v"),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        assets=assets_root,
    )
    verifier_spec = verifier_env._prepare_phase_runtime()
    assert "HB_TASK_SOURCE_HIDDEN" in verifier_spec.source_vars
    assert "HB_TASK_SOURCE_RESEARCH" not in verifier_spec.source_vars
    assert "/workspace/submission" in verifier_env._artifact_inputs
    expected_v_driver = "gpu-proxy" if spec.gpus_verifier > 0 else "gateway"
    assert verifier_env._select_driver(verifier_spec) == expected_v_driver


def test_custom_artifact_mount_targets_sanitized_handoff(tmp_path):
    class DummyBackend:
        HOST_ARTIFACT_MOUNTS = True

        def __init__(self, *, environment_dir, trial_paths, **_kwargs):
            self.environment_dir = Path(environment_dir)
            self.trial_paths = trial_paths
            self.network_policy = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)

        async def empty_dirs(self, dirs, *, chmod=True):
            return None

        async def upload_dir(self, source_dir, target_dir):
            return None

    class SubmissionEnv(TaskEnvironmentMixin, DummyBackend):
        USES_EXTERNAL_TASK_SOURCES = False
        ARTIFACT_MOUNT_TARGETS = (("submission", "/workspace/submission"),)

    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()
    env = SubmissionEnv(environment_dir=tmp_path / "tests", trial_paths=TrialPaths(trial_dir))
    storage = env._prepare_trial_storage()
    assert set(storage) == {"submission"}
    assert env._artifact_inputs == {
        "/workspace/submission": (trial_dir / "verifier-inputs/submission").resolve()
    }

    # Harbor sanitized staging layout: <trial>/.verifier-artifacts-xxx/0/submission
    staged = trial_dir / ".verifier-artifacts-abc/0/submission"
    staged.mkdir(parents=True)
    (staged / "solution.py").write_text("print('ok')\n", encoding="utf-8")

    asyncio.run(env.empty_dirs(["/workspace/submission"]))
    asyncio.run(env.upload_dir(staged, "/workspace/submission"))
    assert (trial_dir / "verifier-inputs/submission/solution.py").read_text() == "print('ok')\n"

    # Re-uploading to a fixed submission target must fail closed.
    with pytest.raises(ValueError, match="already fixed"):
        asyncio.run(env.upload_dir(staged, "/workspace/submission"))


def test_prepared_assets_verification_detects_tampering(tmp_path):
    spec = SPECS["scale_rsi_online_feature_scheduling"]
    root = _create_fake_prepared_assets(spec, tmp_path / "ofs")
    asset_tools.verify_prepared_assets(spec, root)

    # Tampering with a hidden file must be caught.
    (asset_paths.hidden_dir(root) / "test.sh").write_text("#!/bin/sh\necho tampered\n")
    with pytest.raises(ValueError, match="Prepared asset modified"):
        asset_tools.verify_prepared_assets(spec, root)


def test_cpu_task_rejects_gpu_devices_in_launcher():
    run_mod = importlib.import_module("tasks.scale_rsi_online_feature_scheduling.run")
    with pytest.raises(ValueError, match="CPU-only"):
        run_mod.build_config({}, {"name": "nop"}, gpu_devices="0")


def test_gpu_task_launcher_forwards_cluster_backend_and_gpu_devices():
    run_mod = importlib.import_module("tasks.scale_rsi_moe_router_design.run")
    cfg = run_mod.build_config(
        {},
        {"name": "nop"},
        gpu_devices="0",
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        env_kwargs={"cluster_config": "/tmp/cluster.yaml"},
    )
    assert cfg["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    kwargs = cfg["environment"]["kwargs"]
    assert kwargs["backend_base"] == "infra.cluster_environment:ClusterSandboxEnvironment"
    assert kwargs["task_mixin"] == "tasks.scale_rsi_moe_router_design.environment:ScaleRsiTaskMixin"
    assert kwargs["gpu_devices"] == "0"
    assert kwargs["cluster_config"] == "/tmp/cluster.yaml"
    assert kwargs["ttl_seconds"] == 18000


def test_long_budget_task_auto_sizes_cluster_ttl():
    run_mod = importlib.import_module("tasks.scale_rsi_policy_aware_trajectory_curation.run")
    cfg = run_mod.build_config(
        {},
        {"name": "nop"},
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        env_kwargs={"cluster_config": "/tmp/cluster.yaml"},
    )
    assert cfg["environment"]["kwargs"]["ttl_seconds"] == 39600
    explicit = run_mod.build_config(
        {},
        {"name": "nop"},
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        env_kwargs={"cluster_config": "/tmp/cluster.yaml", "ttl_seconds": 7200},
    )
    assert explicit["environment"]["kwargs"]["ttl_seconds"] == 7200


def test_prepare_assets_from_local_checkout_online_feature_scheduling(tmp_path):
    spec = SPECS["scale_rsi_online_feature_scheduling"]
    checkout = tmp_path / "upstream"
    task_root = checkout / spec.upstream_subdir
    (task_root / "environment/workspace/repo/apxinfer").mkdir(parents=True)
    (task_root / "environment/workspace/repo/apxinfer/scheduler.py").write_text("X = 1\n")
    (task_root / "environment/workspace/timer.sh").write_text("#!/bin/sh\n")
    (task_root / "environment/baseline").mkdir(parents=True)
    (task_root / "environment/baseline/baseline.sh").write_text("#!/bin/sh\n")
    (task_root / "environment/validation").mkdir(parents=True)
    (task_root / "environment/validation/val.sh").write_text("#!/bin/sh\n")
    (task_root / "tests/data").mkdir(parents=True)
    (task_root / "tests/test.sh").write_text("#!/bin/sh\n")
    (task_root / "tests/data/secret.csv").write_text("a,b\n1,2\n")

    # Build valid upstream checksums.sha256
    lines = []
    for path in sorted(task_root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {path.relative_to(task_root).as_posix()}")
    (task_root / "checksums.sha256").write_text("\n".join(lines) + "\n")

    dest = asset_tools.prepare_task_assets(
        spec,
        dest_root=tmp_path / "prepared",
        upstream_checkout=checkout,
    )
    asset_tools.verify_prepared_assets(spec, dest)
    assert (dest / "research/validation/pristine/apxinfer/scheduler.py").is_file()
    assert not (dest / "research/data/secret.csv").exists()
    assert (dest / "hidden/data/secret.csv").is_file()


def test_declarative_bootstrap_templates_and_json_stay_in_sync():
    """All 10 task wrappers and bootstrap.json manifests must match shared templates byte-for-
    byte."""
    from tasks.scale_rsi_common import bootstrap as bs

    templates = bs.CONTAINER_TEMPLATES_DIR
    bootstrap_py = (templates / "scale_rsi_bootstrap.py").read_text(encoding="utf-8")
    entrypoint_sh = (templates / "entrypoint.sh").read_text(encoding="utf-8")
    # Neither entrypoint.sh nor scale_rsi_bootstrap.py may hardcode per-task slug branching.
    for spec in SPECS.values():
        assert spec.upstream_slug not in bootstrap_py
        assert spec.upstream_slug not in entrypoint_sh
    assert "case " not in entrypoint_sh

    expected_shared = {
        "environment/entrypoint.sh": (templates / "entrypoint.sh").read_bytes(),
        "environment/scale_rsi_bootstrap.py": (templates / "scale_rsi_bootstrap.py").read_bytes(),
        "environment/finish_research.py": (templates / "finish_research.py").read_bytes(),
        "tests/test.sh": (templates / "test_wrapper.sh").read_bytes(),
        "tests/grade.py": (templates / "grade.py").read_bytes(),
    }
    for task_name, spec in SPECS.items():
        task_dir = ROOT / "tasks" / task_name
        assert (task_dir / "environment/Dockerfile").read_text(encoding="utf-8") == (
            bs.render_dockerfile(spec)
        )
        assert (task_dir / "environment/bootstrap.json").read_text(encoding="utf-8") == (
            bs.render_bootstrap_json(spec)
        )
        for rel, content in expected_shared.items():
            assert (task_dir / rel).read_bytes() == content, f"Drifted wrapper: {task_name}/{rel}"


def test_declarative_bootstrap_copy_tree_handles_nested_symlinks_and_excludes(tmp_path):
    """Generic _copy_tree supports nested symlink_children and exclude_children without task
    code."""
    import importlib.util

    script_path = ROOT / "tasks/scale_rsi_common/container/scale_rsi_bootstrap.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_bootstrap_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = tmp_path / "src"
    (src / "data").mkdir(parents=True)
    (src / "data/train.bin").write_bytes(b"big-train")
    (src / "data/val.bin").write_bytes(b"small-val")
    (src / "test.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    (src / "score.py").write_text("SCORE = 1\n", encoding="utf-8")

    dst = tmp_path / "dst"
    mod._copy_tree(
        src,
        dst,
        symlink_children={"data/train.bin"},
        exclude_children={"test.sh"},
        clean_dst=True,
        optional=False,
    )
    assert (dst / "score.py").is_file() and not (dst / "score.py").is_symlink()
    assert not (dst / "test.sh").exists()
    assert (dst / "data/train.bin").is_symlink()
    assert (dst / "data/train.bin").resolve() == (src / "data/train.bin").resolve()
    assert (dst / "data/val.bin").is_file() and not (dst / "data/val.bin").is_symlink()


@pytest.mark.parametrize(
    ("reward_json", "exit_code", "expected_status"),
    [
        ('{"reward": 0.75, "invalid": 0}\n', 0, "completed"),
        ('{"reward": 0.0, "invalid": 1}\n', 0, "invalid_submission"),
        ('{"reward": 0.0, "infrastructure_error": 1}\n', 0, "infrastructure_error"),
        (None, 1, "infrastructure_error"),
    ],
)
def test_explicit_grade_py_wrapper_executes_upstream_and_writes_status(
    tmp_path, monkeypatch, reward_json, exit_code, expected_status
):
    """tests/grade.py runs staged upstream_test.sh verbatim and records status.json separately."""
    import importlib.util
    import shlex

    grade_path = ROOT / "tasks/scale_rsi_common/container/grade.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_grade_mod", grade_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sub_dir = tmp_path / "submission"
    sub_dir.mkdir()
    (sub_dir / "solution.py").write_text("print('hi')\n", encoding="utf-8")
    out_dir = tmp_path / "verifier"
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    upstream = tests_dir / "upstream_test.sh"
    if reward_json is not None:
        upstream.write_text(
            f"#!/usr/bin/env bash\nprintf '%s' {shlex.quote(reward_json)} > {shlex.quote(str(out_dir / 'reward.json'))}\nexit {exit_code}\n",
            encoding="utf-8",
        )
    else:
        upstream.write_text(f"#!/usr/bin/env bash\nexit {exit_code}\n", encoding="utf-8")
    upstream.chmod(0o755)

    monkeypatch.setattr(mod, "SUBMISSION_ROOT", sub_dir)
    monkeypatch.setattr(mod, "VERIFIER_OUT", out_dir)
    monkeypatch.setenv("SCALE_RSI_TESTS_DIR", str(tests_dir))
    monkeypatch.delenv("SCALE_RSI_UPSTREAM_TEST", raising=False)

    rc = mod.main()
    assert rc == exit_code
    if reward_json is not None:
        # Must not modify upstream's reward.json bytes.
        assert (out_dir / "reward.json").read_text(encoding="utf-8") == reward_json
    status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status["evaluation_status"] == expected_status
    assert status["upstream_exit_code"] == exit_code
    assert status["has_reward_json"] is (reward_json is not None)
    assert status["submission_files"] == 1
    assert "solution.py" in status["submission_sha256"]


def test_cli_preparation_hash_helpers_work_without_py311_file_digest(tmp_path):
    """Container CLI hash probe must work on Python 3.10 containers lacking hashlib.file_digest."""
    import hashlib as _hashlib

    from infra.cli_preparation import REMOTE_HASH_HELPERS

    assert "file_digest" not in REMOTE_HASH_HELPERS
    ns: dict = {}
    exec(REMOTE_HASH_HELPERS, ns)
    sample = tmp_path / "payload.bin"
    sample.write_bytes(b"scale-rsi-bench-py310-compat")
    assert ns["file_hash"](sample) == _hashlib.sha256(sample.read_bytes()).hexdigest()


def test_model_snapshot_complete_handles_custom_safetensors_and_shards(tmp_path):
    """Snapshot completeness must accept named safetensors (e.g. sae.safetensors) and reject partial
    downloads."""
    from tasks.scale_rsi_common.assets import _model_snapshot_complete

    sae_dir = tmp_path / "sae-layer18-65k"
    sae_dir.mkdir()
    (sae_dir / "config.json").write_text('{"d_in": 4096}\n', encoding="utf-8")
    (sae_dir / "sae.safetensors").write_bytes(b"weights")
    assert _model_snapshot_complete(sae_dir)

    (sae_dir / ".cache").mkdir()
    assert not _model_snapshot_complete(sae_dir)

    sharded = tmp_path / "sharded"
    sharded.mkdir()
    (sharded / "config.json").write_text("{}\n", encoding="utf-8")
    (sharded / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "w0": "model-00001-of-00002.safetensors",
                    "w1": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (sharded / "model-00001-of-00002.safetensors").write_bytes(b"part1")
    assert not _model_snapshot_complete(sharded)
    (sharded / "model-00002-of-00002.safetensors").write_bytes(b"part2")
    assert _model_snapshot_complete(sharded)

    empty_weights = tmp_path / "empty"
    empty_weights.mkdir()
    (empty_weights / "config.json").write_text("{}\n", encoding="utf-8")
    (empty_weights / "sae.safetensors").write_bytes(b"")
    assert not _model_snapshot_complete(empty_weights)
