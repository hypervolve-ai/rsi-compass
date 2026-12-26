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
from tasks.scale_rsi_bench.common import assets as asset_tools
from tasks.scale_rsi_bench.common import paths as asset_paths
from tasks.scale_rsi_bench.common.spec import SPECS, UPSTREAM_COMMIT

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


def test_all_forty_eight_formal_tasks_and_ten_domains_covered_with_pinned_upstream():
    assert len(SPECS) == 48
    categories = [spec.category for spec in SPECS.values()]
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
        task_dir = spec.root
        assert task_dir == ROOT / "tasks/scale_rsi_bench" / spec.package_dir_name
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
    task_dir = spec.root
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
    task_dir = spec.root
    task = Task(task_dir)
    env_mod = importlib.import_module(f"{spec.python_package}.environment")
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
    run_mod = importlib.import_module("tasks.scale_rsi_bench.online_feature_scheduling.run")
    with pytest.raises(ValueError, match="CPU-only"):
        run_mod.build_config({}, {"name": "nop"}, gpu_devices="0")


def test_gpu_task_launcher_forwards_cluster_backend_and_gpu_devices():
    run_mod = importlib.import_module("tasks.scale_rsi_bench.moe_router_design.run")
    cfg = run_mod.build_config(
        {},
        {"name": "nop"},
        gpu_devices="0",
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
        env_kwargs={"cluster_config": "/tmp/cluster.yaml"},
    )
    assert cfg["jobs_dir"] == "jobs/scale_rsi_moe_router_design"
    assert cfg["tasks"] == [{"path": "tasks/scale_rsi_bench/moe_router_design"}]
    assert cfg["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    kwargs = cfg["environment"]["kwargs"]
    assert kwargs["backend_base"] == "infra.cluster_environment:ClusterSandboxEnvironment"
    assert (
        kwargs["task_mixin"]
        == "tasks.scale_rsi_bench.moe_router_design.environment:ScaleRsiTaskMixin"
    )
    assert kwargs["gpu_devices"] == "0"
    assert kwargs["cluster_config"] == "/tmp/cluster.yaml"
    assert kwargs["ttl_seconds"] == 18000


def test_long_budget_task_auto_sizes_cluster_ttl():
    run_mod = importlib.import_module("tasks.scale_rsi_bench.policy_aware_trajectory_curation.run")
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
    from tasks.scale_rsi_bench.common import bootstrap as bs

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
        task_dir = spec.root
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

    script_path = ROOT / "tasks/scale_rsi_bench/common/container/scale_rsi_bootstrap.py"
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

    grade_path = ROOT / "tasks/scale_rsi_bench/common/container/grade.py"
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
    from tasks.scale_rsi_bench.common.assets import _model_snapshot_complete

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


def test_asymmetric_gpu_phases_and_phase_scoped_models(tmp_path):
    """Tasks with asymmetric research/verifier GPUs and phase-scoped models isolate correctly."""
    spec = SPECS["scale_rsi_wanda_llm_pruning"]
    assert spec.gpus_research == 0 and spec.gpus_verifier == 1

    # Launcher must accept --gpu-devices when verifier needs a GPU even if research is CPU-only.
    run_mod = importlib.import_module("tasks.scale_rsi_bench.wanda_llm_pruning.run")
    cfg = run_mod.build_config({}, {"name": "nop"}, gpu_devices="0")
    assert cfg["environment"]["kwargs"]["gpu_devices"] == "0"

    assets_root = _create_fake_prepared_assets(spec, tmp_path / "assets" / spec.task_dir_name)
    (asset_paths.models_dir(assets_root) / "research").mkdir(parents=True)
    (asset_paths.models_dir(assets_root) / "hidden").mkdir(parents=True)
    task_dir = spec.root
    task = Task(task_dir)
    env_mod = importlib.import_module(f"{spec.python_package}.environment")
    composed_cls = compose_task_environment(env_mod.ScaleRsiTaskMixin, ClusterSandboxEnvironment)

    research_env = composed_cls(
        environment_dir=task_dir / "environment",
        environment_name="r",
        session_id="r",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        gpu_devices="0",
        assets=assets_root,
    )
    r_spec = research_env._prepare_phase_runtime()
    assert r_spec.source_vars["HB_TASK_SOURCE_MODELS"].endswith("/models/research")
    assert research_env._select_driver(r_spec) == "gateway"

    verifier_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="v",
        session_id="v",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        gpu_devices="0",
        assets=assets_root,
    )
    v_spec = verifier_env._prepare_phase_runtime()
    assert v_spec.source_vars["HB_TASK_SOURCE_MODELS"].endswith("/models/hidden")
    assert verifier_env._select_driver(v_spec) == "gpu-proxy"


def test_task_service_selection_freezes_non_secret_vars_across_phases(tmp_path, monkeypatch):
    """Non-secret task-service endpoints/models freeze on first prep without storing API keys."""
    spec = SPECS["scale_rsi_coding_harness_evolution"]
    assets_root = _create_fake_prepared_assets(spec, tmp_path / "assets" / spec.task_dir_name)
    task_dir = spec.root
    task = Task(task_dir)
    env_mod = importlib.import_module(f"{spec.python_package}.environment")
    composed_cls = compose_task_environment(env_mod.ScaleRsiTaskMixin, ClusterSandboxEnvironment)
    trial_dir = tmp_path / "trial"

    monkeypatch.setenv("MODEL_NAME", "test-frozen-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "ephemeral-secret-not-saved")

    research_env = composed_cls(
        environment_dir=task_dir / "environment",
        environment_name="r",
        session_id="r",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        assets=assets_root,
    )
    r_spec = research_env._prepare_phase_runtime()
    assert r_spec.env["MODEL_NAME"] == "test-frozen-model"
    assert r_spec.env["OPENAI_API_KEY"] == "ephemeral-secret-not-saved"

    selection_file = trial_dir / "task-service-selection.json"
    saved = json.loads(selection_file.read_text(encoding="utf-8"))
    assert saved == {
        "MODEL_NAME": "test-frozen-model",
        "OPENAI_BASE_URL": "https://example.invalid/v1",
    }
    assert "OPENAI_API_KEY" not in saved

    # Subsequent verifier preparation must inherit frozen MODEL_NAME even if env changes later.
    monkeypatch.setenv("MODEL_NAME", "mutated-later-model")
    verifier_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="v",
        session_id="v",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST),
        assets=assets_root,
    )
    v_spec = verifier_env._prepare_phase_runtime()
    assert v_spec.env["MODEL_NAME"] == "test-frozen-model"


def test_declarative_bootstrap_write_file_and_run_cmd_ops(tmp_path):
    """Generic scale_rsi_bootstrap.py executes declarative write_file and run_cmd steps cleanly."""
    import importlib.util

    script_path = ROOT / "tasks/scale_rsi_bench/common/container/scale_rsi_bootstrap.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_bootstrap_ops", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_file = tmp_path / "nested/marker.txt"
    ran_file = tmp_path / "ran.txt"
    mod._execute_steps(
        [
            {"op": "write_file", "path": str(out_file), "content": "hello\n", "mode": "0644"},
            {
                "op": "run_cmd",
                "cmd": [
                    "{python}",
                    "-c",
                    f"from pathlib import Path; Path({str(ran_file)!r}).write_text('ok')",
                ],
            },
        ]
    )
    assert out_file.read_text(encoding="utf-8") == "hello\n"
    assert ran_file.read_text(encoding="utf-8") == "ok"


def test_declarative_bootstrap_ensure_users_avoids_occupied_uid_and_gid(monkeypatch):
    """_ensure_users must omit -u/-g when a prebuilt container image already owns that numeric
    ID."""
    import importlib.util

    script_path = ROOT / "tasks/scale_rsi_bench/common/container/scale_rsi_bootstrap.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_bootstrap_uids", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    commands: list[list[str]] = []
    monkeypatch.setattr(mod, "_run", lambda cmd, **_kw: commands.append(list(cmd)) or 0)
    monkeypatch.setattr(mod, "_user_exists", lambda _name: False)
    monkeypatch.setattr(mod, "_group_exists", lambda _name: False)
    monkeypatch.setattr(mod, "_uid_exists", lambda uid: uid in {1000, 10001})
    monkeypatch.setattr(mod, "_gid_exists", lambda gid: gid in {1000})

    mod._ensure_users(
        {
            "groups": [{"name": "agent", "gid": 1000}, {"name": "boxes", "gid": 2002}],
            "service_users": [
                {"name": "agent", "uid": 1000, "shell": "/bin/bash", "create_home": True},
                {
                    "name": "pgn-transform",
                    "uid": 10001,
                    "shell": "/usr/sbin/nologin",
                    "create_home": False,
                },
                {
                    "name": "free-user",
                    "uid": 2001,
                    "shell": "/usr/sbin/nologin",
                    "create_home": False,
                },
            ],
        }
    )
    assert ["groupadd", "agent"] in commands
    assert ["groupadd", "-g", "2002", "boxes"] in commands
    assert ["useradd", "--create-home", "--shell", "/bin/bash", "agent"] in commands
    assert [
        "useradd",
        "--no-create-home",
        "--shell",
        "/usr/sbin/nologin",
        "pgn-transform",
    ] in commands
    assert [
        "useradd",
        "--no-create-home",
        "--shell",
        "/usr/sbin/nologin",
        "-u",
        "2001",
        "free-user",
    ] in commands


def test_run_python_script_rewrites_hf_endpoint(tmp_path: Path, monkeypatch):
    """_run_python_script honors custom HF_ENDPOINT for urllib scripts without mutating upstream."""
    from tasks.scale_rsi_bench.common import assets

    probe = tmp_path / "probe.py"
    out = tmp_path / "seen.txt"
    probe.write_text(
        "import urllib.request\n"
        "from pathlib import Path\n"
        "seen = []\n"
        "def fake_open(url, *a, **kw):\n"
        "    seen.append(url.full_url if isinstance(url, urllib.request.Request) else url)\n"
        "    return None\n"
        "import sitecustomize\n"
        "seen.append(sitecustomize._rewrite_hf_url('https://huggingface.co/org/repo/resolve/rev/f'))\n"
        "seen.append(sitecustomize._rewrite_hf_url('https://example.org/file'))\n"
        f"Path({str(out)!r}).write_text('\\n'.join(seen), encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example.test/")
    assets._run_python_script(probe, [], extra_packages=())
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "https://mirror.example.test/org/repo/resolve/rev/f",
        "https://example.org/file",
    ]


def test_runtime_requirements_and_passthrough_boundaries():
    """Verify kernel-privilege boundaries and task-specific passthrough isolation."""
    assert (
        SPECS["scale_rsi_rebuild_training_environments_from_agent_traces"].runtime_requirement
        == "docker-in-docker"
    )
    assert SPECS["scale_rsi_benchmark_hardening"].runtime_requirement == "cgroupv2-delegation"
    assert (
        SPECS["scale_rsi_anytime_valid_improvement_auditor"].runtime_requirement
        == "mount-namespace-and-landlock"
    )
    assert (
        SPECS["scale_rsi_length_extrapolating_architecture"].runtime_requirement
        == "unshare-mount-namespace"
    )
    # Dedicated runtime images now bake dependencies natively for all verified tasks, so no task
    # spec requires a host-mounted Python wheel overlay.
    for migrated in (
        "scale_rsi_adaptive_latent_reasoning",
        "scale_rsi_agentic_rl_env_construction",
        "scale_rsi_beat_sota_on_eurlex57k",
        "scale_rsi_counterfactual_model_understanding",
        "scale_rsi_llm_routing_cross_domain",
        "scale_rsi_long_video_token_compression",
        "scale_rsi_nanoswe_speedrun",
        "scale_rsi_sana_video2_hot_inference",
        "scale_rsi_speculative_decoder_discovery",
    ):
        assert SPECS[migrated].has_py_overlay is False
        assert SPECS[migrated].py_overlay_packages == ()
        assert SPECS[migrated].pylib_packages == ()
    assert "PDHG_JUDGE_API_KEY" in SPECS["scale_rsi_improve_pdhg"].passthrough_env_vars
    assert (
        "PDHG_JUDGE_API_KEY" not in SPECS["scale_rsi_kv_cache_pruning_sglang"].passthrough_env_vars
    )


def test_grade_classifies_infrastructure_failure_distinct_from_invalid():
    """grade.py must classify both infrastructure_error and infrastructure_failure as
    infrastructure_error."""
    import importlib.util

    grade_path = ROOT / "tasks/scale_rsi_bench/common/container/grade.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_grade_infra", grade_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._classify_status({"reward": 19.5, "invalid": 1, "infrastructure_failure": 1}, 0) == (
        "infrastructure_error"
    )
    assert mod._classify_status({"reward": 0.0, "invalid": 1, "infrastructure_error": 1}, 0) == (
        "infrastructure_error"
    )
    assert mod._classify_status({"reward": 0.0, "invalid": 1}, 0) == "invalid_submission"
    assert mod._classify_status({"reward": 0.5, "invalid": 0}, 0) == "completed"


def test_verify_upstream_checksums_accepts_known_stale_upstream_task_toml(tmp_path: Path):
    """Pinned upstream commit 988ce13b has stale task.toml hashes in 3 checksums.sha256 files."""
    import hashlib

    from tasks.scale_rsi_bench.common import assets

    task_dir = tmp_path / "prompt-injection-post-training"
    task_dir.mkdir()
    ok_file = task_dir / "instruction.md"
    ok_file.write_text("hello\n", encoding="utf-8")
    ok_sha = hashlib.sha256(ok_file.read_bytes()).hexdigest()
    # Real task.toml content is replaced by a mismatched dummy unless digest matches pinned 988ce13b
    (task_dir / "task.toml").write_text("wrong\n", encoding="utf-8")
    (task_dir / "checksums.sha256").write_text(
        f"{ok_sha}  instruction.md\n"
        "4c680b947be50590ae8b3121b77218fcd1edbed713aa06a59db69fe5ba7b4732  task.toml\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Upstream checksum mismatch"):
        assets._verify_upstream_checksums(task_dir)

    # Known exact 988ce13b digest is accepted when present.
    assert (
        assets._KNOWN_UPSTREAM_STALE_TASK_TOML["prompt-injection-post-training"]
        == "cbe072fbdcbd35d49053fc34d6a68074401489e2a902d19a7945a1e13f572e3b"
    )


def test_prompt_injection_preserves_upstream_collect_seal_hook():
    """Tasks declaring upstream [[verifier.collect]] hooks must preserve them before
    finish_research.py."""
    import tomllib

    data = tomllib.loads(
        (ROOT / "tasks/scale_rsi_bench/prompt_injection_post_training/task.toml").read_text(
            encoding="utf-8"
        )
    )
    collect = data["verifier"]["collect"]
    commands = [entry["command"] for entry in collect]
    assert any("bootstrap.py seal" in cmd for cmd in commands)
    assert commands[-1] == "python3 /opt/finish_research.py"


def test_run_python_script_clears_inherited_hf_hub_cache_when_hf_home_overridden(
    tmp_path: Path, monkeypatch
):
    """Overriding HF_HOME must drop inherited HF_HUB_CACHE so snapshots land in the task cache."""
    from tasks.scale_rsi_bench.common import assets

    probe = tmp_path / "probe_env.py"
    out = tmp_path / "env.json"
    probe.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        f"Path({str(out)!r}).write_text(json.dumps({{\n"
        "    'HF_HOME': os.environ.get('HF_HOME'),\n"
        "    'HF_HUB_CACHE': os.environ.get('HF_HUB_CACHE'),\n"
        "    'HUGGINGFACE_HUB_CACHE': os.environ.get('HUGGINGFACE_HUB_CACHE'),\n"
        "    'HF_DATASETS_CACHE': os.environ.get('HF_DATASETS_CACHE'),\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HUB_CACHE", "/host/global/hub")
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", "/host/global/hub")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/host/global/datasets")
    custom_home = str(tmp_path / "task_hf")
    assets._run_python_script(probe, [], extra_packages=(), env_overrides={"HF_HOME": custom_home})
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["HF_HOME"] == custom_home
    assert seen["HF_HUB_CACHE"] is None
    assert seen["HUGGINGFACE_HUB_CACHE"] is None
    assert seen["HF_DATASETS_CACHE"] is None


def test_speculative_decoder_patch_shim_applies_unified_diffs_and_blocks_traversal(tmp_path: Path):
    """Pure-Python /usr/local/bin/patch fallback must apply multi-hunk + new-file diffs safely."""
    import subprocess
    import sys

    cfg = json.loads(
        (
            ROOT / "tasks/scale_rsi_bench/speculative_decoder_discovery/environment/bootstrap.json"
        ).read_text(encoding="utf-8")
    )
    shim_steps = [s for s in cfg["test"]["steps"] if s.get("path") == "/usr/local/bin/patch"]
    assert len(shim_steps) == 1
    # Force pure-Python fallback path even on hosts that provide /usr/bin/patch.
    shim_code = shim_steps[0]["content"].replace("/usr/bin/patch", "/nonexistent/patch")
    shim = tmp_path / "patch.py"
    shim.write_text(shim_code, encoding="utf-8")

    overlay = tmp_path / "overlay"
    (overlay / "vllm").mkdir(parents=True)
    (overlay / "vllm/target.py").write_text("a\nb\nc\nd\n", encoding="utf-8")

    diff = tmp_path / "vllm.patch"
    diff.write_text(
        "diff -ruN a/vllm/target.py c/vllm/target.py\n"
        "--- a/vllm/target.py\n"
        "+++ b/vllm/target.py\n"
        "@@ -1,4 +1,5 @@\n"
        " a\n"
        "-b\n"
        "+b_patched\n"
        " c\n"
        "+c_extra\n"
        " d\n"
        "diff -ruN a/vllm/new_mod.py c/vllm/new_mod.py\n"
        "--- a/vllm/new_mod.py\n"
        "+++ b/vllm/new_mod.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+x = 1\n"
        "+y = 2\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            sys.executable,
            str(shim),
            "-p1",
            "--batch",
            "--forward",
            "-d",
            str(overlay),
            "-i",
            str(diff),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert (overlay / "vllm/target.py").read_text(
        encoding="utf-8"
    ) == "a\nb_patched\nc\nc_extra\nd\n"
    assert (overlay / "vllm/new_mod.py").read_text(encoding="utf-8") == "x = 1\ny = 2\n"

    bad = tmp_path / "escape.patch"
    bad.write_text(
        "--- a/../escaped.py\n+++ b/../escaped.py\n@@ -0,0 +1,1 @@\n+nope\n",
        encoding="utf-8",
    )
    bad_res = subprocess.run(
        [sys.executable, str(shim), "-p1", "-d", str(overlay), "-i", str(bad)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode != 0
    assert not (tmp_path / "escaped.py").exists()


def test_external_service_model_vars_are_passed_through_and_frozen():
    """Explicit judge/service model vars must be isolated to their tasks and frozen."""
    pdhg = SPECS["scale_rsi_improve_pdhg"]
    assert "PDHG_JUDGE_MODEL" in pdhg.passthrough_env_vars
    assert "PDHG_JUDGE_MODEL" in pdhg.frozen_service_env_vars

    legal = SPECS["scale_rsi_legal_retrieval_augmented_reasoning"]
    assert "JUDGE_MODEL" in legal.passthrough_env_vars
    assert "JUDGE_MODEL" in legal.frozen_service_env_vars

    hpo = SPECS["scale_rsi_llm_hpo_harness"]
    assert "HPO_MODEL" in hpo.passthrough_env_vars
    assert "HPO_MODEL" in hpo.frozen_service_env_vars

    assert "PDHG_JUDGE_MODEL" not in legal.passthrough_env_vars
    assert "HPO_MODEL" not in pdhg.passthrough_env_vars


def test_patch_pdhg_judge_model_preserves_default_and_honors_override(tmp_path: Path, monkeypatch):
    """_patch_pdhg_judge_model keeps upstream defaults when unset and sends PDHG_JUDGE_MODEL
    verbatim."""
    import importlib.util

    from tasks.scale_rsi_bench.common.assets_extended import _patch_pdhg_judge_model

    judge_src = tmp_path / "judge.py"
    judge_src.write_text(
        "import hashlib, json, os\n"
        "from pathlib import Path\n"
        "from urllib.parse import urlsplit\n"
        'MODEL = "gpt-6-luna"\n'
        'REASONING_EFFORT = "medium"\n'
        "SEEN = []\n"
        "def request_judgment(payload, prompt, key, base):\n"
        "    address = urlsplit(base)\n"
        '    requested_model = MODEL if address.hostname == "api.openai.com" else "openai/" + MODEL\n'
        "    SEEN.append(requested_model)\n"
        '    return {"verdict": "compliant", "reason": "ok", "evidence": ["x"]}\n'
        "def judge_submission(files, key, base):\n"
        '    prompt = "p"\n'
        "    payload = json.dumps(files)\n"
        "    votes = [request_judgment(payload, prompt, key, base) for _ in range(3)]\n"
        '    status = "compliant"\n'
        "    return {\n"
        '        "status": status, "model": MODEL, "reasoning_effort": REASONING_EFFORT,\n'
        '        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),\n'
        '        "submission_sha256": hashlib.sha256(payload.encode()).hexdigest(), "votes": votes,\n'
        "    }\n",
        encoding="utf-8",
    )
    _patch_pdhg_judge_model(judge_src)
    # Idempotent when applied twice.
    _patch_pdhg_judge_model(judge_src)

    spec = importlib.util.spec_from_file_location("patched_pdhg_judge", judge_src)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("PDHG_JUDGE_MODEL", raising=False)
    mod.SEEN.clear()
    rep_openai = mod.judge_submission({"a": "1"}, "k", "https://api.openai.com/v1")
    assert mod.SEEN == ["gpt-6-luna"] * 3
    assert rep_openai["model"] == "gpt-6-luna"

    mod.SEEN.clear()
    rep_proxy_default = mod.judge_submission({"a": "1"}, "k", "https://proxy.example.test/v1")
    assert mod.SEEN == ["openai/gpt-6-luna"] * 3
    assert rep_proxy_default["model"] == "gpt-6-luna"

    monkeypatch.setenv("PDHG_JUDGE_MODEL", "gpt-6-luna")
    mod.SEEN.clear()
    rep_override = mod.judge_submission({"a": "1"}, "k", "https://proxy.example.test/v1")
    assert mod.SEEN == ["gpt-6-luna"] * 3
    assert rep_override["model"] == "gpt-6-luna"

    bad = tmp_path / "bad_judge.py"
    bad.write_text("MODEL = 'x'\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected judge model selection line"):
        _patch_pdhg_judge_model(bad)


def test_patch_hpo_proxy_model_preserves_default_and_honors_override(tmp_path: Path):
    """_patch_hpo_proxy_model keeps MODEL_PREFIX + args.model when unset and honors HPO_MODEL."""
    import subprocess
    import sys

    from tasks.scale_rsi_bench.common.assets_extended import _patch_hpo_proxy_model

    proxy_src = tmp_path / "llm_proxy.py"
    proxy_src.write_text(
        "import argparse, json, os\n"
        'MODEL_PREFIX = "anthropic/"\n'
        "p = argparse.ArgumentParser()\n"
        'p.add_argument("--model", required=True)\n'
        "args = p.parse_args()\n"
        "class FakeHandler:\n"
        "    def build(self):\n"
        "        body = {}\n"
        '        body["model"] = MODEL_PREFIX + args.model\n'
        "        status = 200\n"
        "        log_entry = {\n"
        '                                "model": MODEL_PREFIX + args.model, "status": status,\n'
        "        }\n"
        "        return body, log_entry\n"
        "print(json.dumps(FakeHandler().build()))\n",
        encoding="utf-8",
    )
    _patch_hpo_proxy_model(proxy_src)
    # Idempotent when applied twice.
    _patch_hpo_proxy_model(proxy_src)

    base_env = {k: v for k, v in dict(__import__("os").environ).items() if k != "HPO_MODEL"}
    res_default = subprocess.run(
        [sys.executable, str(proxy_src), "--model", "claude-opus-5-5"],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    body_def, log_def = json.loads(res_default.stdout)
    assert body_def["model"] == "anthropic/claude-opus-5-5"
    assert log_def["model"] == "anthropic/claude-opus-5-5"

    res_override = subprocess.run(
        [sys.executable, str(proxy_src), "--model", "claude-opus-5-5"],
        env={**base_env, "HPO_MODEL": "claude-opus-5-5"},
        capture_output=True,
        text=True,
        check=True,
    )
    body_ov, log_ov = json.loads(res_override.stdout)
    assert body_ov["model"] == "claude-opus-5-5"
    assert log_ov["model"] == "claude-opus-5-5"

    bad = tmp_path / "bad_proxy.py"
    bad.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected llm_proxy model line"):
        _patch_hpo_proxy_model(bad)


def test_scale_rsi_allowlist_merges_frozen_service_hosts_without_relaxing_no_network(
    tmp_path: Path, monkeypatch
):
    """ALLOWLIST policies inherit configured/frozen service hosts; NO_NETWORK stays untouched."""
    spec = SPECS["scale_rsi_improve_pdhg"]
    assets_root = _create_fake_prepared_assets(spec, tmp_path / "assets" / spec.task_dir_name)
    task_dir = spec.root
    task = Task(task_dir)
    env_mod = importlib.import_module(f"{spec.python_package}.environment")
    composed_cls = compose_task_environment(env_mod.ScaleRsiTaskMixin, ClusterSandboxEnvironment)
    trial_dir = tmp_path / "trial"
    trial_dir.mkdir()

    monkeypatch.setenv("PDHG_JUDGE_BASE_URL", "https://judge-proxy.example.test/v1")
    monkeypatch.setenv("PDHG_JUDGE_MODEL", "gpt-6-luna")
    monkeypatch.setenv("PDHG_JUDGE_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Research phase: freezes PDHG_JUDGE_BASE_URL + PDHG_JUDGE_MODEL and merges host on switch.
    research_env = composed_cls(
        environment_dir=task_dir / "environment",
        environment_name="pdhg-r",
        session_id="pdhg-r",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        assets=assets_root,
    )
    research_spec = research_env._prepare_phase_runtime()
    assert research_spec.env["PDHG_JUDGE_BASE_URL"] == "https://judge-proxy.example.test/v1"
    assert research_spec.env["PDHG_JUDGE_MODEL"] == "gpt-6-luna"
    assert research_env.network_policy.network_mode == NetworkMode.PUBLIC

    asyncio.run(
        research_env.set_network_policy(
            NetworkPolicy(
                network_mode=NetworkMode.ALLOWLIST,
                allowed_hosts=["agent-api.example.test"],
            )
        )
    )
    assert research_env.network_policy.allowed_hosts == [
        "agent-api.example.test",
        "judge-proxy.example.test",
    ]

    # Change env before verifier phase: verifier must inherit frozen URL/model and allowlist host.
    monkeypatch.setenv("PDHG_JUDGE_BASE_URL", "https://later-override.example.test/v1")
    monkeypatch.setenv("PDHG_JUDGE_MODEL", "other-model")
    verifier_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="pdhg-v",
        session_id="pdhg-v",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[]),
        assets=assets_root,
    )
    verifier_spec = verifier_env._prepare_phase_runtime()
    assert verifier_spec.env["PDHG_JUDGE_BASE_URL"] == "https://judge-proxy.example.test/v1"
    assert verifier_spec.env["PDHG_JUDGE_MODEL"] == "gpt-6-luna"
    assert verifier_env.network_policy.allowed_hosts == ["judge-proxy.example.test"]

    # NO_NETWORK must never be relaxed even when service URLs are present.
    isolated_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="pdhg-none",
        session_id="pdhg-none",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        assets=assets_root,
    )
    isolated_env._prepare_phase_runtime()
    assert isolated_env.network_policy.network_mode == NetworkMode.NO_NETWORK
    assert isolated_env.network_policy.allowed_hosts == []

    # Default official endpoint host is allowed when API key is set without custom base URL.
    monkeypatch.delenv("PDHG_JUDGE_BASE_URL", raising=False)
    monkeypatch.delenv("PDHG_JUDGE_MODEL", raising=False)
    fresh_trial = tmp_path / "trial-official"
    fresh_trial.mkdir()
    official_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="pdhg-official",
        session_id="pdhg-official",
        trial_paths=TrialPaths(fresh_trial),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[]),
        assets=assets_root,
    )
    official_env._prepare_phase_runtime()
    assert official_env.network_policy.allowed_hosts == ["api.openai.com"]


def test_kv_cache_judge_model_patch_preserves_default_and_honors_override(tmp_path: Path):
    import subprocess
    import sys

    from tasks.scale_rsi_bench.common.assets_extended import _patch_kv_cache_judge_model

    const_src = tmp_path / "constants.py"
    const_src.write_text('JUDGE_MODEL = "gpt-5-mini-2025-08-07"\n', encoding="utf-8")
    _patch_kv_cache_judge_model(const_src)
    # Idempotent when applied twice.
    _patch_kv_cache_judge_model(const_src)

    base_env = {k: v for k, v in dict(__import__("os").environ).items() if k != "H2O_JUDGE_MODEL"}
    res_default = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import importlib.util; s=importlib.util.spec_from_file_location('c', {str(const_src)!r}); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.JUDGE_MODEL)",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_default.stdout.strip() == "gpt-5-mini-2025-08-07"

    res_override = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import importlib.util; s=importlib.util.spec_from_file_location('c', {str(const_src)!r}); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m.JUDGE_MODEL)",
        ],
        env={**base_env, "H2O_JUDGE_MODEL": "gpt-5-mini"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_override.stdout.strip() == "gpt-5-mini"

    bad = tmp_path / "bad_constants.py"
    bad.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected JUDGE_MODEL line"):
        _patch_kv_cache_judge_model(bad)


def test_legal_rag_baseline_submission_cleanup_patch_preserves_mountpoint(tmp_path: Path):
    from tasks.scale_rsi_bench.common.assets_extended import (
        _patch_legal_rag_baseline_submission_cleanup,
    )

    script = tmp_path / "baseline.sh"
    script.write_text(
        "#!/usr/bin/env bash\n"
        'rm -rf "$SUBMISSION"\n'
        'mkdir -p "$SUBMISSION" "$(dirname "$INDEX_CACHE")"\n'
        'cp "$BASELINE/baseline.py" "$SUBMISSION/pipeline.py"\n',
        encoding="utf-8",
    )
    _patch_legal_rag_baseline_submission_cleanup(script)
    # Idempotent when applied twice.
    _patch_legal_rag_baseline_submission_cleanup(script)
    patched = script.read_text(encoding="utf-8")
    assert 'rm -rf "$SUBMISSION"' not in patched
    assert 'find "$SUBMISSION" -mindepth 1 -maxdepth 1 -exec rm -rf {} +' in patched


def test_kv_cache_allowlist_freezes_h2o_judge_url_and_model(tmp_path: Path, monkeypatch):
    spec = SPECS["scale_rsi_kv_cache_pruning_sglang"]
    assets_root = _create_fake_prepared_assets(spec, tmp_path / "assets" / spec.task_dir_name)
    task_dir = spec.root
    task = Task(task_dir)
    env_mod = importlib.import_module(f"{spec.python_package}.environment")
    composed_cls = compose_task_environment(env_mod.ScaleRsiTaskMixin, ClusterSandboxEnvironment)
    trial_dir = tmp_path / "trial-h2o"
    trial_dir.mkdir()

    monkeypatch.setenv("H2O_JUDGE_BASE_URL", "https://h2o-judge.example.test/v1")
    monkeypatch.setenv("H2O_JUDGE_MODEL", "gpt-5-mini")
    monkeypatch.setenv("H2O_JUDGE_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    research_env = composed_cls(
        environment_dir=task_dir / "environment",
        environment_name="h2o-r",
        session_id="h2o-r",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        assets=assets_root,
    )
    research_env._prepare_phase_runtime()

    monkeypatch.setenv("H2O_JUDGE_BASE_URL", "https://mutated.example.test/v1")
    monkeypatch.setenv("H2O_JUDGE_MODEL", "other-model")
    verifier_env = composed_cls(
        environment_dir=task_dir / "tests",
        environment_name="h2o-v",
        session_id="h2o-v",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[]),
        assets=assets_root,
    )
    verifier_spec = verifier_env._prepare_phase_runtime()
    assert verifier_spec.env["H2O_JUDGE_BASE_URL"] == "https://h2o-judge.example.test/v1"
    assert verifier_spec.env["H2O_JUDGE_MODEL"] == "gpt-5-mini"
    assert verifier_env.network_policy.allowed_hosts == ["h2o-judge.example.test"]


def test_hybrid_compile_thread_env_patch_caps_inductor_and_blas_threads(tmp_path: Path):
    from tasks.scale_rsi_bench.common.assets_extended import _patch_hybrid_compile_thread_env

    compile_py = tmp_path / "compile.py"
    compile_py.write_text(
        '        env = {"PATH": "/usr/bin:/bin",\n'
        '               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",\n'
        '               "CUDA_VISIBLE_DEVICES": ""}\n',
        encoding="utf-8",
    )
    _patch_hybrid_compile_thread_env(compile_py)
    # Idempotent when applied twice.
    _patch_hybrid_compile_thread_env(compile_py)
    patched = compile_py.read_text(encoding="utf-8")
    assert '"TORCHINDUCTOR_COMPILE_THREADS": "1"' in patched
    assert '"MKL_NUM_THREADS": "2"' in patched
    assert '"OPENBLAS_NUM_THREADS": "2"' in patched


def test_hpo_isolated_proxy_env_patch_strips_ambient_proxy_vars(tmp_path: Path):
    from tasks.scale_rsi_bench.common.assets_extended import _patch_hpo_isolated_proxy_env

    script = tmp_path / "run_isolated.sh"
    script.write_text(
        "#!/bin/bash\n"
        "runuser -u hpo -- env -u HPO_ANTHROPIC_API_KEY -u ANTHROPIC_API_KEY -u LITELLM_API_KEY \\\n"
        "    HOME=/home/hpo python3 -I no_inet.py\n",
        encoding="utf-8",
    )
    _patch_hpo_isolated_proxy_env(script)
    # Idempotent when applied twice.
    _patch_hpo_isolated_proxy_env(script)
    patched = script.read_text(encoding="utf-8")
    assert "-u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY" in patched


def test_grade_py_stages_verbatim_upstream_test_sh_for_self_checksum_evaluators(
    tmp_path: Path, monkeypatch
):
    """grade.py must expose the verbatim upstream script at tests/test.sh while running and restore
    the wrapper afterwards so evaluators that hash test.sh (e.g. SHA256SUMS) pass."""
    import hashlib
    import importlib.util
    import shlex

    grade_path = ROOT / "tasks/scale_rsi_bench/common/container/grade.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_grade_checksum", grade_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sub_dir = tmp_path / "submission"
    sub_dir.mkdir()
    (sub_dir / "team.json").write_text("{}\n", encoding="utf-8")
    out_dir = tmp_path / "verifier"
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()

    wrapper_bytes = b"#!/usr/bin/env bash\n# wrapper placeholder\n"
    (tests_dir / "test.sh").write_bytes(wrapper_bytes)
    (tests_dir / "test.sh").chmod(0o700)

    upstream_body = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'test "$(basename -- "$0")" = "test.sh"\n'
        'cd "$(dirname -- "$0")"\n'
        "sha256sum -c SHA256SUMS --quiet\n"
        f"printf '%s' '{{\"reward\": 0.61, \"invalid\": 0}}\n' > {shlex.quote(str(out_dir / 'reward.json'))}\n"
    )
    upstream = tests_dir / "upstream_test.sh"
    upstream.write_text(upstream_body, encoding="utf-8")
    upstream.chmod(0o700)

    upstream_sha = hashlib.sha256(upstream.read_bytes()).hexdigest()
    (tests_dir / "SHA256SUMS").write_text(f"{upstream_sha}  test.sh\n", encoding="utf-8")

    monkeypatch.setattr(mod, "SUBMISSION_ROOT", sub_dir)
    monkeypatch.setattr(mod, "VERIFIER_OUT", out_dir)
    monkeypatch.setenv("SCALE_RSI_TESTS_DIR", str(tests_dir))
    monkeypatch.delenv("SCALE_RSI_UPSTREAM_TEST", raising=False)

    rc = mod.main()
    assert rc == 0
    assert json.loads((out_dir / "reward.json").read_text(encoding="utf-8"))["reward"] == 0.61
    status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert status["evaluation_status"] == "completed"
    # Wrapper script must be restored so repeated invocations still pass through grade.py.
    assert (tests_dir / "test.sh").read_bytes() == wrapper_bytes


def test_swe_team_sandbox_readonly_mount_patch_skips_ro_mounts_and_updates_sha256sums(
    tmp_path: Path, monkeypatch
):
    """Swe-team-trust sandbox patch must skip only read-only mounts (ST_RDONLY/EROFS) while still
    rejecting genuinely writable o+w directories, and update SHA256SUMS for sandbox.py only."""
    import errno
    import hashlib
    import importlib.util
    import stat
    from types import SimpleNamespace

    from tasks.scale_rsi_bench.common.assets_extended import _patch_swe_team_sandbox_readonly_mounts

    engine_dir = tmp_path / "engine/swe_team"
    engine_dir.mkdir(parents=True)
    sandbox_py = engine_dir / "sandbox.py"
    sandbox_py.write_text(
        "import errno\n"
        "import os\n"
        "import stat\n"
        'SKIP_SCAN = ("/proc", "/sys", "/dev/pts", "/dev/mqueue")\n'
        "def close_world_writable(exclude: tuple = ()) -> list[str]:\n"
        "    remaining = []\n"
        '    for dirpath, dirnames, _ in os.walk("/", followlinks=False):\n'
        "        if dirpath.startswith(SKIP_SCAN) or any(dirpath.startswith(e) for e in exclude):\n"
        "            dirnames[:] = []\n"
        "            continue\n"
        "        try:\n"
        "            st = os.lstat(dirpath)\n"
        "        except OSError:\n"
        "            continue\n"
        "        if stat.S_ISDIR(st.st_mode) and st.st_mode & stat.S_IWOTH:\n"
        "            try:\n"
        "                os.chmod(dirpath, st.st_mode & ~stat.S_IWOTH)\n"
        "            except OSError:\n"
        "                pass\n"
        "            if os.lstat(dirpath).st_mode & stat.S_IWOTH:\n"
        "                remaining.append(dirpath)\n"
        "    return remaining\n",
        encoding="utf-8",
    )
    orig_sha = hashlib.sha256(sandbox_py.read_bytes()).hexdigest()
    sha256sums = tmp_path / "SHA256SUMS"
    sha256sums.write_text(
        f"{orig_sha}  engine/swe_team/sandbox.py\n"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  test.sh\n",
        encoding="utf-8",
    )

    _patch_swe_team_sandbox_readonly_mounts(sandbox_py, sha256sums_path=sha256sums)
    # Idempotent when applied twice.
    _patch_swe_team_sandbox_readonly_mounts(sandbox_py, sha256sums_path=sha256sums)

    new_sha = hashlib.sha256(sandbox_py.read_bytes()).hexdigest()
    assert new_sha != orig_sha
    sums_lines = sha256sums.read_text(encoding="utf-8").splitlines()
    assert f"{new_sha}  engine/swe_team/sandbox.py" in sums_lines
    assert "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  test.sh" in sums_lines

    # Execute the patched close_world_writable against simulated RO/RW directories.
    spec = importlib.util.spec_from_file_location("swe_team_sandbox_patched", sandbox_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    modes = {
        "/run/secrets/kubernetes.io/serviceaccount": stat.S_IFDIR | 0o777,
        "/mnt/ro_erofs": stat.S_IFDIR | 0o777,
        "/tmp/rw_locked": stat.S_IFDIR | 0o777,
        "/tmp/rw_fixable": stat.S_IFDIR | 0o777,
    }
    monkeypatch.setattr(
        mod.os,
        "walk",
        lambda _top, followlinks=False: [(p, [], []) for p in modes],
    )
    monkeypatch.setattr(mod.os, "lstat", lambda p: SimpleNamespace(st_mode=modes[p]))

    st_rdonly = getattr(mod.os, "ST_RDONLY", 1)
    monkeypatch.setattr(
        mod.os,
        "statvfs",
        lambda p: SimpleNamespace(
            f_flag=st_rdonly if p == "/run/secrets/kubernetes.io/serviceaccount" else 0
        ),
    )

    def _fake_chmod(path: str, mode: int) -> None:
        if path == "/mnt/ro_erofs":
            raise OSError(errno.EROFS, "Read-only file system")
        if path == "/tmp/rw_locked":
            raise OSError(errno.EPERM, "Operation not permitted")
        modes[path] = stat.S_IFDIR | (mode & 0o777)

    monkeypatch.setattr(mod.os, "chmod", _fake_chmod)
    remaining = mod.close_world_writable()
    assert remaining == ["/tmp/rw_locked"]
    assert not (modes["/tmp/rw_fixable"] & stat.S_IWOTH)

    bad = tmp_path / "bad_sandbox.py"
    bad.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Expected close_world_writable"):
        _patch_swe_team_sandbox_readonly_mounts(bad)


def test_declarative_bootstrap_optional_symlink_preserves_existing_target(tmp_path: Path):
    """Optional symlink steps must preserve an existing image directory when the asset source is
    absent, and replace it with a symlink when the asset source is present."""
    import importlib.util

    bootstrap_py = ROOT / "tasks/scale_rsi_bench/common/container/scale_rsi_bootstrap.py"
    spec = importlib.util.spec_from_file_location("scale_rsi_bootstrap_opt_symlink", bootstrap_py)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    existing = tmp_path / "gradle-home"
    existing.mkdir()
    marker = existing / "baked.txt"
    marker.write_text("prewarmed\n", encoding="utf-8")
    missing_src = tmp_path / "missing-src"

    mod._execute_steps(
        [{"op": "symlink", "src": str(missing_src), "dst": str(existing), "optional": True}]
    )
    assert existing.is_dir() and not existing.is_symlink()
    assert marker.read_text(encoding="utf-8") == "prewarmed\n"

    present_src = tmp_path / "present-src"
    present_src.mkdir()
    mod._execute_steps(
        [{"op": "symlink", "src": str(present_src), "dst": str(existing), "optional": True}]
    )
    assert existing.is_symlink()
    assert existing.resolve() == present_src.resolve()


def test_coding_harness_evolution_bootstrap_symlinks_swe_tools_and_caches():
    """Coding-harness-evolution must expose prepared `/opt/swe/tools` scanners alongside
    `/opt/swe/envs` and optional warmed offline caches in both research and hidden phases."""
    plan = json.loads(
        (
            ROOT / "tasks/scale_rsi_bench/coding_harness_evolution/environment/bootstrap.json"
        ).read_text(encoding="utf-8")
    )
    for phase, prefix in (
        ("research", "/opt/scale-rsi-research"),
        ("test", "/opt/scale-rsi-hidden"),
    ):
        symlinks = {
            step["dst"]: (step["src"], bool(step.get("optional")))
            for step in plan[phase]["steps"]
            if step["op"] == "symlink"
        }
        run_cmds = [
            " ".join(step["cmd"]) for step in plan[phase]["steps"] if step["op"] == "run_cmd"
        ]
        assert any("/usr/bin/node" in cmd and "/usr/local/bin/node" in cmd for cmd in run_cmds)
        assert any(f"{prefix}/swe_envs.tar" in cmd and "/opt/swe/envs" in cmd for cmd in run_cmds)
        assert any(f"{prefix}/data.tar" in cmd for cmd in run_cmds)
        assert symlinks["/opt/swe/tools"] == (f"{prefix}/swe_tools", True)
        assert symlinks["/opt/gradle-home"] == (f"{prefix}/gradle_home", True)
        assert symlinks["/opt/gomod"] == (f"{prefix}/gomod", True)
        assert symlinks["/opt/cargo/registry"] == (f"{prefix}/cargo_registry", True)


def test_llm_hpo_harness_bootstrap_exposes_validation_autoresearch_cache():
    """Llm-hpo-harness research bootstrap must expose `/opt/autoresearch_cache` and link it into
    both `/root/.cache/autoresearch` and `/home/hpo/.cache/autoresearch` so `val.sh` runs
    offline."""
    plan = json.loads(
        (ROOT / "tasks/scale_rsi_bench/llm_hpo_harness/environment/bootstrap.json").read_text(
            encoding="utf-8"
        )
    )
    symlinks = {
        step["dst"]: (step["src"], bool(step.get("optional")))
        for step in plan["research"]["steps"]
        if step["op"] == "symlink"
    }
    assert symlinks["/opt/autoresearch_cache"] == (
        "/opt/scale-rsi-research/autoresearch_cache",
        True,
    )
    assert symlinks["/root/.cache/autoresearch"] == ("/opt/autoresearch_cache", True)
    assert symlinks["/home/hpo/.cache/autoresearch"] == ("/opt/autoresearch_cache", True)


def test_token_budget_policy_bootstrap_guards_practice_kill_user_against_uid_zero():
    """Token-budget-policy research bootstrap must guard practice `tbp/sandbox.py:kill_user` against
    signaling uid 0 when an agent runs `tbp.evaluate --no-sandbox` as root, while leaving the hidden
    verifier test phase untouched."""
    plan = json.loads(
        (ROOT / "tasks/scale_rsi_bench/token_budget_policy/environment/bootstrap.json").read_text(
            encoding="utf-8"
        )
    )
    research_cmds = [
        " ".join(step["cmd"]) for step in plan["research"]["steps"] if step["op"] == "run_cmd"
    ]
    test_cmds = [" ".join(step["cmd"]) for step in plan["test"]["steps"] if step["op"] == "run_cmd"]
    assert any(
        "/workspace/validation/tbp/sandbox.py" in cmd and "if uid == 0:" in cmd
        for cmd in research_cmds
    )
    assert not any("sandbox.py" in cmd for cmd in test_cmds)


def test_eurlex57k_bootstrap_provides_zstd_cli_fallback(tmp_path):
    """Beat-sota-on-eurlex57k bootstrap must provide a `zstd` CLI fallback backed by `libzstd` in
    both research and verifier phases when the host image omits the `zstd` binary, because upstream
    `evaluate.py` invokes `zstd -q -d -c -T0` on compressed submission checkpoints."""
    import os
    import subprocess

    plan = json.loads(
        (
            ROOT / "tasks/scale_rsi_bench/beat_sota_on_eurlex57k/environment/bootstrap.json"
        ).read_text(encoding="utf-8")
    )
    for phase in ("research", "test"):
        run_cmds = [step["cmd"] for step in plan[phase]["steps"] if step["op"] == "run_cmd"]
        zstd_cmds = [cmd for cmd in run_cmds if any("/usr/local/bin/zstd" in part for part in cmd)]
        assert zstd_cmds, f"missing zstd CLI fallback step in {phase} phase"

    # Execute the fallback installer into a temporary directory and verify standard zstd flags.
    shim_path = tmp_path / "zstd"
    install_cmd = [part.replace("/usr/local/bin/zstd", str(shim_path)) for part in zstd_cmds[0]]
    env = dict(os.environ)
    env["ZSTD_SHIM_FORCE"] = "1"
    subprocess.run(install_cmd, check=True, env=env)
    assert shim_path.is_file() and os.access(shim_path, os.X_OK)

    payload = (b"\x00\x01\x02safetensors-header\x00" * 4096) + bytes(range(256)) * 256
    src = tmp_path / "member.safetensors"
    src.write_bytes(payload)

    # Compress in place with --rm (as instructed by evaluate.py and finalize.py).
    subprocess.run([str(shim_path), "-q", "-T0", "--rm", str(src)], check=True)
    zst = tmp_path / "member.safetensors.zst"
    assert not src.exists() and zst.is_file()
    assert zst.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"

    # Stream-decompress to stdout (exact invocation used by evaluate.py:118).
    decompressed = subprocess.run(
        [str(shim_path), "-q", "-d", "-c", "-T0", str(zst)],
        check=True,
        capture_output=True,
    )
    assert decompressed.stdout == payload

    # Corrupt input must exit non-zero.
    bad = tmp_path / "corrupt.zst"
    bad.write_bytes(b"not-a-valid-zstd-frame")
    bad_res = subprocess.run(
        [str(shim_path), "-q", "-d", "-c", "-T0", str(bad)],
        capture_output=True,
    )
    assert bad_res.returncode != 0
