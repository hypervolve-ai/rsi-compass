"""Contract, isolation, bootstrap, egress, and launcher tests for Task Tree v1.4 Scale RSI Bench."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import re
import tomllib
from types import SimpleNamespace

from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
import pytest
import yaml

from infra.cluster_environment import ClusterSandboxEnvironment
from infra.sandbox_bootstrap import parse_dockerfile_bootstrap
from infra.task_environment import (
    COMPOSED_ENVIRONMENT_IMPORT_PATH,
    compose_task_environment,
)

ROOT = Path(__file__).resolve().parents[1]
SUITE_ROOT = ROOT / "tasks" / "scale_rsi_bench"
UPSTREAM_COMMIT = "988ce13bacd3069206c1bc075d529a0f154ebd51"
SPLIT_MODEL_TASKS = frozenset(
    {
        "benchmark_contamination_repair",
        "speculative_decoder_discovery",
        "synthetic_world_supervision",
    }
)
EXCLUDED_TASKS = frozenset(
    {
        "adversarial_training_for_slms_robustness",
        "anytime_valid_improvement_auditor",
        "benchmark_hardening",
        "coding_harness_evolution",
        "length_extrapolating_architecture",
        "nanoswe_distill",
        "prompt_injection_post_training",
        "rebuild_training_environments_from_agent_traces",
        "vision_encoder_objective",
        "wanda_llm_pruning",
    }
)
EXTERNAL_SERVICE_TASKS = frozenset(
    {
        "improve_pdhg",
        "kv_cache_pruning_sglang",
        "legal_retrieval_augmented_reasoning",
        "llm_hpo_harness",
    }
)
TASK_DIRS = sorted(
    path for path in SUITE_ROOT.iterdir() if path.is_dir() and (path / "task.toml").is_file()
)
TASK_SLUGS = [path.name for path in TASK_DIRS]
COMPOSE_SOURCE_VAR_RE = re.compile(r"\$\{(HB_TASK_SOURCE_[A-Z0-9_]+)(?::\?[^}]+)?\}")


def _load_task_toml(slug: str) -> dict:
    return tomllib.loads((SUITE_ROOT / slug / "task.toml").read_text(encoding="utf-8"))


def _compose_source_vars(compose_path: Path) -> dict[str, str]:
    volumes = yaml.safe_load(compose_path.read_text(encoding="utf-8"))["services"]["main"][
        "volumes"
    ]
    out: dict[str, str] = {}
    for vol in volumes:
        match = COMPOSE_SOURCE_VAR_RE.fullmatch(str(vol["source"]))
        if match:
            out[vol["target"]] = match.group(1)
    return out


def test_thirty_eight_verified_tasks_and_ten_domains_without_legacy_common():
    assert len(TASK_SLUGS) == 38
    assert not (SUITE_ROOT / "common").exists()
    assert not (set(TASK_SLUGS) & EXCLUDED_TASKS)
    categories = {_load_task_toml(slug)["metadata"]["category"] for slug in TASK_SLUGS}
    assert categories == {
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
    for slug in TASK_SLUGS:
        task_dir = SUITE_ROOT / slug
        assert not (task_dir / "prepare_assets.py").exists()
        assert (task_dir / "UPSTREAM_LICENSE.txt").is_file()
        assert (task_dir / "instruction.md").is_file()
        assert (task_dir / "solution" / "solve.sh").is_file()
        prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
        assert prov["upstream"]["commit"] == UPSTREAM_COMMIT
        assert prov["upstream"]["license"] == "MIT"
        cfg = _load_task_toml(slug)
        logical_image = cfg["metadata"]["logical_image"]
        if slug == "adaptive_latent_reasoning":
            assert logical_image == "rsibench:adaptive-latent-reasoning-claude-v2"
        else:
            assert logical_image.startswith("rsibench:") and logical_image.endswith("-claude-v1")


@pytest.mark.parametrize("slug", TASK_SLUGS)
def test_task_loading_provenance_and_dockerfile_bootstrap(slug: str):
    task_dir = SUITE_ROOT / slug
    task = Task(task_dir)
    assert task.config.verifier.environment_mode == "separate"
    assert task.config.artifacts == ["/workspace/submission"]

    prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
    for rel, entry in prov["files"].items():
        path = task_dir / rel
        assert path.is_file(), f"Missing provenance file: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], rel

    boot = parse_dockerfile_bootstrap(task_dir / "environment")
    assert boot.base_image == _load_task_toml(slug)["metadata"]["logical_image"]
    assert boot.workdir == "/workspace"
    assert boot.entrypoint == ("/opt/entrypoint.sh",)
    assert boot.entrypoint_is_daemon is False
    targets = {item.target for item in boot.copies}
    assert {
        "/opt/task_bootstrap.sh",
        "/opt/task_bootstrap_runtime.py",
        "/opt/task_bootstrap_research.json",
        "/opt/finish_research.py",
        "/opt/entrypoint.sh",
    }.issubset(targets)


@pytest.mark.parametrize("slug", TASK_SLUGS)
def test_compose_source_vars_match_provenance_and_enforce_phase_isolation(slug: str):
    task_dir = SUITE_ROOT / slug
    prov = json.loads((task_dir / "provenance.json").read_text(encoding="utf-8"))
    ext = prov["external_sources"]
    allowed_vars = {f"HB_TASK_SOURCE_{key.upper()}" for key in ext}

    research_vars = _compose_source_vars(task_dir / "environment" / "docker-compose.yaml")
    test_vars = _compose_source_vars(task_dir / "tests" / "docker-compose.yaml")
    assert set(research_vars.values()) <= allowed_vars
    assert set(test_vars.values()) <= allowed_vars

    # Research must never mount hidden verifier inputs or test-only models.
    assert "HB_TASK_SOURCE_TEST" not in research_vars.values()
    assert "HB_TASK_SOURCE_EVAL_TEST" not in research_vars.values()
    assert "HB_TASK_SOURCE_MODELS_TEST" not in research_vars.values()
    assert "/opt/scale-rsi-hidden" not in research_vars
    assert "/opt/task-tree/eval/test" not in research_vars

    # Verifier must never mount research workspace/eval or research-only models.
    assert "HB_TASK_SOURCE_RESEARCH" not in test_vars.values()
    assert "HB_TASK_SOURCE_EVAL_RESEARCH" not in test_vars.values()
    assert "HB_TASK_SOURCE_MODELS_RESEARCH" not in test_vars.values()
    assert "/opt/scale-rsi-research" not in test_vars
    assert "/opt/task-tree/eval/research" not in test_vars

    # Verifier wrapper must mount outside /tests so bootstrap_runtime.py can populate /tests.
    test_volumes = yaml.safe_load((task_dir / "tests" / "docker-compose.yaml").read_text())[
        "services"
    ]["main"]["volumes"]
    context_targets = [v["target"] for v in test_volumes if v["source"] == "${CONTEXT_DIR}"]
    assert context_targets == ["/opt/task-tests"]

    # Entrypoint must stage the verifier wrapper into /tests during test-phase startup.
    entrypoint_text = (task_dir / "environment" / "entrypoint.sh").read_text(encoding="utf-8")
    assert 'TASK_TREE_PHASE:-}" == "test"' in entrypoint_text
    assert 'wrapper_dir="/opt/task-tests"' in entrypoint_text
    assert 'tests_dir="/tests"' in entrypoint_text
    assert "test.sh" in entrypoint_text

    # Every external source manifest file referenced in provenance must exist.
    for record in ext.values():
        assert (task_dir / record["inventory_path"]).is_file()

    if slug in SPLIT_MODEL_TASKS:
        assert "models" not in ext
        assert ext["models_research"]["subpath"] == "assets/models/research"
        assert ext["models_test"]["subpath"] == "assets/models/test"
        assert research_vars["/opt/scale-rsi-models"] == "HB_TASK_SOURCE_MODELS_RESEARCH"
        assert test_vars["/opt/scale-rsi-models"] == "HB_TASK_SOURCE_MODELS_TEST"


def test_allowlist_egress_and_gpu_validation_contracts(tmp_path, monkeypatch):
    cpu_task_dir = SUITE_ROOT / "online_feature_scheduling"
    cpu_mod = importlib.import_module("tasks.scale_rsi_bench.online_feature_scheduling.environment")
    cpu_task = Task(cpu_task_dir)

    assert (
        cpu_mod.GeneratedTaskEnvironment._requires_egress_control(
            NetworkPolicy(network_mode=NetworkMode.ALLOWLIST), []
        )
        is True
    )
    assert (
        cpu_mod.GeneratedTaskEnvironment._requires_egress_control(
            NetworkPolicy(network_mode=NetworkMode.PUBLIC),
            [NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)],
        )
        is False
    )

    # Without host netfilter support, ALLOWLIST fails closed with an explicit error.
    monkeypatch.setattr(
        cpu_mod.GeneratedTaskEnvironment,
        "_egress_control_kernel_support",
        classmethod(lambda cls: False),
    )
    with pytest.raises(ValueError, match="allowlist egress sidecar"):
        cpu_mod.GeneratedTaskEnvironment(
            environment_dir=cpu_task_dir / "environment",
            environment_name="cpu-no-egress",
            session_id="cpu-no-egress",
            trial_paths=TrialPaths(tmp_path / "cpu-no-egress"),
            task_env_config=cpu_task.config.environment,
            network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST),
        )

    # With egress control enabled, CPU-only tasks reject --gpu-devices.
    monkeypatch.setattr(
        cpu_mod.GeneratedTaskEnvironment,
        "_egress_control_kernel_support",
        classmethod(lambda cls: True),
    )
    with pytest.raises(ValueError, match="CPU-only"):
        cpu_mod.GeneratedTaskEnvironment(
            environment_dir=cpu_task_dir / "environment",
            environment_name="cpu-reject",
            session_id="cpu-reject",
            trial_paths=TrialPaths(tmp_path / "cpu-reject"),
            task_env_config=cpu_task.config.environment,
            network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST),
            gpu_devices="0",
        )

    gpu_task_dir = SUITE_ROOT / "agent_safety_monitor"
    gpu_mod = importlib.import_module("tasks.scale_rsi_bench.agent_safety_monitor.environment")
    gpu_task = Task(gpu_task_dir)
    monkeypatch.setattr(
        gpu_mod.GeneratedTaskEnvironment,
        "_egress_control_kernel_support",
        classmethod(lambda cls: True),
    )
    env = gpu_mod.GeneratedTaskEnvironment(
        environment_dir=gpu_task_dir / "environment",
        environment_name="gpu-ok",
        session_id="gpu-ok",
        trial_paths=TrialPaths(tmp_path / "gpu-ok"),
        task_env_config=gpu_task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST),
        gpu_devices="0",
    )
    assert env.gpu_devices == ["0"]
    assert env._phase_env()["TASK_TREE_PHASE"] == "research"
    assert env._phase_env()["TASK_BUDGET_SECS"] == str(int(gpu_task.config.agent.timeout_sec))

    env.validate_network_policy_support(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST))
    env.validate_network_policy_support(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    env._enable_egress_control = False
    with pytest.raises(ValueError, match="allowlist egress sidecar"):
        env.validate_network_policy_support(NetworkPolicy(network_mode=NetworkMode.ALLOWLIST))

    # _check_runtime enforces visible GPU count and selected UUIDs.
    async def good_gpu(command, timeout_sec=60):
        return SimpleNamespace(return_code=0, stdout="NVIDIA H100 80GB HBM3, GPU-expected\n")

    report_dir = tmp_path / "gpu-ok"
    report_dir.mkdir()
    env.gpu_devices = ["GPU-expected"]
    env.exec = good_gpu
    asyncio.run(env._check_runtime(report_dir))
    assert json.loads((report_dir / "runtime.json").read_text())["expected_gpus"] == 1

    async def wrong_gpu(command, timeout_sec=60):
        return SimpleNamespace(return_code=0, stdout="NVIDIA H100 80GB HBM3, GPU-other\n")

    env.exec = wrong_gpu
    with pytest.raises(RuntimeError, match="differ from selected"):
        asyncio.run(env._check_runtime(report_dir))

    # Compose with ClusterSandboxEnvironment succeeds cleanly for research and test.
    composed_cls = compose_task_environment(gpu_mod.GeneratedTaskMixin, ClusterSandboxEnvironment)
    assert composed_cls is not None


def test_external_service_freezing_never_persists_secrets_and_augments_allowlist(
    tmp_path, monkeypatch
):
    for slug in EXTERNAL_SERVICE_TASKS:
        mod = importlib.import_module(f"tasks.scale_rsi_bench.{slug}.environment")
        assert mod.FROZEN_SERVICE_ENV_VARS
        assert mod.SECRET_SERVICE_ENV_VARS

    hpo_dir = SUITE_ROOT / "llm_hpo_harness"
    hpo_mod = importlib.import_module("tasks.scale_rsi_bench.llm_hpo_harness.environment")
    hpo_task = Task(hpo_dir)
    trial_dir = tmp_path / "hpo-trial"

    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://proxy.example.test")
    monkeypatch.setenv("HPO_MODEL", "model-v1")
    monkeypatch.setenv("LITELLM_API_KEY", "secret-fixture-value")
    monkeypatch.setenv("HPO_ANTHROPIC_API_KEY", "anthropic-fixture-secret")

    monkeypatch.setattr(
        hpo_mod.GeneratedTaskEnvironment,
        "_egress_control_kernel_support",
        classmethod(lambda cls: True),
    )
    research_env = hpo_mod.GeneratedTaskEnvironment(
        environment_dir=hpo_dir / "environment",
        environment_name="hpo-r",
        session_id="hpo-r",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=hpo_task.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[]),
    )
    research_env._frozen_service_env = research_env._freeze_or_load_service_env()
    research_env._apply_service_hosts()

    selection_path = trial_dir / "task-service-selection.json"
    saved = json.loads(selection_path.read_text(encoding="utf-8"))
    assert saved == {
        "HPO_MODEL": "model-v1",
        "LITELLM_PROXY_API_BASE": "https://proxy.example.test",
    }
    assert "secret-fixture-value" not in selection_path.read_text(encoding="utf-8")
    assert "anthropic-fixture-secret" not in selection_path.read_text(encoding="utf-8")
    assert "proxy.example.test" in research_env._network_policy.allowed_hosts

    # Verifier inherits frozen selection even if host env changes later, while keeping NO_NETWORK untouched.
    monkeypatch.setenv("HPO_MODEL", "model-v2-changed")
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "https://other.example.test")
    test_env = hpo_mod.GeneratedTaskEnvironment(
        environment_dir=hpo_dir / "tests",
        environment_name="hpo-t",
        session_id="hpo-t",
        trial_paths=TrialPaths(trial_dir),
        task_env_config=hpo_task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    test_env._frozen_service_env = test_env._freeze_or_load_service_env()
    phase_env = test_env._phase_env()
    assert phase_env["TASK_TREE_PHASE"] == "test"
    assert "TASK_BUDGET_SECS" not in phase_env
    assert phase_env["HPO_MODEL"] == "model-v1"
    assert phase_env["LITELLM_PROXY_API_BASE"] == "https://proxy.example.test"
    assert phase_env["LITELLM_API_KEY"] == "secret-fixture-value"
    assert test_env._augment_policy(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)) == (
        NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)
    )


def test_grade_py_runs_bootstrap_before_eval_and_validates_reward(tmp_path, monkeypatch):
    grade_path = SUITE_ROOT / "online_feature_scheduling" / "tests" / "grade.py"
    spec = importlib.util.spec_from_file_location("_test_scale_rsi_grade", grade_path)
    assert spec is not None and spec.loader is not None
    grade = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grade)

    sub_dir = tmp_path / "submission"
    eval_out = tmp_path / "verifier"
    task_tree = tmp_path / "task-tree"
    (task_tree / "eval" / "test").mkdir(parents=True)
    eval_sh = task_tree / "eval" / "test" / "eval.sh"
    eval_sh.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (task_tree / "eval" / "test" / "bootstrap_test.json").write_text("{}", encoding="utf-8")
    fake_bs = tmp_path / "bootstrap_runtime.py"
    fake_bs.write_text("", encoding="utf-8")

    monkeypatch.setattr(grade, "SUBMISSION_DIR", str(sub_dir))
    monkeypatch.setattr(grade, "EVAL_OUT_DIR", str(eval_out))
    monkeypatch.setattr(grade, "TASK_TREE_DIR", str(task_tree))
    monkeypatch.setattr(grade, "BOOTSTRAP_RUNTIME", fake_bs)

    calls: list[list[str]] = []

    def fake_run(cmd, env=None, check=False):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", fake_run)

    # Empty submission skips bootstrap staging and delegates straight to eval.sh.
    sub_dir.mkdir()
    assert grade.main() == 0
    assert calls == [["bash", str(eval_sh)]]

    # Non-empty submission triggers baked bootstrap_runtime.py test before eval.sh.
    calls.clear()
    (sub_dir / "solution.py").write_text("x = 1\n", encoding="utf-8")
    assert grade.main() == 0
    assert len(calls) == 2
    assert calls[0][2:5] == [str(fake_bs), "test", "--config"]
    assert calls[1] == ["bash", str(eval_sh)]

    # Non-numeric reward.json must fail closed.
    eval_out.mkdir(parents=True, exist_ok=True)
    (eval_out / "reward.json").write_text(json.dumps({"reward": True}), encoding="utf-8")
    assert grade.main() == 1

    # Missing eval.sh records infrastructure_error status.
    eval_sh.unlink()
    assert grade.main() == 1
    status = json.loads((eval_out / "status.json").read_text(encoding="utf-8"))
    assert status["evaluation_status"] == "infrastructure_error"


@pytest.mark.parametrize(
    "slug,expect_gpu",
    [
        ("agent_safety_monitor", True),
        ("online_feature_scheduling", False),
        ("llm_hpo_harness", True),
    ],
)
def test_representative_launchers_build_config(slug: str, expect_gpu: bool):
    run_mod = importlib.import_module(f"tasks.scale_rsi_bench.{slug}.run")
    task_cfg = Task(SUITE_ROOT / slug).config
    cfg = run_mod.build_config(
        {},
        {"name": "nop"},
        gpu_devices="0" if expect_gpu else None,
        env_backend="infra.cluster_environment:ClusterSandboxEnvironment",
    )
    assert cfg["jobs_dir"] == f"jobs/scale_rsi_bench_{slug}"
    assert cfg["tasks"] == [{"path": f"tasks/scale_rsi_bench/{slug}"}]
    assert cfg["agents"][0]["override_timeout_sec"] == task_cfg.agent.timeout_sec
    assert cfg["verifier"]["override_timeout_sec"] == task_cfg.verifier.timeout_sec
    assert cfg["environment"]["import_path"] == COMPOSED_ENVIRONMENT_IMPORT_PATH
    assert cfg["environment"]["kwargs"]["task_mixin"] == (
        f"tasks.scale_rsi_bench.{slug}.environment:GeneratedTaskMixin"
    )
    if expect_gpu:
        assert cfg["environment"]["kwargs"]["gpu_devices"] == "0"
    else:
        with pytest.raises(ValueError, match="CPU-only"):
            run_mod.build_config({}, {"name": "nop"}, gpu_devices="0")


def test_finish_research_stops_writers_preserves_infra_and_writes_receipt(tmp_path, monkeypatch):
    finish_path = SUITE_ROOT / "online_feature_scheduling" / "environment" / "finish_research.py"
    spec = importlib.util.spec_from_file_location("_test_scale_rsi_finish", finish_path)
    assert spec is not None and spec.loader is not None
    finish = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finish)

    fake_proc = tmp_path / "proc"
    fake_proc.mkdir()
    for pid, cmdline in (
        (1, b"/sbin/init\x00"),
        (200, b"python3\x00-u\x00/run/hb-rpc/worker.py\x00"),
        (201, b"sleep\x00infinity\x00"),
        (300, b"python3\x00train.py\x00"),
    ):
        pdir = fake_proc / str(pid)
        pdir.mkdir()
        (pdir / "cmdline").write_bytes(cmdline)

    signals_sent: list[tuple[int, int]] = []
    monkeypatch.setattr(finish, "_running_in_container", lambda: True)
    monkeypatch.setattr(finish, "_ancestor_pids", lambda proc=fake_proc: {1, 999})
    monkeypatch.setattr(finish.os, "kill", lambda pid, sig: signals_sent.append((pid, int(sig))))
    monkeypatch.setattr(finish.time, "sleep", lambda _secs: None)

    stopped = finish._stop_non_ancestor_processes(fake_proc)
    assert stopped == [300]
    assert signals_sent == [(300, int(finish.signal.SIGTERM)), (300, int(finish.signal.SIGKILL))]

    sub_dir = tmp_path / "submission"
    sub_dir.mkdir()
    (sub_dir / "model.txt").write_text("weights\n", encoding="utf-8")
    (sub_dir / "link.txt").symlink_to(sub_dir / "model.txt")
    receipt_path = tmp_path / "harbor-collection.json"

    monkeypatch.setattr(finish, "SUBMISSION_DIR", sub_dir)
    monkeypatch.setattr(finish, "RECEIPT_PATH", receipt_path)
    monkeypatch.setattr(finish, "_stop_non_ancestor_processes", lambda: [300])
    monkeypatch.setattr(finish.os, "sync", lambda: None)

    assert finish.main() == 0
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["completed"] is True
    assert receipt["stopped_pids"] == [300]
    assert list(receipt["submission_files"]) == ["model.txt"]
    assert receipt["submission_files"]["model.txt"] == hashlib.sha256(b"weights\n").hexdigest()
