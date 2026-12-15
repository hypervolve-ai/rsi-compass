"""Phase isolation, egress policy and launch contracts for the ProteinGym tasks."""

import json
from pathlib import Path
import tomllib

import pytest
import yaml
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from tasks.proteingym_common import manifest as manifest_module
from tasks.proteingym_common import paths as asset_paths
from tasks.proteingym_common.environment import (
    ProteinGymCPUEnvironment,
    ProteinGymEnvironment,
    environment_class,
)
from tasks.proteingym_common.launcher import (
    DEFAULT_HOURS,
    RESEARCH_SECONDS,
    VERIFIER_SECONDS,
    build_config,
)

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("proteingym_task_b", "proteingym_task_n")
FORBIDDEN_IN_RESEARCH = ("HB_TASK_SOURCE_HIDDEN", "hidden_labels", "/opt/proteingym/hidden")


def manifest_of(task):
    return manifest_module.load(ROOT / "tasks" / task / "manifest.json")


def scope_of(task):
    """The assay-list version a task version freezes; it names the prepared asset directory."""
    return manifest_module.load(ROOT / "tasks" / task / "manifest.json")["scope"]["version"]


def config_of(task):
    return tomllib.loads((ROOT / "tasks" / task / "task.toml").read_text())


def compose_of(task, phase):
    return yaml.safe_load((ROOT / "tasks" / task / phase / "docker-compose.yaml").read_text())


@pytest.mark.parametrize("task", TASKS)
def test_declared_phases_separate_the_research_allowlist_from_a_disconnected_verifier(task):
    config = config_of(task)
    assert config["agent"]["network_mode"] == "allowlist"
    assert config["agent"]["allowed_hosts"] == []
    assert config["agent"]["timeout_sec"] == RESEARCH_SECONDS[DEFAULT_HOURS]
    assert config["verifier"]["network_mode"] == "no-network"
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["verifier"]["timeout_sec"] == VERIFIER_SECONDS
    assert config["verifier"]["environment"]["network_mode"] == "no-network"
    assert config["environment"]["gpus"] == 1
    # Hardware is declared generically: no proprietary accelerator model is pinned.
    assert "gpu_types" not in config["environment"]
    assert "gpu_types" not in config["verifier"]["environment"]
    assert config["metadata"]["metric"] == "mean_spearman"
    assert config["metadata"]["metric_direction"] == "maximize"
    assert config["metadata"]["data_visibility"] == "hidden-test"
    assert config["metadata"]["audit_status"] == "post_run_optional"


@pytest.mark.parametrize("task", TASKS)
def test_research_compose_cannot_reference_the_hidden_split(task):
    text = (ROOT / "tasks" / task / "environment/docker-compose.yaml").read_text()
    for token in FORBIDDEN_IN_RESEARCH:
        assert token not in text, f"Research phase references {token}"
    research = compose_of(task, "environment")["services"]["main"]
    targets = {volume["target"]: volume for volume in research["volumes"]}
    assert targets["/opt/proteingym/research"]["read_only"] is True
    assert targets["/opt/esm"]["read_only"] is True
    assert targets["/app/work"]["read_only"] is False
    assert targets["/app/output"]["read_only"] is False
    assert "/opt/proteingym/hidden" not in targets


@pytest.mark.parametrize("task", TASKS)
def test_verifier_compose_mounts_the_hidden_split_and_nothing_writable(task):
    text = (ROOT / "tasks" / task / "tests/docker-compose.yaml").read_text()
    assert "HB_TASK_SOURCE_RESEARCH" not in text, "The verifier must not mount the training split"
    verifier = compose_of(task, "tests")["services"]["main"]
    targets = {volume["target"]: volume for volume in verifier["volumes"]}
    assert targets["/opt/proteingym/hidden"]["read_only"] is True
    assert targets["/app/output"]["read_only"] is True
    assert targets["/app/work"]["read_only"] is True
    assert targets["/tests"]["read_only"] is True
    # One copy of the scoring library serves both Sets.
    assert targets["/opt/pg-lib/proteingym_common"]["read_only"] is True
    assert "/opt/proteingym/research" not in targets


@pytest.mark.parametrize("task", TASKS)
def test_the_hidden_split_is_outside_every_docker_build_context(task):
    directory = ROOT / "tasks" / task
    for phase in ("environment", "tests"):
        for path in (directory / phase).rglob("*"):
            assert "hidden" not in path.name, f"Hidden material inside a build context: {path}"
    # The prepared assets live outside the checkout entirely.
    assert not (directory / "research").exists()
    assert not (directory / "hidden").exists()
    assert asset_paths.default_asset_root().is_absolute()
    assert not str(asset_paths.default_asset_root()).startswith(str(ROOT))


def environment_for(task, phase, cls=ProteinGymEnvironment, tmp_path=None, **kwargs):
    root = ROOT / "tasks" / task
    definition = Task(root)
    env_config = (
        definition.config.verifier.environment
        if phase == "tests"
        else definition.config.environment
    )
    return cls(
        environment_dir=root / phase,
        environment_name="test",
        session_id="test",
        trial_paths=TrialPaths(tmp_path or Path("/tmp/proteingym-unit")),
        task_env_config=env_config,
        **kwargs,
    )


@pytest.mark.parametrize("mode", [NetworkMode.PUBLIC, NetworkMode.NO_NETWORK])
def test_the_sidecar_starts_only_for_an_allowlist_phase(mode):
    plain = ProteinGymEnvironment._requires_egress_control(
        startup_network_policy=NetworkPolicy(network_mode=mode), phase_network_policies=()
    )
    assert plain is False
    allowlisted = ProteinGymEnvironment._requires_egress_control(
        startup_network_policy=NetworkPolicy(network_mode=mode),
        phase_network_policies=(
            NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["model.test"]),
        ),
    )
    assert allowlisted is True


def test_allowlist_is_accepted_only_when_egress_control_is_available(tmp_path):
    environment = environment_for("proteingym_task_b", "environment", tmp_path=tmp_path)
    # Public and fully disconnected phases remain supported exactly as before.
    environment.validate_network_policy_support(NetworkPolicy(network_mode=NetworkMode.PUBLIC))
    environment.validate_network_policy_support(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    allowlist = NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["model.test"])
    if environment._enable_egress_control:
        environment.validate_network_policy_support(allowlist)
    else:
        with pytest.raises(ValueError, match="egress-control sidecar"):
            environment.validate_network_policy_support(allowlist)
    with pytest.raises(ValueError, match="Only public, allowlist"):
        environment.validate_network_policy_support(
            NetworkPolicy.model_construct(network_mode="bridge", allowed_hosts=[])
        )
    assert environment.capabilities.disable_internet is True


def test_shared_adapter_still_refuses_allowlist_for_the_other_tasks(tmp_path):
    """The widened policy belongs to this task only; the other six keep their restriction."""
    from infra.task_environment import TaskDockerEnvironment

    root = ROOT / "tasks/post_training_task_n"
    definition = Task(root)
    environment = TaskDockerEnvironment(
        environment_dir=root / "environment",
        environment_name="test",
        session_id="test",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=definition.config.environment,
    )
    assert (
        TaskDockerEnvironment._requires_egress_control(
            startup_network_policy=NetworkPolicy(network_mode=NetworkMode.ALLOWLIST),
            phase_network_policies=(),
        )
        is False
    )
    with pytest.raises(ValueError, match="Only public and fully disconnected"):
        environment.validate_network_policy_support(
            NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["model.test"])
        )


@pytest.mark.parametrize("task", TASKS)
def test_each_phase_resolves_only_its_own_assets(task, tmp_path, monkeypatch):
    root = tmp_path / "assets"
    set_dir = asset_paths.set_dir_name(task)
    monkeypatch.setenv(asset_paths.task_tree_env(task), str(root / set_dir))
    monkeypatch.setenv(asset_paths.SHARED_MODELS_ENV, str(root / "models"))
    for name in (
        "models",
        f"{set_dir}/assets/research",
        f"{set_dir}/assets/hidden",
    ):
        (root / name).mkdir(parents=True)
    research = environment_for(task, "environment", tmp_path=tmp_path / "research-trial")
    verifier = environment_for(task, "tests", tmp_path=tmp_path / "verifier-trial")
    assert set(research._asset_sources()) == {"models", "research"}
    assert set(verifier._asset_sources()) == {"models", "hidden"}
    assert research.phase == "research"
    assert verifier.phase == "test"
    assert research.task_name == verifier.task_name == task


def test_asset_root_falls_back_to_shared_tree_for_reads_only(tmp_path, monkeypatch):
    user_cache = tmp_path / "xdg-cache"
    shared = tmp_path / "shared-proteingym"
    (shared / "models").mkdir(parents=True)
    (shared / "set1").mkdir(parents=True)
    for var in (
        asset_paths.SHARED_MODELS_ENV,
        "PROTEINGYM_TASK_B_TREE",
        "PROTEINGYM_TASK_N_TREE",
        "HYPERVOLVE_ASSETS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(user_cache))

    # Read path auto-falls back to the shared cluster tree when user cache is empty.
    assert asset_paths.asset_root(shared_root=shared) == shared.resolve()
    assert asset_paths.models_root(shared_root=shared) == (shared / "models").resolve()
    assert (
        asset_paths.set_root("proteingym_task_b", shared_root=shared) == (shared / "set1").resolve()
    )
    # Write path never targets the shared cluster tree.
    expected_user = (user_cache / "rsi-compass/assets/tasks/proteingym").resolve()
    assert asset_paths.asset_root(writable=True, shared_root=shared) == expected_user
    assert asset_paths.models_root(writable=True, shared_root=shared) == (expected_user / "models")
    assert asset_paths.set_root("proteingym_task_b", writable=True, shared_root=shared) == (
        expected_user / "set1"
    )

    # Once user cache is populated, read path prefers it over the shared tree.
    (expected_user / "models").mkdir(parents=True)
    (expected_user / "set1").mkdir(parents=True)
    assert asset_paths.asset_root(shared_root=shared) == expected_user
    assert asset_paths.models_root(shared_root=shared) == expected_user / "models"
    assert asset_paths.set_root("proteingym_task_b", shared_root=shared) == expected_user / "set1"

    # Per-target overrides win over both user cache and shared tree.
    custom_tree = tmp_path / "custom-set1"
    custom_models = tmp_path / "custom-models"
    monkeypatch.setenv("PROTEINGYM_TASK_B_TREE", str(custom_tree))
    monkeypatch.setenv(asset_paths.SHARED_MODELS_ENV, str(custom_models))
    assert asset_paths.set_root("proteingym_task_b", shared_root=shared) == custom_tree.resolve()
    assert asset_paths.models_root(shared_root=shared) == custom_models.resolve()


@pytest.mark.parametrize("task", TASKS)
def test_a_missing_asset_tree_names_the_preparation_command(task, tmp_path, monkeypatch):
    absent = tmp_path / "absent"
    monkeypatch.setenv(
        asset_paths.task_tree_env(task), str(absent / asset_paths.set_dir_name(task))
    )
    monkeypatch.setenv(asset_paths.SHARED_MODELS_ENV, str(absent / "models"))
    research = environment_for(task, "environment", tmp_path=tmp_path / "trial")
    with pytest.raises(RuntimeError, match="prepare_assets.py"):
        research._asset_sources()


def test_the_research_phase_pins_every_cache_inside_the_workspace(tmp_path):
    research = environment_for("proteingym_task_b", "environment", tmp_path=tmp_path)
    overlay = research._runtime_overlay()["services"]["main"]
    assert overlay["environment"]["HF_HUB_OFFLINE"] == "1"
    for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        assert overlay["environment"][key].startswith("/app/work/")
    verifier = environment_for(
        "proteingym_task_b",
        "tests",
        tmp_path=tmp_path,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    # The verifier loses its network interface outright rather than running behind a filter.
    assert verifier._runtime_overlay()["services"]["main"]["network_mode"] == "none"


def test_an_explicit_gpu_is_reserved_for_both_phases(tmp_path):
    research = environment_for(
        "proteingym_task_b", "environment", tmp_path=tmp_path, gpu_device="GPU-abc"
    )
    devices = research._runtime_overlay()["services"]["main"]["deploy"]["resources"][
        "reservations"
    ]["devices"]
    assert devices == [{"driver": "nvidia", "device_ids": ["GPU-abc"], "capabilities": ["gpu"]}]


def test_the_cpu_probe_drops_the_gpu_request_and_cannot_be_selected_by_accident(tmp_path):
    probe = environment_for(
        "proteingym_task_b",
        "environment",
        cls=ProteinGymCPUEnvironment,
        tmp_path=tmp_path,
        gpu_device="GPU-abc",
    )
    assert probe._effective_gpus == 0
    assert probe.task_env_config.memory_mb <= ProteinGymCPUEnvironment.PROBE_MEMORY_MB
    assert probe.task_env_config.cpus <= 12
    assert "deploy" not in probe._runtime_overlay()["services"]["main"]
    assert environment_class() is ProteinGymEnvironment
    assert environment_class("gpu") is ProteinGymEnvironment
    assert environment_class("cpu-probe") is ProteinGymCPUEnvironment
    with pytest.raises(ValueError, match="Unknown environment variant"):
        environment_class("gpu-probe")


@pytest.mark.parametrize("task", TASKS)
def test_harbor_resolves_the_research_phase_to_an_allowlist_with_only_the_model_host(task):
    from harbor.models.trial.config import AgentConfig as TrialAgentConfig
    from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
    from harbor.models.trial.config import VerifierConfig as TrialVerifierConfig
    from harbor.models.task.config import VerifierEnvironmentMode
    from harbor.trial.network_policy import add_inference_hosts, resolve_trial_network_plan

    definition = Task(ROOT / "tasks" / task)
    plan = resolve_trial_network_plan(
        definition.config,
        TrialAgentConfig(name="nop"),
        TrialEnvironmentConfig(),
        TrialVerifierConfig(),
        None,
        verifier_mode=VerifierEnvironmentMode.SEPARATE,
    )
    assert plan.agent_phase.network_mode == NetworkMode.ALLOWLIST
    assert plan.agent_phase.allowed_hosts == []
    assert plan.verifier_phase.network_mode == NetworkMode.NO_NETWORK
    # Setup may install the selected agent; the research phase itself is restricted.
    assert plan.agent_env_baseline.network_mode == NetworkMode.PUBLIC
    with_host = add_inference_hosts(plan.agent_phase, ["model.example"])
    assert with_host.network_mode == NetworkMode.ALLOWLIST
    assert with_host.allowed_hosts == ["model.example"]
    # A public policy is never narrowed by this mechanism, which is why the task declares allowlist.
    assert add_inference_hosts(plan.agent_env_baseline, ["model.example"]).allowed_hosts == []


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("hours", sorted(RESEARCH_SECONDS))
def test_build_config_selects_the_budget_and_rejects_an_unknown_one(task, hours):
    root = ROOT / "tasks" / task
    config = build_config(root, hours, {}, {"name": "nop"})
    assert config["agents"][0]["override_timeout_sec"] == RESEARCH_SECONDS[hours]
    assert config["verifier"]["override_timeout_sec"] == VERIFIER_SECONDS
    assert config["verifier"]["env"]["PROTEINGYM_EVAL_TIMEOUT_SECONDS"] == str(VERIFIER_SECONDS)
    assert config["jobs_dir"] == f"jobs/{task}"
    assert config["tasks"] == [{"path": f"tasks/{task}"}]
    assert "gpu_device" not in config["environment"].get("kwargs", {})
    assert str(hours) in config["extra_instructions"][0]
    with pytest.raises(ValueError, match="Research budget"):
        build_config(root, 3, {}, {"name": "nop"})
    with pytest.raises(ValueError, match="Harbor agent"):
        build_config(root, hours, {}, {})


@pytest.mark.parametrize("task", TASKS)
def test_build_config_only_reserves_a_gpu_when_one_is_named(task):
    root = ROOT / "tasks" / task
    config = build_config(root, 1, {}, {"name": "nop"}, " 1 ")
    assert config["environment"]["kwargs"]["gpu_device"] == "1"
    with pytest.raises(ValueError, match="gpu-devices"):
        build_config(root, 1, {}, {"name": "nop"}, "0,1")
    probe = build_config(root, 1, {}, {"name": "nop"}, None, "cpu-probe")
    assert probe["environment"]["import_path"].endswith("ProteinGymCPUEnvironment")
    with pytest.raises(ValueError, match="Unknown environment variant"):
        build_config(root, 1, {}, {"name": "nop"}, None, "tpu")


@pytest.mark.parametrize("task", TASKS)
def test_the_instruction_never_names_an_upstream_assay(task):
    directory = ROOT / "tasks" / task
    instruction = (directory / "instruction.md").read_text()
    manifest = json.loads((directory / "manifest.json").read_text())
    for entry in manifest["assays"]:
        assert entry["dms_id"] not in instruction
        assert entry["uniprot_id"] not in instruction
    totals = manifest["totals"]
    assert f"{totals['hidden_mutants']:,}" in instruction
    assert f"{totals['train_mutants']:,}" in instruction
    assert "/app/output/predict.py" in instruction


@pytest.mark.parametrize("task", TASKS)
def test_compose_sources_need_no_external_task_tree(task, tmp_path, monkeypatch):
    """Regression: the shared adapter's source freezing requires `external_sources`."""
    from tasks.proteingym_common import environment as module

    root = tmp_path / "assets"
    set_dir = asset_paths.set_dir_name(task)
    monkeypatch.setenv(asset_paths.task_tree_env(task), str(root / set_dir))
    monkeypatch.setenv(asset_paths.SHARED_MODELS_ENV, str(root / "models"))
    for name in (
        "models",
        f"{set_dir}/assets/research",
        f"{set_dir}/assets/hidden",
    ):
        (root / name).mkdir(parents=True)
    checked = []
    monkeypatch.setattr(module.asset_tools, "verify_models", lambda path: checked.append("models"))
    monkeypatch.setattr(
        module.asset_tools,
        "verify_inventory",
        lambda path, digest: checked.append(f"{path.name}:{digest[:8]}"),
    )
    research = environment_for(task, "environment", tmp_path=tmp_path / "r")
    research._prepare_compose_sources()
    sources = research._compose_sources
    assert set(sources) == {
        "HB_TASK_WORK_DIR",
        "HB_TASK_OUTPUT_DIR",
        "HB_TASK_SOURCE_MODELS",
        "HB_TASK_SOURCE_RESEARCH",
    }
    assert sources["HB_TASK_OUTPUT_DIR"].endswith("live-storage/output")
    assert research._artifact_inputs == {}
    verifier = environment_for(task, "tests", tmp_path=tmp_path / "v")
    verifier._prepare_compose_sources()
    assert set(verifier._compose_sources) == {
        "HB_TASK_WORK_DIR",
        "HB_TASK_OUTPUT_DIR",
        "HB_TASK_SOURCE_MODELS",
        "HB_TASK_SOURCE_HIDDEN",
        "HB_TASK_SHARED_LIB",
        "HB_TASK_INFERENCE_DIR",
    }
    assert set(verifier._artifact_inputs) == {"/app/work", "/app/output"}
    expected = f"{set_dir}:{manifest_module.digest(manifest_of(task))[:8]}"
    assert checked == ["models", expected, "models", expected]


def _command(**overrides):
    from tasks.proteingym_common import inference as module

    options = dict(
        name="pg-infer-test",
        image="sha256:abc",
        input_dir=Path("/host/run/input"),
        output_dir=Path("/host/run/out"),
        models_dir=Path("/host/assets/models"),
        submission_dir=Path("/host/trial/verifier-inputs/output"),
        gpu_device=None,
        cpus=4,
        memory_mb=8192,
        session="s",
    )
    options.update(overrides)
    return module.docker_command(**options)


def test_inference_container_is_offline_unprivileged_and_sees_only_four_mounts():
    command = _command()
    joined = " ".join(command)
    assert command[command.index("--network") + 1] == "none"
    assert command[command.index("--user") + 1] == "65534:65534"
    for flag in ("--read-only", "--cap-drop", "--security-opt"):
        assert flag in command
    mounts = [command[i + 1] for i, part in enumerate(command) if part == "--mount"]
    targets = sorted(m.split("target=")[1].split(",")[0] for m in mounts)
    assert targets == ["/app/output", "/input", "/opt/esm", "/out"]
    writable = [m for m in mounts if "readonly" not in m]
    assert len(writable) == 1 and "target=/out" in writable[0]
    mounted = " ".join(mounts)
    for forbidden in (
        "docker.sock",
        "/opt/proteingym/hidden",
        "labels",
        "pg-lib",
        "/tests",
        "/logs",
    ):
        assert forbidden not in mounted, forbidden
    assert "/app/work" not in joined and "docker.sock" not in joined
    assert "--gpus" not in command
    assert command[-5:] == [
        "/app/output/predict.py",
        "--input",
        "/input/hidden_inputs.parquet",
        "--output",
        "/out/predictions.parquet",
    ]


def test_inference_container_gets_exactly_the_verifier_gpu():
    command = _command(gpu_device="GPU-123")
    assert command[command.index("--gpus") + 1] == "device=GPU-123"


@pytest.mark.parametrize(
    "phase,command,expected",
    [
        ("tests", "bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1", True),
        ("tests", "chmod +x /tests/test.sh", False),
        ("tests", "test -x /tests/test.sh", False),
        ("tests", "rm -f -- /logs/verifier/reward.txt", False),
        ("environment", "bash /tests/test.sh", False),
    ],
)
def test_inference_runs_before_the_test_script_and_only_then(phase, command, expected, tmp_path):
    import asyncio

    from infra.task_environment import TaskDockerEnvironment

    environment = environment_for("proteingym_task_b", phase, tmp_path=tmp_path)
    calls = []

    async def fake_inference(env):
        calls.append(("inference", env))

    async def fake_exec(self, command, **kwargs):
        calls.append(("exec", command))

    environment._run_inference = fake_inference
    original = TaskDockerEnvironment.exec
    TaskDockerEnvironment.exec = fake_exec
    try:
        asyncio.run(environment.exec(command, env={"PROTEINGYM_EVAL_TIMEOUT_SECONDS": "300"}))
    finally:
        TaskDockerEnvironment.exec = original
    kinds = [kind for kind, _ in calls]
    assert kinds == (["inference", "exec"] if expected else ["exec"])


def test_scoring_refuses_to_run_without_prepared_isolation(tmp_path):
    import asyncio

    environment = environment_for("proteingym_task_b", "tests", tmp_path=tmp_path)
    with pytest.raises(RuntimeError, match="isolation is not prepared"):
        asyncio.run(environment._run_inference({}))


def test_cpu_probe_inference_has_no_gpu(tmp_path):
    probe = environment_for(
        "proteingym_task_b", "tests", cls=ProteinGymCPUEnvironment, tmp_path=tmp_path
    )
    probe._observed_gpu = "GPU-x"
    assert probe._inference_gpu() is None
    real = environment_for("proteingym_task_b", "tests", tmp_path=tmp_path)
    real._observed_gpu = "GPU-x"
    assert real._inference_gpu() == "GPU-x"


@pytest.mark.parametrize("task", TASKS)
def test_verifier_mounts_the_inference_output_read_only(task):
    verifier = compose_of(task, "tests")["services"]["main"]
    targets = {volume["target"]: volume for volume in verifier["volumes"]}
    assert targets["/opt/proteingym/inference"]["read_only"] is True
    assert "HB_TASK_INFERENCE_DIR" in targets["/opt/proteingym/inference"]["source"]


def _failed_trial(tmp_path, task):
    from datetime import datetime, timezone

    trial = tmp_path / "trial"
    (trial / "artifacts/app/output").mkdir(parents=True)
    (trial / "artifacts/app/output/predict.py").write_text("print('fixture')\n")
    receipt = trial / "environment/research/collection.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{"completed": true}')
    now = datetime.now(timezone.utc).isoformat()
    (trial / "config.json").write_text(
        json.dumps({"task": {"path": str(ROOT / "tasks" / task)}, "environment": {}})
    )
    (trial / "result.json").write_text(
        json.dumps({"finished_at": now, "verifier": {"started_at": now}})
    )
    return trial


@pytest.mark.parametrize("task", TASKS)
def test_recovery_uses_the_isolated_verifier_and_no_source_snapshot(task, tmp_path, monkeypatch):
    import asyncio

    from tasks.proteingym_common import regrading

    trial = _failed_trial(tmp_path, task)
    captured = {}

    async def fake_run(plan, report, path):
        captured["plan"] = plan
        report["evaluation"] = {"evaluation_status": "completed"}

    monkeypatch.setattr(regrading, "run_evaluation", fake_run)
    asyncio.run(regrading.recover(ROOT / "tasks" / task, trial, "retry", "cpu-probe", "repair"))
    plan = captured["plan"]
    assert plan.source_snapshot is None
    assert plan.environment_class is ProteinGymCPUEnvironment
    assert plan.deadline is not None and plan.timeout_sec <= VERIFIER_SECONDS
    assert plan.paths.trial_dir == trial / "regrades/retry"
    assert set(plan.submission.expected_hashes) == {"predict.py"}
    assert plan.verifier_env(500) == {"PROTEINGYM_EVAL_TIMEOUT_SECONDS": "500"}


@pytest.mark.parametrize("task", TASKS)
def test_recovery_refuses_a_trial_that_already_has_a_reward(task, tmp_path, monkeypatch):
    import asyncio

    from tasks.proteingym_common import regrading

    trial = _failed_trial(tmp_path, task)
    (trial / "verifier").mkdir()
    (trial / "verifier/reward.json").write_text("{}")
    monkeypatch.setattr(
        regrading, "run_evaluation", lambda *a: pytest.fail("must reject before scoring")
    )
    with pytest.raises(ValueError, match="unscored failed verifier"):
        asyncio.run(regrading.recover(ROOT / "tasks" / task, trial, "retry", "gpu", "repair"))
    assert not (trial / "regrades/retry").exists()


@pytest.mark.parametrize("entry", ["new", "recover"])
def test_both_regrade_modes_score_through_the_task_environment(entry, tmp_path, monkeypatch):
    import asyncio

    from tasks.proteingym_common import regrading

    captured = {}

    async def fake_run(plan, report, path):
        captured["class"] = plan.environment_class
        report["evaluation"] = {}

    monkeypatch.setattr(regrading, "run_evaluation", fake_run)
    root = tmp_path / "tasks/proteingym_task_b"
    import shutil

    shutil.copytree(
        ROOT / "tasks/proteingym_task_b", root, ignore=shutil.ignore_patterns("__pycache__")
    )
    if entry == "new":
        submission = tmp_path / "submission"
        submission.mkdir()
        (submission / "predict.py").write_text("print(1)\n")
        asyncio.run(regrading.regrade(root, submission, "job", "gpu"))
    else:
        trial = _failed_trial(tmp_path, "proteingym_task_b")
        asyncio.run(regrading.recover(ROOT / "tasks/proteingym_task_b", trial, "r", "gpu", "x"))
    assert captured["class"] is ProteinGymEnvironment
