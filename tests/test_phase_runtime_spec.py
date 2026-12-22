"""Equivalence and backend-agnostic PhaseRuntimeSpec contracts across all task families."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from harbor.environments.base import BaseEnvironment, EnvironmentCapabilities, ExecResult
from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.environments.factory import EnvironmentFactory
from harbor.environments.options import EnvironmentOptions
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from evolution.search.mutator import SearchEvolutionTaskMixin
from evolution.skills_evolve.environment import EvolutionEnvironment, EvolutionTaskMixin
from infra.task_environment import (
    COMPOSED_ENVIRONMENT_IMPORT_PATH,
    RUNTIME_RECEIPT_NAME,
    ComposedTaskEnvironment,
    GpuSpec,
    PhaseRuntimeSpec,
    RuntimeMount,
    TaskDockerEnvironment,
    TaskEnvironmentMixin,
    combine_options_models,
    compose_task_environment,
    render_compose_overlay,
    resolve_phase_mounts,
)
from tasks.dualbrain_harness_task_b.environment import ResearchEnvironment, ResearchTaskMixin
from tasks.dualbrain_harness_task_n.environment import (
    CUAEnvironment,
    CUAOptions,
    CUATaskMixin,
    CUATaskOptions,
)
from tasks.jev_rsi_common.environment import (
    JEVEnvironment,
    JEVOptions,
    JEVTaskMixin,
    JEVTaskOptions,
)
from tasks.post_training_common.environment import (
    PTBEnvironment,
    PTBOptions,
    PTBTaskMixin,
    PTBTaskOptions,
)
from tasks.proteingym_common.environment import (
    ProteinGymCPUEnvironment,
    ProteinGymCPUTaskMixin,
    ProteinGymEnvironment,
    ProteinGymOptions,
    ProteinGymTaskMixin,
    ProteinGymTaskOptions,
)
from tasks.terminus2opt_common.environment import (
    Terminus2OptOptions,
    Terminus2OptTaskOptions,
)
from tasks.terminus2opt_common.spec import OUTER_BASE_IMAGE
from tasks.terminus2opt_task_b.environment import TaskMixin as T2OptBTaskMixin

ROOT = Path(__file__).resolve().parents[1]


def _make_docker_env(import_path, task_dir, phase_dir, tmp_path, *, network_mode, **kwargs):
    package = Task(task_dir)
    env_cfg = (
        package.config.environment
        if phase_dir == "environment"
        else package.config.verifier.environment
    )
    policy = NetworkPolicy(
        network_mode=network_mode,
        allowed_hosts=["api.example.test"] if network_mode == NetworkMode.ALLOWLIST else [],
    )
    return EnvironmentFactory.create_environment_from_import_path(
        import_path,
        environment_dir=task_dir / phase_dir,
        environment_name="spec-equivalence",
        session_id="spec-equivalence",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=env_cfg,
        network_policy=policy,
        **kwargs,
    )


@pytest.mark.parametrize("task_name", ["post_training_task_b", "post_training_task_n"])
@pytest.mark.parametrize(
    ("phase_dir", "network_mode", "gpu_device"),
    [
        ("environment", NetworkMode.PUBLIC, None),
        ("environment", NetworkMode.PUBLIC, "GPU-ptb-0"),
        ("tests", NetworkMode.NO_NETWORK, None),
        ("tests", NetworkMode.NO_NETWORK, "GPU-ptb-0"),
    ],
)
def test_ptb_docker_overlay_equivalence(task_name, phase_dir, network_mode, gpu_device, tmp_path):
    env = _make_docker_env(
        f"tasks.{task_name}.environment:PTBEnvironment",
        ROOT / "tasks" / task_name,
        phase_dir,
        tmp_path,
        network_mode=network_mode,
        gpu_device=gpu_device,
    )
    assert isinstance(env, PTBEnvironment)
    expected_main = {}
    if network_mode == NetworkMode.NO_NETWORK:
        expected_main["network_mode"] = "none"
    if gpu_device is not None:
        expected_main["deploy"] = {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "device_ids": [gpu_device],
                            "capabilities": ["gpu"],
                        }
                    ]
                }
            }
        }
    if phase_dir == "environment":
        expected_main["environment"] = {
            "HF_HOME": "/app/work/.cache/huggingface",
            "HF_DATASETS_CACHE": "/app/work/.cache/huggingface/datasets",
        }
    assert env._runtime_overlay() == {"services": {"main": expected_main}}


@pytest.mark.parametrize("task_name", ["jev_rsi_task_b", "jev_rsi_task_n"])
@pytest.mark.parametrize(
    ("phase_dir", "network_mode", "kwargs", "expected_request"),
    [
        (
            "environment",
            NetworkMode.PUBLIC,
            {},
            {"driver": "nvidia", "capabilities": ["gpu"], "count": 1},
        ),
        (
            "environment",
            NetworkMode.PUBLIC,
            {"hours": 1, "gpus": 2, "gpu_devices": "GPU-a,GPU-b"},
            {"driver": "nvidia", "capabilities": ["gpu"], "device_ids": ["GPU-a", "GPU-b"]},
        ),
        (
            "tests",
            NetworkMode.NO_NETWORK,
            {"hours": 1, "gpus": 2, "gpu_devices": "GPU-a,GPU-b"},
            {"driver": "nvidia", "capabilities": ["gpu"], "device_ids": ["GPU-a", "GPU-b"]},
        ),
        (
            "tests",
            NetworkMode.NO_NETWORK,
            {
                "hours": 1,
                "gpu_devices": "GPU-only",
                "recovery_resources": {
                    "research_seconds": 3600,
                    "gpus": 1,
                    "cpus": 12.0,
                    "memory_mb": 153600,
                },
            },
            {"driver": "nvidia", "capabilities": ["gpu"], "device_ids": ["GPU-only"]},
        ),
    ],
)
def test_jev_docker_overlay_equivalence(
    task_name, phase_dir, network_mode, kwargs, expected_request, tmp_path
):
    env = _make_docker_env(
        f"tasks.{task_name}.environment:JEVEnvironment",
        ROOT / "tasks" / task_name,
        phase_dir,
        tmp_path,
        network_mode=network_mode,
        **kwargs,
    )
    assert isinstance(env, JEVEnvironment)
    cache = "/app/work/.cache" if phase_dir == "environment" else "/tmp/jev-cache"
    expected_main = {
        "deploy": {"resources": {"reservations": {"devices": [expected_request]}}},
        "environment": {
            "JEV_HOURS": str(env.hours),
            "JEV_RESEARCH_SECONDS": str(env.research_seconds),
            "NUM_GPUS": str(env.expected_gpus),
            "HF_HOME": cache + "/huggingface",
            "XDG_CACHE_HOME": cache,
        },
    }
    if network_mode == NetworkMode.NO_NETWORK:
        expected_main["network_mode"] = "none"
    assert env._runtime_overlay() == {"services": {"main": expected_main}}


def test_jev_verifier_rejects_public_network(tmp_path):
    env = _make_docker_env(
        "tasks.jev_rsi_task_b.environment:JEVEnvironment",
        ROOT / "tasks/jev_rsi_task_b",
        "tests",
        tmp_path,
        network_mode=NetworkMode.PUBLIC,
        hours=3,
    )
    with pytest.raises(ValueError, match="JEV verifier must be disconnected"):
        env._runtime_overlay()


@pytest.mark.parametrize("task_name", ["proteingym_task_b", "proteingym_task_n"])
@pytest.mark.parametrize(
    ("import_path", "phase_dir", "network_mode", "gpu_device", "expect_deploy"),
    [
        (
            "tasks.proteingym_common.environment:ProteinGymEnvironment",
            "environment",
            NetworkMode.ALLOWLIST,
            "GPU-pg-0",
            True,
        ),
        (
            "tasks.proteingym_common.environment:ProteinGymEnvironment",
            "tests",
            NetworkMode.NO_NETWORK,
            "GPU-pg-0",
            True,
        ),
        (
            "tasks.proteingym_common.environment:ProteinGymCPUEnvironment",
            "environment",
            NetworkMode.ALLOWLIST,
            "GPU-pg-0",
            False,
        ),
        (
            "tasks.proteingym_common.environment:ProteinGymCPUEnvironment",
            "tests",
            NetworkMode.NO_NETWORK,
            "GPU-pg-0",
            False,
        ),
    ],
)
def test_proteingym_docker_overlay_equivalence(
    task_name, import_path, phase_dir, network_mode, gpu_device, expect_deploy, tmp_path
):
    with patch.object(
        ProteinGymEnvironment, "validate_network_policy_support", lambda self, *a, **kw: None
    ):
        env = _make_docker_env(
            import_path,
            ROOT / "tasks" / task_name,
            phase_dir,
            tmp_path,
            network_mode=network_mode,
            gpu_device=gpu_device,
        )
    if expect_deploy:
        assert type(env) is ProteinGymEnvironment
    else:
        assert isinstance(env, ProteinGymCPUEnvironment)
    expected_main = {}
    if network_mode == NetworkMode.NO_NETWORK:
        expected_main["network_mode"] = "none"
    if expect_deploy:
        expected_main["deploy"] = {
            "resources": {
                "reservations": {
                    "devices": [
                        {
                            "driver": "nvidia",
                            "device_ids": [gpu_device],
                            "capabilities": ["gpu"],
                        }
                    ]
                }
            }
        }
    if phase_dir == "environment":
        expected_main["environment"] = {
            "HF_HOME": "/app/work/.cache/huggingface",
            "TORCH_HOME": "/app/work/.cache/torch",
            "XDG_CACHE_HOME": "/app/work/.cache",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    assert env._runtime_overlay() == {"services": {"main": expected_main}}


@pytest.mark.parametrize("phase_dir", ["environment", "tests"])
def test_dualbrain_b_docker_overlay_equivalence(phase_dir, tmp_path):
    env = _make_docker_env(
        "tasks.dualbrain_harness_task_b.environment:ResearchEnvironment",
        ROOT / "tasks/dualbrain_harness_task_b",
        phase_dir,
        tmp_path,
        network_mode=NetworkMode.PUBLIC,
    )
    assert isinstance(env, ResearchEnvironment)
    phase = "research" if phase_dir == "environment" else "test"
    assert env._runtime_overlay() == {
        "services": {
            "main": {
                "environment": {
                    "SLOW_BRAIN_MODEL": "glm-5.3-flash",
                    "RESEARCH_PHASE": phase,
                    "XDG_CACHE_HOME": "/app/work/.cache"
                    if phase == "research"
                    else "/tmp/research-cache",
                }
            }
        }
    }

    disconnected = _make_docker_env(
        "tasks.dualbrain_harness_task_b.environment:ResearchEnvironment",
        ROOT / "tasks/dualbrain_harness_task_b",
        phase_dir,
        tmp_path / "offline",
        network_mode=NetworkMode.NO_NETWORK,
    )
    with pytest.raises(ValueError, match="declared model services"):
        disconnected._runtime_overlay()


@pytest.mark.parametrize("phase_dir", ["environment", "tests"])
def test_dualbrain_n_docker_overlay_equivalence(phase_dir, tmp_path):
    env = _make_docker_env(
        "tasks.dualbrain_harness_task_n.environment:CUAEnvironment",
        ROOT / "tasks/dualbrain_harness_task_n",
        phase_dir,
        tmp_path,
        network_mode=NetworkMode.PUBLIC,
        instances=(30, 32),
    )
    assert isinstance(env, CUAEnvironment)
    phase = "research" if phase_dir == "environment" else "test"
    digest = hashlib.sha256(str((tmp_path / "trial").resolve()).encode()).hexdigest()[:12]
    assert env._runtime_overlay() == {
        "services": {
            "main": {
                "environment": {
                    "SLOW_BRAIN_MODEL": "glm-5.3-flash",
                    "WA_SITES_MODE": "docker",
                    "CUA_SITE_NAMESPACE": f"cua-{digest}-{phase}",
                    "HIDDEN_INSTANCES": "30 32",
                    "CUA_ALLOWED": "0 1 2 3" if phase == "research" else "30 32",
                    "CUA_PHASE": phase,
                }
            }
        }
    }

    disconnected = _make_docker_env(
        "tasks.dualbrain_harness_task_n.environment:CUAEnvironment",
        ROOT / "tasks/dualbrain_harness_task_n",
        phase_dir,
        tmp_path / "offline",
        network_mode=NetworkMode.NO_NETWORK,
    )
    with pytest.raises(ValueError, match="public network access"):
        disconnected._runtime_overlay()


@pytest.mark.parametrize("task_name", ["terminus2opt_task_b", "terminus2opt_task_n"])
@pytest.mark.parametrize(
    ("phase_dir", "network_mode", "expected_wait"),
    [
        ("environment", NetworkMode.PUBLIC, "1234"),
        ("tests", NetworkMode.NO_NETWORK, "567"),
    ],
)
def test_terminus2opt_docker_overlay_equivalence(
    task_name, phase_dir, network_mode, expected_wait, tmp_path
):
    env = _make_docker_env(
        f"tasks.{task_name}.environment:TaskEnvironment",
        ROOT / "tasks" / task_name,
        phase_dir,
        tmp_path,
        network_mode=network_mode,
        research_seconds=1234,
        final_seconds=567,
    )
    expected_main = {
        "environment": {"HB_T2OPT_WAIT_SEC": expected_wait},
        "build": {"args": {"HB_T2OPT_BASE": OUTER_BASE_IMAGE}},
    }
    if network_mode == NetworkMode.NO_NETWORK:
        expected_main["network_mode"] = "none"
    assert env._runtime_overlay() == {"services": {"main": expected_main}}


@pytest.mark.parametrize(
    "policy",
    [
        NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["127.0.0.1"]),
    ],
)
def test_evolution_docker_overlay_equivalence(policy, tmp_path):
    task_dir = tmp_path / "evo"
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "environment/Dockerfile").write_text("FROM scratch\n")
    env = EvolutionEnvironment(
        environment_dir=task_dir / "environment",
        environment_name="evo-spec",
        session_id="evo-spec",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=4096),
        network_policy=policy,
    )
    assert env._runtime_overlay() == {"services": {"main": {"network_mode": "none"}}}


class _FakeRemoteBase:
    """Minimal non-Docker Harbor-like base environment for verifying TaskMixin composition."""

    def __init__(
        self,
        *,
        environment_dir,
        trial_paths,
        task_env_config=None,
        network_policy=None,
        override_cpus=None,
        override_memory_mb=None,
        override_gpus=None,
        **kwargs,
    ):
        self.environment_dir = Path(environment_dir)
        self.trial_paths = trial_paths
        self.task_env_config = task_env_config or EnvironmentConfig(cpus=4, memory_mb=8192)
        self.network_policy = network_policy or NetworkPolicy(network_mode=NetworkMode.PUBLIC)
        self._override_cpus = override_cpus
        self._override_memory_mb = override_memory_mb
        self._override_gpus = override_gpus
        self.extra_kwargs = kwargs
        self.started = False
        self.exec_calls = []

    async def start(self, force_build=False):
        self.started = True

    async def exec(self, command, **kwargs):
        self.exec_calls.append(command)
        if "shared-inputs.json" in command:
            return SimpleNamespace(return_code=0, stdout='{"ok": true}\n', stderr="")
        if "nvidia-smi" in command:
            return SimpleNamespace(return_code=0, stdout="NVIDIA H100, GPU-remote-0\n", stderr="")
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def stop(self, delete=True):
        pass


def test_task_options_are_docker_free_while_docker_options_preserve_compatibility():
    pairs = [
        (PTBTaskOptions, PTBOptions),
        (JEVTaskOptions, JEVOptions),
        (ProteinGymTaskOptions, ProteinGymOptions),
        (CUATaskOptions, CUAOptions),
        (Terminus2OptTaskOptions, Terminus2OptOptions),
    ]
    for task_options, docker_options in pairs:
        assert issubclass(task_options, EnvironmentOptions)
        assert not issubclass(task_options, DockerOptions)
        assert issubclass(docker_options, task_options)
        assert issubclass(docker_options, DockerOptions)


def test_resolve_phase_mounts_handles_subpaths_context_dir_and_strict_mode():
    ptb_tests = ROOT / "tasks/post_training_task_b/tests"
    mounts = resolve_phase_mounts(
        ptb_tests,
        {
            "HB_TASK_SOURCE_TREE": "/frozen/tree",
            "HB_TASK_SOURCE_EVAL_TOOLS": "/frozen/eval-tools",
            "HB_TASK_SOURCE_MODELS": "/shared/models",
            "HB_TASK_SOURCE_DATASETS": "/shared/datasets",
            "HB_TASK_WORK_DIR": "/trial/verifier-inputs/work",
            "HB_TASK_OUTPUT_DIR": "/trial/verifier-inputs/output",
        },
        strict=True,
    )
    by_target = {mount.target: mount for mount in mounts}
    assert by_target["/opt/task-tree/assets/infer"] == RuntimeMount(
        source="/frozen/tree/assets/infer",
        target="/opt/task-tree/assets/infer",
        read_only=True,
    )
    assert by_target["/opt/task-tree/assets/eval"] == RuntimeMount(
        source="/frozen/tree/assets/eval",
        target="/opt/task-tree/assets/eval",
        read_only=True,
    )
    assert by_target["/tests"] == RuntimeMount(
        source=str(ptb_tests.resolve()),
        target="/tests",
        read_only=True,
    )
    with pytest.raises(KeyError):
        resolve_phase_mounts(ptb_tests, {"HB_TASK_WORK_DIR": "/trial/work"}, strict=True)


def test_ptb_task_mixin_runs_on_non_docker_backend_and_records_spec(tmp_path, monkeypatch):
    class RemotePTB(PTBTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        BACKEND_NAME = "mock-remote"

    assert not issubclass(RemotePTB, DockerEnvironment)
    models = tmp_path / "models"
    datasets = tmp_path / "datasets"
    models.mkdir()
    datasets.mkdir()
    monkeypatch.setenv("PTB_SHARED_MODELS", str(models))
    monkeypatch.setenv("PTB_SHARED_DATASETS", str(datasets))
    monkeypatch.setattr(
        TaskEnvironmentMixin,
        "_prepare_base_sources",
        lambda self: {
            "HB_TASK_SOURCE_TREE": str(tmp_path / "frozen/tree"),
            "HB_TASK_SOURCE_EVAL_TOOLS": str(tmp_path / "frozen/eval_tools"),
            "HB_TASK_WORK_DIR": str(tmp_path / "trial/live-storage/work"),
            "HB_TASK_OUTPUT_DIR": str(tmp_path / "trial/live-storage/output"),
        },
    )

    env = RemotePTB(
        environment_dir=ROOT / "tasks/post_training_task_b/environment",
        trial_paths=TrialPaths(tmp_path / "trial"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        gpu_device="GPU-remote-0",
    )
    asyncio.run(env.start())
    assert env.started is True
    spec = env._phase_spec
    assert isinstance(spec, PhaseRuntimeSpec)
    assert spec.phase == "research"
    assert spec.gpu == GpuSpec(device_ids=("GPU-remote-0",))
    assert spec.env == {
        "HF_HOME": "/app/work/.cache/huggingface",
        "HF_DATASETS_CACHE": "/app/work/.cache/huggingface/datasets",
    }
    mount_targets = {m.target for m in spec.mounts}
    assert {
        "/opt/models",
        "/opt/datasets",
        "/opt/task-tree/assets/infer",
        "/app/work",
        "/app/output",
    } <= mount_targets
    receipt = json.loads(
        (tmp_path / "trial/environment/research" / RUNTIME_RECEIPT_NAME).read_text()
    )
    assert receipt["backend"] == "mock-remote"
    assert receipt["device_requests"] == [
        {"driver": "nvidia", "capabilities": ["gpu"], "device_ids": ["GPU-remote-0"]}
    ]
    assert {m["target"] for m in receipt["mounts"]} == mount_targets


def test_other_task_mixins_build_phase_specs_without_docker(tmp_path):
    class RemoteJEV(JEVTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemotePG(ProteinGymTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemotePGCPU(ProteinGymCPUTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemoteResearch(ResearchTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemoteCUA(CUATaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemoteT2Opt(T2OptBTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        pass

    class RemoteEvo(EvolutionTaskMixin, TaskEnvironmentMixin, _FakeRemoteBase):
        BACKEND_NAME = "mock-remote"

    for cls in (
        RemoteJEV,
        RemotePG,
        RemotePGCPU,
        RemoteResearch,
        RemoteCUA,
        RemoteT2Opt,
        RemoteEvo,
    ):
        assert not issubclass(cls, DockerEnvironment)

    jev = RemoteJEV(
        environment_dir=ROOT / "tasks/jev_rsi_task_b/tests",
        trial_paths=TrialPaths(tmp_path / "jev"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        hours=1,
        gpus=2,
        gpu_devices="GPU-1,GPU-2",
    )
    jev_spec = jev._build_phase_spec()
    assert jev_spec.gpu == GpuSpec(device_ids=("GPU-1", "GPU-2"))
    assert jev_spec.env["NUM_GPUS"] == "2"
    assert jev_spec.network_mode == NetworkMode.NO_NETWORK
    assert jev._override_gpus == 2

    pg = RemotePG(
        environment_dir=ROOT / "tasks/proteingym_task_b/environment",
        trial_paths=TrialPaths(tmp_path / "pg"),
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["api.example.test"]
        ),
        gpu_device="GPU-pg-0",
    )
    assert pg.USES_EXTERNAL_TASK_SOURCES is False
    assert pg._build_phase_spec().gpu == GpuSpec(device_ids=("GPU-pg-0",))

    pg_cpu = RemotePGCPU(
        environment_dir=ROOT / "tasks/proteingym_task_b/environment",
        trial_paths=TrialPaths(tmp_path / "pg-cpu"),
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["api.example.test"]
        ),
        gpu_device="GPU-pg-0",
    )
    assert pg_cpu._build_phase_spec().gpu is None
    assert "deploy" not in render_compose_overlay(pg_cpu._build_phase_spec())["services"]["main"]

    research = RemoteResearch(
        environment_dir=ROOT / "tasks/dualbrain_harness_task_b/environment",
        trial_paths=TrialPaths(tmp_path / "db-b"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
    )
    assert research._build_phase_spec().env["RESEARCH_PHASE"] == "research"

    cua = RemoteCUA(
        environment_dir=ROOT / "tasks/dualbrain_harness_task_n/tests",
        trial_paths=TrialPaths(tmp_path / "db-n"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        instances=(31, 33),
    )
    assert cua._build_phase_spec().env["CUA_ALLOWED"] == "31 33"

    t2opt = RemoteT2Opt(
        environment_dir=ROOT / "tasks/terminus2opt_task_b/tests",
        trial_paths=TrialPaths(tmp_path / "t2opt"),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        final_seconds=789,
    )
    t2_spec = t2opt._build_phase_spec()
    assert t2opt.USES_EXTERNAL_TASK_SOURCES is False
    assert t2_spec.env == {"HB_T2OPT_WAIT_SEC": "789"}
    assert t2_spec.build_args == {"HB_T2OPT_BASE": OUTER_BASE_IMAGE}

    evo_task = tmp_path / "evo-task"
    (evo_task / "environment").mkdir(parents=True)
    evo = RemoteEvo(
        environment_dir=evo_task / "environment",
        trial_paths=TrialPaths(tmp_path / "evo-trial"),
        network_policy=NetworkPolicy(
            network_mode=NetworkMode.ALLOWLIST, allowed_hosts=["127.0.0.1"]
        ),
    )
    evo_spec = evo._build_phase_spec()
    assert evo_spec.force_no_network is True
    assert render_compose_overlay(evo_spec) == {"services": {"main": {"network_mode": "none"}}}


class _FakeHarborBackendOptions(EnvironmentOptions):
    modal_app: str = "default-app"
    retries: int = 1


class _FakeHarborRemoteBackend(BaseEnvironment):
    """Concrete non-Docker Harbor BaseEnvironment for verifying dynamic composition."""

    BACKEND_NAME = "fake-harbor-remote"
    options_model = _FakeHarborBackendOptions
    preflight_calls: list[dict | None] = []

    def __init__(self, *args, modal_app="default-app", retries=1, **kwargs):
        self.modal_app = modal_app
        self.retries = retries
        self.started = False
        self.exec_calls = []
        super().__init__(*args, modal_app=modal_app, retries=retries, **kwargs)

    @staticmethod
    def type() -> str:
        return "fake-harbor-remote"

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(gpus=True, disable_internet=True)

    @classmethod
    def preflight(cls, kwargs=None):
        super().preflight(kwargs=kwargs)
        cls.preflight_calls.append(dict(kwargs) if kwargs is not None else None)

    def _validate_definition(self):
        pass

    async def start(self, force_build: bool = False):
        self.started = True

    async def stop(self, delete: bool = True):
        pass

    async def exec(self, command: str, cwd=None, env=None, timeout_sec=None, user=None):
        self.exec_calls.append(command)
        if "shared-inputs.json" in command:
            return ExecResult(return_code=0, stdout='{"ok": true}\n', stderr="")
        if "nvidia-smi" in command:
            return ExecResult(return_code=0, stdout="NVIDIA H100, GPU-composed-0\n", stderr="")
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upload_file(self, source_path, target_path: str):
        pass

    async def upload_dir(self, source_dir, target_dir: str):
        pass

    async def download_file(self, source_path: str, target_path):
        pass

    async def download_dir(self, source_dir: str, target_dir):
        pass

    async def is_dir(self, path: str) -> bool:
        return True

    async def is_file(self, path: str) -> bool:
        return True


def test_composed_task_environment_integrates_with_harbor_factory(tmp_path, monkeypatch):
    _FakeHarborRemoteBackend.preflight_calls.clear()
    backend_ref = f"{__name__}:_FakeHarborRemoteBackend"
    mixin_ref = "tasks.post_training_task_b.environment:PTBTaskMixin"

    trial_env_cfg = TrialEnvironmentConfig(
        import_path=COMPOSED_ENVIRONMENT_IMPORT_PATH,
        kwargs={
            "task_mixin": mixin_ref,
            "backend_base": backend_ref,
            "gpu_device": "GPU-composed-0",
            "modal_app": "rsi-test",
            "retries": 3,
        },
    )
    EnvironmentFactory.validate_options(trial_env_cfg)
    EnvironmentFactory.run_preflight(
        type=None,
        import_path=trial_env_cfg.import_path,
        kwargs=trial_env_cfg.kwargs,
    )
    assert _FakeHarborRemoteBackend.preflight_calls == [
        {"gpu_device": "GPU-composed-0", "modal_app": "rsi-test", "retries": 3}
    ]

    bad_cfg = TrialEnvironmentConfig(
        import_path=COMPOSED_ENVIRONMENT_IMPORT_PATH,
        kwargs={
            "task_mixin": mixin_ref,
            "backend_base": backend_ref,
            "unknown_option": 42,
        },
    )
    with pytest.raises(ValueError):
        EnvironmentFactory.validate_options(bad_cfg)

    models = tmp_path / "models"
    datasets = tmp_path / "datasets"
    models.mkdir()
    datasets.mkdir()
    monkeypatch.setenv("PTB_SHARED_MODELS", str(models))
    monkeypatch.setenv("PTB_SHARED_DATASETS", str(datasets))
    monkeypatch.setattr(
        TaskEnvironmentMixin,
        "_prepare_base_sources",
        lambda self: {
            "HB_TASK_SOURCE_TREE": str(tmp_path / "frozen/tree"),
            "HB_TASK_SOURCE_EVAL_TOOLS": str(tmp_path / "frozen/eval_tools"),
            "HB_TASK_WORK_DIR": str(tmp_path / "trial/live-storage/work"),
            "HB_TASK_OUTPUT_DIR": str(tmp_path / "trial/live-storage/output"),
        },
    )

    package = Task(ROOT / "tasks/post_training_task_b")
    env = EnvironmentFactory.create_environment_from_config(
        trial_env_cfg,
        environment_dir=ROOT / "tasks/post_training_task_b/environment",
        environment_name="composed-ptb",
        session_id="composed-ptb",
        trial_paths=TrialPaths(tmp_path / "trial"),
        task_env_config=package.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
    )
    assert type(env) is not ComposedTaskEnvironment
    assert isinstance(env, PTBTaskMixin)
    assert isinstance(env, TaskEnvironmentMixin)
    assert isinstance(env, _FakeHarborRemoteBackend)
    assert not isinstance(env, DockerEnvironment)
    assert env.gpu_device == "GPU-composed-0"
    assert env.modal_app == "rsi-test"
    assert env.retries == 3

    asyncio.run(env.start())
    assert env.started is True
    assert env._phase_spec.gpu == GpuSpec(device_ids=("GPU-composed-0",))
    receipt = json.loads(
        (tmp_path / "trial/environment/research" / RUNTIME_RECEIPT_NAME).read_text()
    )
    assert receipt["backend"] == "fake-harbor-remote"


def test_compose_task_environment_guards_and_docker_equivalence(tmp_path):
    composed_docker = compose_task_environment(PTBTaskMixin, TaskDockerEnvironment)
    assert issubclass(composed_docker, PTBTaskMixin)
    assert issubclass(composed_docker, TaskDockerEnvironment)
    assert "gpu_device" in composed_docker.options_model.model_fields
    assert "keep_containers" in composed_docker.options_model.model_fields
    assert combine_options_models(PTBTaskOptions, PTBOptions) is PTBOptions

    with pytest.raises(ValueError, match="ComposedTaskEnvironment"):
        compose_task_environment(PTBTaskMixin, ComposedTaskEnvironment)
    with pytest.raises(TypeError, match="BaseEnvironment"):
        compose_task_environment(PTBTaskMixin, object)
    with pytest.raises(ValueError, match="task_mixin"):
        ComposedTaskEnvironment.parse_options(
            {"backend_base": f"{__name__}:_FakeHarborRemoteBackend"}
        )

    # SearchEvolutionTaskMixin runs output mode normalization without DockerEnvironment.
    composed_search = compose_task_environment(SearchEvolutionTaskMixin, _FakeHarborRemoteBackend)
    assert not issubclass(composed_search, DockerEnvironment)
    evo_task = tmp_path / "search-task"
    (evo_task / "environment").mkdir(parents=True)
    env = composed_search(
        environment_dir=evo_task / "environment",
        environment_name="search-remote",
        session_id="search-remote",
        trial_paths=TrialPaths(tmp_path / "search-trial"),
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=4096),
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    result = asyncio.run(env._collect_research())
    assert result.return_code == 0
    assert any("os.chmod" in cmd for cmd in env.exec_calls)
