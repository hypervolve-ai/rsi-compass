"""Harbor Docker adapter for the ProteinGym tasks: phase-separated assets and allowlist egress.

Two things distinguish this adapter from the repository's shared `TaskDockerEnvironment`:

* **Phase-separated science assets.** The visible training split and the open language models are
  mounted into the research container; the hidden features and labels are resolved only for the
  verifier. The hidden paths are never placed in the research phase's Compose variables at all, so a
  research container cannot reference them even if its Compose file were edited.
* **Allowlist egress.** The research phase runs with Harbor's native egress-control sidecar
  (`network_mode = "allowlist"`), which installs deny-all netfilter rules and permits only the
  configured model endpoint. The shared adapter deliberately supports only `public` and
  `no-network`; this subclass widens that for its own tasks without changing the shared behaviour
  the other tasks rely on.

The verifier keeps the stronger `no-network` guarantee: its container has no network interface at
all rather than a filtered one.
"""

import asyncio
import json
import os
from pathlib import Path

from harbor.environments.docker.docker import DockerEnvironment, DockerOptions
from harbor.models.task.config import NetworkMode

from infra.task_environment import TaskDockerEnvironment

from . import assets as asset_tools
from . import inference
from . import manifest as manifest_module
from . import paths as asset_paths
from .launcher import VERIFIER_SECONDS

RESEARCH_SOURCES = ("models", "research")
VERIFIER_SOURCES = ("models", "hidden")
SHARED_LIBRARY_VARIABLE = "HB_TASK_SHARED_LIB"
INFERENCE_VARIABLE = "HB_TASK_INFERENCE_DIR"
TEST_SCRIPT = "/tests/test.sh"
BUDGET_VARIABLE = "PROTEINGYM_EVAL_TIMEOUT_SECONDS"


class ProteinGymOptions(DockerOptions):
    gpu_device: str | None = None


class ProteinGymEnvironment(TaskDockerEnvironment):
    """Mount the prepared assets for the current phase and allow allowlist egress."""

    options_model = ProteinGymOptions
    COLLECT_COMMAND = "python3 /opt/finish_research.py"

    def __init__(self, *args, gpu_device=None, **kwargs):
        self.gpu_device = gpu_device
        self._observed_gpu = None
        self._inference_dir = None
        self._asset_dirs = {}
        self._task_manifest = None
        super().__init__(*args, gpu_device=gpu_device, **kwargs)

    @property
    def task_name(self) -> str:
        return self.environment_dir.parent.name

    @staticmethod
    def _requires_egress_control(startup_network_policy, phase_network_policies, **kwargs):
        """Start the sidecar only for allowlist phases.

        A `no-network` phase stays on Compose's `network_mode: none`, which removes the interface
        instead of filtering it. Enabling the sidecar there would replace a physical guarantee with
        a rule set.
        """
        policies = [startup_network_policy, *phase_network_policies]
        return any(policy.network_mode == NetworkMode.ALLOWLIST for policy in policies)

    @property
    def capabilities(self):
        # `no-network` is enforced through Compose even when the sidecar is not running.
        return super().capabilities.model_copy(update={"disable_internet": True})

    def validate_network_policy_support(self, network_policy=None):
        policy = network_policy or self.network_policy
        if policy.network_mode == NetworkMode.ALLOWLIST:
            if not self._enable_egress_control:
                raise ValueError(
                    "This task's research phase needs Harbor's egress-control sidecar, which "
                    "requires a Linux container host with NET_ADMIN and the kernel's netfilter "
                    "support. Run the research phase on such a host, or run the verifier-only "
                    "entry points."
                )
            # Delegate to Harbor's own allowlist validation, bypassing the shared adapter's
            # deliberate public/no-network restriction.
            DockerEnvironment.validate_network_policy_support(self, policy)
            return
        if policy.network_mode not in (NetworkMode.PUBLIC, NetworkMode.NO_NETWORK):
            raise ValueError(
                "Only public, allowlist and fully disconnected containers are supported"
            )

    @property
    def task_manifest(self) -> dict:
        """The frozen assay list of the task version being run."""
        if self._task_manifest is None:
            path = self.environment_dir.parent / "manifest.json"
            self._task_manifest = manifest_module.load(path)
        return self._task_manifest

    def _set_root(self) -> Path:
        return asset_paths.set_root(self.task_name, self.task_manifest["scope"]["version"])

    def _asset_sources(self) -> dict[str, Path]:
        """Resolve only the asset roots this phase is allowed to see."""
        root = asset_paths.asset_root()
        task = self._set_root()
        wanted = VERIFIER_SOURCES if self.phase == "test" else RESEARCH_SOURCES
        available = {
            "models": root / asset_paths.MODELS_DIR,
            "research": task / "research",
            "hidden": task / "hidden",
        }
        resolved = {}
        for name in wanted:
            path = available[name]
            if not path.is_dir():
                raise RuntimeError(
                    f"Prepared asset directory is missing: {path}\n"
                    f"Run tasks/{self.task_name}/prepare_assets.py first."
                )
            resolved[name] = path.resolve()
        return resolved

    def _prepare_compose_sources(self):
        # The shared adapter freezes external task trees here. These tasks have none: their
        # inputs are the digest-checked asset tree below. Only the artifact storage half of the
        # shared behaviour applies, and it is kept identical: live work/output for research,
        # empty verifier-input directories that Harbor's sanitized artifact copy is moved into.
        self._compose_sources = {}
        storage = self.trial_paths.trial_dir.absolute() / (
            "verifier-inputs" if self.phase == "test" else "live-storage"
        )
        for name in ("work", "output"):
            source = storage / name
            if source.is_symlink():
                raise ValueError(f"Artifact storage cannot be a symlink: {source}")
            source.mkdir(parents=True, exist_ok=True)
            self._compose_sources["HB_TASK_" + name.upper() + "_DIR"] = str(source.resolve())
            if self.phase == "test":
                self._artifact_inputs["/app/" + name] = source.resolve()
        sources = self._asset_sources()
        # The prepared splits carry their own digests; check them before a trial starts rather
        # than discovering a changed hidden label set after scoring.
        asset_tools.verify_models(asset_paths.asset_root())
        asset_tools.verify_inventory(self._set_root(), manifest_module.digest(self.task_manifest))
        for name, path in sources.items():
            self._compose_sources["HB_TASK_SOURCE_" + name.upper()] = str(path)
        self._asset_dirs = sources
        if self.phase == "test":
            # The scoring library is version-controlled with the task; mount it read-only so the
            # verifier image stays task-independent and there is a single copy of the metrics.
            self._compose_sources[SHARED_LIBRARY_VARIABLE] = str(Path(__file__).resolve().parent)
            # The separate inference container writes here; the grader mounts it read-only.
            self._inference_dir = self.trial_paths.trial_dir.absolute() / "inference"
            inference.reset(self._inference_dir)
            self._compose_sources[INFERENCE_VARIABLE] = str(self._inference_dir.resolve())

    def _runtime_overlay(self):
        overlay = super()._runtime_overlay()
        main = overlay["services"]["main"]
        if self.gpu_device:
            main["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [
                            {
                                "driver": "nvidia",
                                "device_ids": [self.gpu_device],
                                "capabilities": ["gpu"],
                            }
                        ]
                    }
                }
            }
        if self.phase == "research":
            # Keep every cache inside the writable workspace so a disconnected research phase
            # never tries to populate a read-only asset mount.
            main["environment"] = {
                "HF_HOME": "/app/work/.cache/huggingface",
                "TORCH_HOME": "/app/work/.cache/torch",
                "XDG_CACHE_HOME": "/app/work/.cache",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        return overlay

    async def _check_runtime(self, report_dir):
        report = {"phase": self.phase, "task": self.task_name}
        inputs = await self.exec(command="cat /opt/task-assets.json", timeout_sec=60)
        if inputs.return_code:
            raise RuntimeError("Asset preparation did not complete inside the container")
        (report_dir / "task-assets.json").write_text(inputs.stdout)
        gpu = await self.exec(
            command="nvidia-smi --query-gpu=name,uuid,memory.total --format=csv,noheader",
            timeout_sec=60,
        )
        devices = [line for line in (gpu.stdout or "").strip().splitlines() if line.strip()]
        if gpu.return_code or len(devices) != 1:
            raise RuntimeError("This task requires exactly one visible GPU")
        if self.gpu_device and self.gpu_device.startswith("GPU-"):
            observed = devices[0].split(",")[1].strip()
            if observed != self.gpu_device:
                raise RuntimeError("Container GPU differs from the selected device")
        (report_dir / "gpu.txt").write_text(gpu.stdout)
        report["gpu"] = devices[0]
        self._observed_gpu = devices[0].split(",")[1].strip()
        (report_dir / "runtime.json").write_text(json.dumps(report, indent=2) + "\n")

    def _inference_gpu(self):
        """Give the inference container the verifier's own single GPU."""
        return self.gpu_device or self._observed_gpu

    async def _main_image(self) -> str:
        result = await self._run_docker_compose_command(["ps", "-q", "main"])
        container = result.stdout.strip()
        process = await asyncio.create_subprocess_exec(
            "docker",
            "inspect",
            "--format",
            "{{.Image}}",
            container,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode or not stdout.strip():
            raise RuntimeError("Cannot resolve the verifier image: " + stderr.decode())
        return stdout.decode().strip()

    async def _run_inference(self, env: dict) -> dict:
        """Run the submission in its own offline container before the trusted grader starts."""
        if self._inference_dir is None or "/app/output" not in self._artifact_inputs:
            raise RuntimeError("Inference isolation is not prepared; refusing to score")
        budget = float(env.get(BUDGET_VARIABLE) or VERIFIER_SECONDS)
        receipt = await inference.run(
            run_dir=self._inference_dir,
            hidden_inputs=self._asset_dirs["hidden"] / inference.INPUT_NAME,
            image=await self._main_image(),
            models_dir=self._asset_dirs["models"],
            submission_dir=self._artifact_inputs["/app/output"],
            gpu_device=self._inference_gpu(),
            cpus=self.task_env_config.cpus,
            memory_mb=self.task_env_config.memory_mb,
            budget_seconds=budget,
            session=self.session_id,
        )
        report = self.trial_paths.trial_dir / "environment" / "test" / "inference-receipt.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(receipt, indent=2) + "\n")
        return receipt

    async def exec(self, command, **kwargs):
        # Harbor's verifier (native trial and the shared fixed-submission path used by both
        # regrade modes) runs the test script through exactly this call. Inference happens first,
        # in a separate container; the test script itself only scores.
        if (
            self.phase == "test"
            and TEST_SCRIPT in command
            and not command.lstrip().startswith(("chmod", "test "))
        ):
            await self._run_inference(kwargs.get("env") or {})
        return await super().exec(command, **kwargs)


class ProteinGymCPUEnvironment(ProteinGymEnvironment):
    """Contract and isolation probes on a host without an NVIDIA runtime.

    This variant exists for the Docker-level checks: image builds, phase isolation, egress policy
    and the full artifact handoff. It does not and cannot establish GPU timing or scores, so it is
    never used for a reported result.
    """

    PROBE_MEMORY_MB = 8192

    def __init__(self, *args, task_env_config=None, **kwargs):
        # Contract probes run on small hosts. Cap the declared CPU and memory request to what the
        # host offers; the reported task configuration is never run through this class.
        if task_env_config is not None:
            cpus = min(task_env_config.cpus or 1, os.cpu_count() or 1)
            memory = min(task_env_config.memory_mb or self.PROBE_MEMORY_MB, self.PROBE_MEMORY_MB)
            task_env_config = task_env_config.model_copy(update={"cpus": cpus, "memory_mb": memory})
        super().__init__(*args, task_env_config=task_env_config, **kwargs)

    async def _check_runtime(self, report_dir):
        inputs = await self.exec(command="cat /opt/task-assets.json", timeout_sec=60)
        if inputs.return_code:
            raise RuntimeError("Asset preparation did not complete inside the container")
        (report_dir / "task-assets.json").write_text(inputs.stdout)
        (report_dir / "runtime.json").write_text(
            json.dumps(
                {"phase": self.phase, "task": self.task_name, "accelerator": "cpu-probe"},
                indent=2,
            )
            + "\n"
        )

    def _inference_gpu(self):
        return None

    @property
    def _effective_gpus(self) -> int:
        # Drop the task's GPU request so the probe runs on a host with no NVIDIA runtime.
        return 0

    def _runtime_overlay(self):
        overlay = super()._runtime_overlay()
        overlay["services"]["main"].pop("deploy", None)
        return overlay


ENVIRONMENT_NAMES = ("gpu", "cpu-probe")


def environment_class(name: str | None = None):
    """Select the GPU adapter by default and the CPU probe only when asked explicitly."""
    if name in (None, "gpu"):
        return ProteinGymEnvironment
    if name == "cpu-probe":
        return ProteinGymCPUEnvironment
    raise ValueError(f"Unknown environment variant: {name!r}")
