"""Isolated CPU environment for guidance-and-skills evolution."""

from harbor.models.task.config import NetworkMode

from infra.task_environment import TaskDockerEnvironment, read_runtime_receipt_dir


class EvolutionTaskMixin:
    """Backend-agnostic isolation contract for guidance-and-skills evolution."""

    FORCE_NO_NETWORK = True

    def validate_network_policy_support(self, network_policy=None):
        policy = network_policy or self.network_policy
        # Harbor automatically allowlists an installed agent's API host, including loopback.
        # Docker's network=none still provides loopback; accept only that narrow inferred policy.
        if policy.network_mode == NetworkMode.NO_NETWORK:
            return
        if policy.network_mode == NetworkMode.ALLOWLIST and set(policy.allowed_hosts) == {
            "127.0.0.1"
        }:
            return
        raise ValueError("Evolution only permits its container-local model relay")

    async def _check_runtime(self, report_dir):
        record = read_runtime_receipt_dir(report_dir, phase=self.phase)
        if record is None or record["network_mode"] != "none" or record["device_requests"]:
            raise RuntimeError("Evolution requires a disconnected container without GPUs")
        mounts = {mount["target"]: mount for mount in record["mounts"]}
        for target in ("/evidence", "/run/model-api"):
            if target not in mounts or mounts[target].get("read_only") is not True:
                raise RuntimeError(f"Evolution input must be mounted read-only: {target}")


class EvolutionEnvironment(EvolutionTaskMixin, TaskDockerEnvironment):
    """Harbor Docker environment for guidance-and-skills evolution."""
