"""Isolated CPU environment for guidance-and-skills evolution."""

import json

from harbor.models.task.config import NetworkMode

from infra.task_environment import TaskDockerEnvironment


class EvolutionEnvironment(TaskDockerEnvironment):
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

    def _runtime_overlay(self):
        return {"services": {"main": {"network_mode": "none"}}}

    async def _check_runtime(self, report_dir):
        record = json.loads((report_dir / "container.json").read_text())
        if record["network_mode"] != "none" or record["device_requests"]:
            raise RuntimeError("Evolution requires a disconnected container without GPUs")
        mounts = {mount["Destination"]: mount for mount in record["mounts"]}
        for target in ("/evidence", "/run/model-api"):
            if target not in mounts or mounts[target]["RW"]:
                raise RuntimeError(f"Evolution input must be mounted read-only: {target}")
