"""Remote cluster target-trial runner for Terminus2OPT without a local Docker daemon.

Uses `EnvGatewayProvisioner` with native `allow_domains` egress filtering and the shared-FS
`model_gateway_mailbox` so target containers never hold API keys and reuse the exact same
`ModelGrant`, `UpstreamHealthGate`, `run_batch` LPT scheduler, and graders as `docker_runner.py`.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from infra.cluster_environment import (
    CONTAINER_RPC_DIR,
    ClusterProfile,
    EnvGatewayProvisioner,
)
from infra.remote_exec_worker import MailboxClient, stage_rpc_worker
from infra.remote_mounts import (
    ensure_writable_mount_permissions,
    normalize_remote_mounts,
    render_gateway_custom_mounts,
)
from infra.task_environment import RuntimeMount

from .docker_runner import (
    VALIDATE_TIMEOUT_SECONDS,
    WORKER_PYTHON,
    ServiceEndpoints,
    _prepare_workspace_copy,
    _read_trial_worker_report,
    _trial_worker_script,
)
from .graders import grade_bmb_case, grade_da_case
from .health_gate import UpstreamHealthGate
from .model_gateway import ModelGrant, model_gateway_mailbox
from .protocol import InvalidSubmission, publish
from .spec import BMB_PROBLEM_SUFFIX, IMPORT_PATH, Terminus2OptSpec


def _resolve_target_tag(spec: Terminus2OptSpec, profile: ClusterProfile) -> str:
    return profile.resolve_gateway_tag(
        task_name=f"{spec.task_dir}_target",
        base_image=spec.target_image_tag,
    )


def _worker_python_command(worker_venv: Path | None) -> str:
    if worker_venv is not None:
        return "/opt/t2opt-worker-venv/bin/python3"
    return WORKER_PYTHON


def validate_in_cluster(
    spec: Terminus2OptSpec,
    candidate_dir: Path,
    profile: ClusterProfile,
    *,
    staging_root: Path,
    worker_venv: Path | None = None,
) -> None:
    """Offline dry-instantiation check inside an isolated cluster target pod (0 API calls)."""
    if not profile.storage_claim or not profile.storage_root:
        raise ValueError("Cluster target validation requires storage_claim and storage_root")
    candidate_dir = Path(candidate_dir).resolve()
    staging_root = Path(staging_root).resolve()
    staging_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="t2opt-cluster-check-", dir=staging_root) as tmp:
        tmp_path = Path(tmp).resolve()
        runtime_dir = tmp_path / "runtime"
        rpc_dir = tmp_path / "rpc"
        runtime_dir.mkdir(parents=True)
        shutil.copy2(_trial_worker_script(), runtime_dir / "trial_worker.py")
        publish(
            runtime_dir / "settings.json",
            {
                "candidate_dir": "/meta-candidate",
                "import_path": IMPORT_PATH,
                "model": spec.target_model,
                "reasoning_effort": spec.target_reasoning_effort,
                "max_turns": spec.target_turns,
                "timeout_seconds": spec.target_seconds,
                "workspace": spec.target_workdir,
                "logs_dir": "/logs",
            },
        )
        os.chmod(runtime_dir / "settings.json", 0o644)
        os.chmod(runtime_dir / "trial_worker.py", 0o755)
        stage_rpc_worker(rpc_dir, default_cwd="/", network_mode="no-network", use_netns=True)
        raw_mounts = [
            RuntimeMount(source=str(candidate_dir), target="/meta-candidate", read_only=True),
            RuntimeMount(source=str(runtime_dir), target="/meta-runtime", read_only=True),
            RuntimeMount(source=str(rpc_dir), target=CONTAINER_RPC_DIR, read_only=False),
        ]
        if worker_venv is not None:
            raw_mounts.append(
                RuntimeMount(
                    source=str(Path(worker_venv).resolve()),
                    target="/opt/t2opt-worker-venv",
                    read_only=True,
                )
            )
        mounts = normalize_remote_mounts(
            raw_mounts,
            storage_root=profile.storage_root,
            staging_dir=tmp_path / "staged",
            reserved_targets=profile.gateway.reserved_mounts,
        )
        ensure_writable_mount_permissions(mounts, include_readonly_roots=True)
        custom_mounts = render_gateway_custom_mounts(
            mounts,
            claim_name=profile.storage_claim,
            storage_root=profile.storage_root,
            mount_type=profile.gateway.mount_type,
        )
        prov = EnvGatewayProvisioner(profile.gateway)
        worker_cmd = (
            f"python3 -u {CONTAINER_RPC_DIR}/worker.py "
            f"--rpc-dir {CONTAINER_RPC_DIR} "
            f"--config {CONTAINER_RPC_DIR}/worker-config.json"
        )
        resource = prov.create(
            image_tag=_resolve_target_tag(spec, profile),
            custom_mounts=custom_mounts,
            custom_envs={},
            network_mode="deny_all",
            allow_domains=(),
            ttl_seconds=300,
            worker_command=worker_cmd,
            ready_timeout_sec=300,
        )
        client = MailboxClient(rpc_dir, CONTAINER_RPC_DIR)
        try:
            py = _worker_python_command(worker_venv)
            result = asyncio.run(
                _exec_check(
                    client,
                    f"{py} -B /meta-runtime/trial_worker.py "
                    "--settings /meta-runtime/settings.json --check",
                    VALIDATE_TIMEOUT_SECONDS,
                )
            )
            if result.return_code != 0:
                detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[-800:]
                raise InvalidSubmission(
                    f"Candidate failed container dry-instantiation (exit {result.return_code}): "
                    f"{detail}"
                )
        finally:
            client.request_shutdown()
            prov.delete(resource.resource_id)


async def _exec_check(client: MailboxClient, command: str, timeout_sec: float):
    await client.wait_ready(timeout_sec=180.0)
    return await client.exec(command, cwd="/", timeout_sec=timeout_sec)


def make_cluster_trial_runner(
    profile: ClusterProfile,
    *,
    worker_venv: Path | None = None,
):
    """Return a `trial_runner` callable compatible with `docker_runner.run_batch`."""

    def _run_one_trial_cluster(
        spec: Terminus2OptSpec,
        *,
        case_record: dict[str, Any],
        candidate_dir: Path,
        trial_dir: Path,
        trial_name: str,
        subnet: str,
        endpoints: ServiceEndpoints,
        target_health_gate: UpstreamHealthGate,
        judge_health_gate: UpstreamHealthGate,
        owner_value: str,
        outage_threshold: float,
    ) -> dict[str, Any]:
        del subnet, owner_value
        if not profile.storage_claim or not profile.storage_root:
            raise ValueError("Cluster target runner requires storage_claim and storage_root")

        trial_dir = Path(trial_dir).resolve()
        trial_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir = trial_dir / "workspace"
        logs_dir = trial_dir / "logs"
        runtime_dir = trial_dir / "runtime"
        mailbox_dir = trial_dir / "model-mailbox"
        rpc_dir = trial_dir / "rpc"
        (logs_dir / "agent").mkdir(parents=True, exist_ok=True)
        (logs_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        runtime_dir.mkdir(parents=True, exist_ok=True)

        is_da = spec.scoring_mode == "continuous_rubric"
        _prepare_workspace_copy(case_record["data_dir"], workspace_dir, is_da=is_da)
        shutil.copy2(_trial_worker_script(), runtime_dir / "trial_worker.py")

        instruction = (
            case_record["instruction"] if is_da else case_record["question"] + BMB_PROBLEM_SUFFIX
        )
        publish(
            runtime_dir / "settings.json",
            {
                "candidate_dir": "/meta-candidate",
                "import_path": IMPORT_PATH,
                "model": spec.target_model,
                "reasoning_effort": spec.target_reasoning_effort,
                "max_turns": spec.target_turns,
                "timeout_seconds": spec.target_seconds,
                "workspace": spec.target_workdir,
                "logs_dir": "/logs",
                "model_mailbox": "/meta-model-rpc",
                "collect_workspace_files": ["answer.txt", "trace.md"] if is_da else [],
            },
        )
        publish(runtime_dir / "request.json", {"trial": trial_name, "instruction": instruction})
        os.chmod(runtime_dir / "settings.json", 0o644)
        os.chmod(runtime_dir / "request.json", 0o644)
        os.chmod(runtime_dir / "trial_worker.py", 0o755)
        stage_rpc_worker(rpc_dir, default_cwd=spec.target_workdir, network_mode="public")

        grant = ModelGrant(
            spec.target_model,
            reasoning_effort=spec.target_reasoning_effort,
            max_requests=spec.target_turns,
            max_outage_wall_seconds=outage_threshold,
        )

        raw_mounts = [
            RuntimeMount(source=str(workspace_dir), target=spec.target_workdir, read_only=False),
            RuntimeMount(source=str(logs_dir), target="/logs", read_only=False),
            RuntimeMount(
                source=str(Path(candidate_dir).resolve()),
                target="/meta-candidate",
                read_only=True,
            ),
            RuntimeMount(source=str(runtime_dir), target="/meta-runtime", read_only=True),
            RuntimeMount(source=str(mailbox_dir), target="/meta-model-rpc", read_only=False),
            RuntimeMount(source=str(rpc_dir), target=CONTAINER_RPC_DIR, read_only=False),
        ]
        if worker_venv is not None:
            raw_mounts.append(
                RuntimeMount(
                    source=str(Path(worker_venv).resolve()),
                    target="/opt/t2opt-worker-venv",
                    read_only=True,
                )
            )
        mailbox_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(mailbox_dir, 0o777)

        mounts = normalize_remote_mounts(
            raw_mounts,
            storage_root=profile.storage_root,
            staging_dir=trial_dir / "staged-mounts",
            reserved_targets=profile.gateway.reserved_mounts,
        )
        ensure_writable_mount_permissions(mounts)
        custom_mounts = render_gateway_custom_mounts(
            mounts,
            claim_name=profile.storage_claim,
            storage_root=profile.storage_root,
            mount_type=profile.gateway.mount_type,
        )

        prov = EnvGatewayProvisioner(profile.gateway)
        worker_cmd = (
            f"python3 -u {CONTAINER_RPC_DIR}/worker.py "
            f"--rpc-dir {CONTAINER_RPC_DIR} "
            f"--config {CONTAINER_RPC_DIR}/worker-config.json"
        )
        resource = None
        client = MailboxClient(rpc_dir, CONTAINER_RPC_DIR)
        try:
            with model_gateway_mailbox(
                mailbox_dir,
                grant,
                endpoints.target_base_url,
                endpoints.target_api_key,
                health_gate=target_health_gate,
            ):
                resource = prov.create(
                    image_tag=_resolve_target_tag(spec, profile),
                    custom_mounts=custom_mounts,
                    custom_envs={},
                    network_mode="allow_domains" if spec.allowed_domains else "deny_all",
                    allow_domains=spec.allowed_domains,
                    ttl_seconds=int(spec.target_seconds) + 600,
                    worker_command=worker_cmd,
                    ready_timeout_sec=300,
                )
                py = _worker_python_command(worker_venv)
                cmd = (
                    f"{py} -B /meta-runtime/trial_worker.py "
                    "--settings /meta-runtime/settings.json "
                    "--request /meta-runtime/request.json"
                )
                res = asyncio.run(
                    _run_trial_with_keepalive(
                        prov, resource.env_url, client, cmd, spec.target_seconds + 180
                    )
                )
                (trial_dir / "target.stdout.log").write_text(res.stdout or "", encoding="utf-8")
                (trial_dir / "target.stderr.log").write_text(res.stderr or "", encoding="utf-8")
        finally:
            client.request_shutdown()
            if resource is not None:
                prov.delete(resource.resource_id)

        worker_report = _read_trial_worker_report(logs_dir)
        target_usage = grant.summary()
        if is_da:
            return grade_da_case(
                spec,
                case_record["case_id"],
                case_record["rubric"],
                worker_report=worker_report,
                answer_path=logs_dir / "artifacts" / "answer.txt",
                trace_path=logs_dir / "artifacts" / "trace.md",
                target_usage=target_usage,
                base_url=endpoints.judge_base_url,
                api_key=endpoints.judge_api_key,
                grading_dir=trial_dir / "grading",
                health_gate=judge_health_gate,
                max_outage_wall_seconds=outage_threshold,
                logs_root=logs_dir,
            )
        return grade_bmb_case(
            spec,
            case_record["case_id"],
            case_record,
            worker_report=worker_report,
            answer_path=logs_dir / "artifacts" / "answer.txt",
            target_usage=target_usage,
            base_url=endpoints.judge_base_url,
            api_key=endpoints.judge_api_key,
            health_gate=judge_health_gate,
            max_outage_wall_seconds=outage_threshold,
            logs_root=logs_dir,
        )

    return _run_one_trial_cluster


async def _run_trial_with_keepalive(
    prov: EnvGatewayProvisioner,
    env_url: str | None,
    client: MailboxClient,
    command: str,
    timeout_sec: float,
):
    async def _ping() -> None:
        while env_url:
            await asyncio.sleep(45.0)
            await asyncio.to_thread(prov.ping, env_url)

    keepalive = asyncio.create_task(_ping()) if env_url else None
    try:
        await client.wait_ready(timeout_sec=180.0)
        return await client.exec(command, timeout_sec=timeout_sec)
    finally:
        if keepalive is not None:
            keepalive.cancel()
            try:
                await keepalive
            except asyncio.CancelledError:
                pass
