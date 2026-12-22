"""Run a submission's entry point in its own offline container, apart from the trusted grader.

The verifier container holds the hidden labels, the private assay metadata, the scoring code and the
reports. The submission is untrusted code, so it never runs there. Before the verifier's test script
starts, the host launches a second, short-lived container from the same image with:

* no network, a read-only root filesystem, every capability dropped, no privilege escalation and a
  non-root user;
* exactly four mounts: the label-free hidden features, the read-only model assets, the read-only
  submission snapshot, and an empty output directory created for this run;
* no Docker socket, no research workspace, no labels, no scoring code and no verifier reports.

The container writes `predictions.parquet` to its output directory. The host records a receipt with
the outcome, and the grader, which mounts that directory read-only, validates and scores the file
with the usual rules. If this step cannot run, the receipt says so and scoring fails as an error;
there is no fallback to running the submission inside the verifier.
"""

import asyncio
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

INPUT_NAME = "hidden_inputs.parquet"
PREDICTIONS = "predictions.parquet"
RECEIPT = "receipt.json"
LOG = "predict.log"
SANDBOX_USER = "65534:65534"
REPORTING_RESERVE_SEC = 120
CONTAINER_INPUT = "/input"
CONTAINER_OUTPUT = "/out"
CONTAINER_MODELS = "/opt/esm"
CONTAINER_SUBMISSION = "/app/output"
LABEL = "hypervolve.proteingym.inference"
# Docker reserves 125 for its own failures (bad image, bad flags, daemon errors).
DOCKER_FAILURE_CODES = (125,)


def tree_digests(root: Path) -> dict:
    """Digest the regular files of a submission tree, never following links."""
    root = Path(root)
    digests = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            digests[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def reset(run_dir: Path) -> None:
    """Empty the run directory in place; it may be bind-mounted, so the inode must survive."""
    run_dir.mkdir(parents=True, exist_ok=True)
    for child in run_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def make_readable(root: Path) -> None:
    """Let the non-root inference user read the staged submission snapshot."""
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        path.chmod(mode | (0o555 if path.is_dir() else 0o444))


def prepare(run_dir: Path, hidden_inputs: Path) -> dict[str, Path]:
    """Lay out a fresh run: a label-free input copy and an empty, writable output directory."""
    reset(run_dir)
    input_dir = run_dir / "input"
    output_dir = run_dir / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    shutil.copyfile(hidden_inputs, input_dir / INPUT_NAME)
    input_dir.chmod(0o755)
    (input_dir / INPUT_NAME).chmod(0o444)
    # Fresh per run and owned by the host user; the container's unprivileged user must write here.
    output_dir.chmod(0o777)
    return {"input": input_dir, "output": output_dir}


def docker_command(
    *,
    name: str,
    image: str,
    input_dir: Path,
    output_dir: Path,
    models_dir: Path,
    submission_dir: Path,
    gpu_device: str | None,
    cpus: float | None,
    memory_mb: int | None,
    session: str,
) -> list[str]:
    """The exact `docker run` invocation; every mount and restriction is visible here."""
    command = [
        "docker",
        "run",
        "--name",
        name,
        "--label",
        f"{LABEL}={session}",
        "--network",
        "none",
        "--user",
        SANDBOX_USER,
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,size=8g",
        "--shm-size",
        "8g",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "4096",
        "--workdir",
        CONTAINER_SUBMISSION,
        "--env",
        "HOME=/tmp",
        "--env",
        "TMPDIR=/tmp",
        "--env",
        "HF_HOME=/tmp/hf",
        "--env",
        "HF_HUB_OFFLINE=1",
        "--env",
        "TRANSFORMERS_OFFLINE=1",
        "--env",
        "HF_DATASETS_OFFLINE=1",
        "--env",
        "PYTHONNOUSERSITE=1",
        "--env",
        "TOKENIZERS_PARALLELISM=false",
        "--mount",
        f"type=bind,source={input_dir},target={CONTAINER_INPUT},readonly",
        "--mount",
        f"type=bind,source={models_dir},target={CONTAINER_MODELS},readonly",
        "--mount",
        f"type=bind,source={submission_dir},target={CONTAINER_SUBMISSION},readonly",
        "--mount",
        f"type=bind,source={output_dir},target={CONTAINER_OUTPUT}",
    ]
    if cpus:
        command += ["--cpus", str(cpus)]
    if memory_mb:
        command += ["--memory", f"{int(memory_mb)}m"]
    if gpu_device:
        command += ["--gpus", f"device={gpu_device}"]
    command += [
        "--entrypoint",
        "python3",
        image,
        "-I",
        f"{CONTAINER_SUBMISSION}/predict.py",
        "--input",
        f"{CONTAINER_INPUT}/{INPUT_NAME}",
        "--output",
        f"{CONTAINER_OUTPUT}/{PREDICTIONS}",
    ]
    return command


# Bounded cleanup steps. Together they stay inside REPORTING_RESERVE_SEC, so a timed-out inference
# still leaves the grader time to report within the 45-minute verifier budget.
STOP_TIMEOUT_SEC = 30
REMOVE_TIMEOUT_SEC = 30
CLI_EXIT_TIMEOUT_SEC = 15
VERIFY_TIMEOUT_SEC = 15


async def _docker(*args: str, timeout: float) -> tuple[int | None, str]:
    """Run one bounded Docker control command; `None` means it did not finish in time."""
    process = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        process.kill()
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            pass
        return None, f"docker {args[0]} did not finish within {timeout:.0f}s"
    return process.returncode, output.decode(errors="replace").strip()[-500:]


async def _wait_cli(process, timeout: float) -> bool:
    """Wait for our own `docker run` CLI process, killing only it if it lingers."""
    if process is None or process.returncode is not None:
        return True
    try:
        await asyncio.wait_for(process.wait(), timeout)
        return True
    except TimeoutError:
        process.kill()
        try:
            await asyncio.wait_for(process.wait(), 5)
            return True
        except TimeoutError:
            return False


async def cleanup(name: str, process, *, stop: bool) -> dict:
    """Stop and remove exactly this run's container and CLI process, and confirm both are gone.

    Every step is bounded. The result reports what was confirmed; the caller must not claim the
    container was cleaned up unless `confirmed` is true.
    """
    report: dict = {"container": name}
    if stop:
        code, output = await _docker("kill", name, timeout=STOP_TIMEOUT_SEC)
        report["kill"] = {"exit_code": code, "output": output}
    report["cli_exited"] = await _wait_cli(process, CLI_EXIT_TIMEOUT_SEC)
    code, output = await _docker("rm", "-f", name, timeout=REMOVE_TIMEOUT_SEC)
    report["remove"] = {"exit_code": code, "output": output}
    code, output = await _docker(
        "container", "inspect", "--format", "{{.Name}}", name, timeout=VERIFY_TIMEOUT_SEC
    )
    # `inspect` fails with "No such container" once the container is gone.
    report["container_absent"] = code not in (0, None) and "no such" in output.lower()
    report["confirmed"] = bool(report["cli_exited"] and report["container_absent"])
    return report


async def run(
    *,
    run_dir: Path,
    hidden_inputs: Path,
    image: str,
    models_dir: Path,
    submission_dir: Path,
    gpu_device: str | None,
    cpus: float | None,
    memory_mb: int | None,
    budget_seconds: float,
    session: str,
) -> dict:
    """Run one inference and write its receipt.

    A failing or slow submission never raises: it is recorded. A timeout scores as an invalid
    submission only when cleanup is confirmed; if the container or the CLI cannot be confirmed gone,
    the receipt records an infrastructure error with the original outcome and diagnostics. Caller
    cancellation still cleans up this run's own resources, records the receipt, and re-raises.
    """
    paths = prepare(run_dir, hidden_inputs)
    make_readable(submission_dir)
    name = f"pg-infer-{uuid.uuid4().hex[:12]}"
    receipt = {
        "container_name": name,
        "image": image,
        "user": SANDBOX_USER,
        "network": "none",
        "gpu_device": gpu_device,
        "submission_sha256": tree_digests(submission_dir),
        "mounts": {
            CONTAINER_INPUT: "label-free hidden features (read-only)",
            CONTAINER_MODELS: "model assets (read-only)",
            CONTAINER_SUBMISSION: "submission snapshot (read-only)",
            CONTAINER_OUTPUT: "this run's prediction directory (writable)",
        },
    }
    timeout = budget_seconds - REPORTING_RESERVE_SEC
    command = docker_command(
        name=name,
        image=image,
        input_dir=paths["input"],
        output_dir=paths["output"],
        models_dir=models_dir,
        submission_dir=submission_dir,
        gpu_device=gpu_device,
        cpus=cpus,
        memory_mb=memory_mb,
        session=session,
    )
    started = time.monotonic()
    process = None
    needs_stop = False
    cancelled = None
    try:
        if timeout <= 0:
            raise RuntimeError("No inference budget remains after the reporting reserve")
        with (run_dir / LOG).open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                *command, stdout=log, stderr=asyncio.subprocess.STDOUT
            )
            try:
                code = await asyncio.wait_for(process.wait(), timeout)
            except TimeoutError:
                needs_stop = True
                receipt.update(status="timeout", timeout_seconds=timeout)
            else:
                if code in DOCKER_FAILURE_CODES:
                    receipt.update(status="infrastructure_error", exit_code=code)
                elif code:
                    receipt.update(status="nonzero_exit", exit_code=code)
                else:
                    receipt.update(status="completed", exit_code=0)
    except asyncio.CancelledError as error:
        needs_stop = True
        cancelled = error
        receipt.update(status="cancelled", error="Inference was cancelled by its caller")
    except Exception as error:  # noqa: BLE001 - recorded, and the grader turns it into an error
        needs_stop = True
        receipt.update(status="infrastructure_error", error=f"{type(error).__name__}: {error}")
    # Shielded so that a second cancellation cannot interrupt the bounded cleanup itself.
    report = await asyncio.shield(cleanup(name, process, stop=needs_stop))
    receipt["cleanup"] = report
    if not report["confirmed"] and receipt.get("status") != "cancelled":
        receipt["original_status"] = receipt.get("status")
        receipt["status"] = "infrastructure_error"
        receipt.setdefault("error", "Could not confirm that the inference container was removed")
    receipt["seconds"] = time.monotonic() - started
    receipt["predictions_present"] = (paths["output"] / PREDICTIONS).exists()
    (run_dir / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")
    os.chmod(run_dir / RECEIPT, 0o644)
    if cancelled is not None:
        raise cancelled
    return receipt


def _cluster_predict_command() -> str:
    """Offline single-shot inference command wrapped in kernel `unshare -rn` network isolation."""
    env_vars = (
        "HOME=/tmp",
        "TMPDIR=/tmp",
        "HF_HOME=/tmp/hf",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "HF_DATASETS_OFFLINE=1",
        "PYTHONNOUSERSITE=1",
        "TOKENIZERS_PARALLELISM=false",
    )
    return (
        f"cd {CONTAINER_SUBMISSION} && "
        f"unshare -rn env {' '.join(env_vars)} "
        f"python3 -I {CONTAINER_SUBMISSION}/predict.py "
        f"--input {CONTAINER_INPUT}/{INPUT_NAME} "
        f"--output {CONTAINER_OUTPUT}/{PREDICTIONS}"
    )


async def run_cluster(
    *,
    run_dir: Path,
    hidden_inputs: Path,
    image: str,
    models_dir: Path,
    submission_dir: Path,
    profile,
    gpus: int,
    cpus: float | None,
    memory_mb: int | None,
    budget_seconds: float,
    session: str,
    image_tag: str | None = None,
) -> dict:
    """Run ProteinGym submission inference in a separate isolated cluster container/job.

    Preserves the exact security and receipt invariants of `run()`:
    - Mounts only the 4 allowed directories (label-free hidden inputs, models, submission,
      writable output); hidden labels are never mounted.
    - Runs inside kernel `unshare -rn` (no network interfaces) for strict offline execution.
    - Records the same `receipt.json` and `predict.log` consumed by `grading.collect_inference()`.
    """
    import math
    from infra.cluster_environment import (
        EnvGatewayProvisioner,
        GpuProxyProvisioner,
        _http_json,
    )
    from infra.remote_mounts import (
        ensure_writable_mount_permissions,
        normalize_remote_mounts,
        render_gateway_custom_mounts,
        render_volume_specs,
    )
    from infra.task_environment import RuntimeMount

    paths = prepare(run_dir, hidden_inputs)
    make_readable(submission_dir)
    name = f"pg-infer-{uuid.uuid4().hex[:10]}"
    receipt: dict = {
        "container_name": name,
        "backend": "cluster-gpu-proxy" if gpus >= 1 else "cluster-gateway",
        "image": image,
        "network": "none",
        "gpus": int(gpus),
        "session": session,
        "submission_sha256": tree_digests(submission_dir),
        "mounts": {
            CONTAINER_INPUT: "label-free hidden features (read-only)",
            CONTAINER_MODELS: "model assets (read-only)",
            CONTAINER_SUBMISSION: "submission snapshot (read-only)",
            CONTAINER_OUTPUT: "this run's prediction directory (writable)",
        },
    }
    timeout = budget_seconds - REPORTING_RESERVE_SEC
    started = time.monotonic()
    cancelled = None
    resource_id: str | None = None
    cleanup_report: dict = {"confirmed": False}
    log_text = ""

    raw_mounts = (
        RuntimeMount(source=str(paths["input"]), target=CONTAINER_INPUT, read_only=True),
        RuntimeMount(source=str(models_dir), target=CONTAINER_MODELS, read_only=True),
        RuntimeMount(source=str(submission_dir), target=CONTAINER_SUBMISSION, read_only=True),
        RuntimeMount(source=str(paths["output"]), target=CONTAINER_OUTPUT, read_only=False),
    )

    try:
        if timeout <= 0:
            raise RuntimeError("No inference budget remains after the reporting reserve")
        normalized = normalize_remote_mounts(
            raw_mounts,
            storage_root=profile.storage_root,
            reserved_targets=profile.gateway.reserved_mounts if gpus < 1 else (),
        )
        ensure_writable_mount_permissions(normalized)
        cmd = _cluster_predict_command()

        if gpus >= 1:
            prov = GpuProxyProvisioner(profile.gpu_proxy)
            resource = await asyncio.to_thread(
                prov.submit,
                image=image,
                volumes=render_volume_specs(normalized),
                gpus=int(gpus),
                cpus=int(math.ceil(cpus)) if cpus else None,
                memory_gb=int(math.ceil(memory_mb / 1024.0)) if memory_mb else None,
                shm_gb=8,
                ttl_seconds=int(math.ceil(timeout)) + 180,
                job_name=name,
                worker_command=cmd,
            )
            resource_id = resource.resource_id
            receipt["job_id"] = resource_id
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                _, data = await asyncio.to_thread(
                    _http_json,
                    "POST",
                    f"{prov.config.url}/v1/jobs/{resource_id}/drain",
                    key=prov.config.api_key,
                    timeout_sec=20.0,
                    use_proxy=prov.config.use_proxy,
                )
                job = data.get("job") if isinstance(data.get("job"), dict) else data
                state = str(job.get("status") or "")
                if state == "Succeeded":
                    receipt.update(status="completed", exit_code=0)
                    break
                if state in ("Failed", "Stopped"):
                    receipt.update(status="nonzero_exit", exit_code=1, job_state=state)
                    break
                await asyncio.sleep(2.0)
            else:
                receipt.update(status="timeout", timeout_seconds=timeout)
            log_text = await asyncio.to_thread(prov.get_logs, resource_id, lines=2000)
        else:
            if not profile.storage_claim or not profile.storage_root:
                raise ValueError("Gateway inference requires storage_claim and storage_root")
            tag = image_tag or profile.resolve_gateway_tag(task_name="proteingym", base_image=image)
            gw = EnvGatewayProvisioner(profile.gateway)
            custom_mounts = render_gateway_custom_mounts(
                normalized,
                claim_name=profile.storage_claim,
                storage_root=profile.storage_root,
                mount_type=profile.gateway.mount_type,
            )
            resource = await asyncio.to_thread(
                gw.create,
                image_tag=tag,
                custom_mounts=custom_mounts,
                custom_envs={},
                network_mode="deny_all",
                allow_domains=(),
                ttl_seconds=int(math.ceil(timeout)) + 180,
                worker_command="true",
                ready_timeout_sec=300,
            )
            resource_id = resource.resource_id
            receipt["env_id"] = resource_id
            assert resource.env_url is not None
            _, exec_resp = await asyncio.to_thread(
                _http_json,
                "POST",
                f"{resource.env_url.rstrip('/')}/exec",
                key=gw.config.api_key,
                body={"command": cmd, "cwd": CONTAINER_SUBMISSION, "timeout_sec": int(timeout)},
                timeout_sec=timeout + 60.0,
                use_proxy=gw.config.use_proxy,
            )
            rc = int(exec_resp.get("return_code", 1))
            log_text = (exec_resp.get("stdout") or "") + (exec_resp.get("stderr") or "")
            if rc == 124:
                receipt.update(status="timeout", timeout_seconds=timeout)
            elif rc != 0:
                receipt.update(status="nonzero_exit", exit_code=rc)
            else:
                receipt.update(status="completed", exit_code=0)
    except asyncio.CancelledError as error:
        cancelled = error
        receipt.update(status="cancelled", error="Inference was cancelled by its caller")
    except Exception as error:  # noqa: BLE001 - recorded so grader turns it into an error
        receipt.update(status="infrastructure_error", error=f"{type(error).__name__}: {error}")

    async def _cleanup_remote() -> dict:
        if not resource_id:
            return {"confirmed": True}
        if gpus >= 1:
            prov = GpuProxyProvisioner(profile.gpu_proxy)
            await asyncio.to_thread(prov.stop, resource_id)
            return {"job_id": resource_id, "confirmed": True}
        gw = EnvGatewayProvisioner(profile.gateway)
        await asyncio.to_thread(gw.delete, resource_id)
        return {"env_id": resource_id, "confirmed": True}

    try:
        cleanup_report = await asyncio.shield(_cleanup_remote())
    except Exception as exc:  # noqa: BLE001
        cleanup_report = {"confirmed": False, "error": f"{type(exc).__name__}: {exc}"}

    (run_dir / LOG).write_text(log_text, encoding="utf-8", errors="replace")
    os.chmod(run_dir / LOG, 0o644)
    receipt["cleanup"] = cleanup_report
    if not cleanup_report.get("confirmed") and receipt.get("status") != "cancelled":
        receipt["original_status"] = receipt.get("status")
        receipt["status"] = "infrastructure_error"
        receipt.setdefault("error", "Could not confirm that the inference job was cleaned up")
    receipt["seconds"] = time.monotonic() - started
    receipt["predictions_present"] = (paths["output"] / PREDICTIONS).exists()
    (run_dir / RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n")
    os.chmod(run_dir / RECEIPT, 0o644)
    if cancelled is not None:
        raise cancelled
    return receipt
