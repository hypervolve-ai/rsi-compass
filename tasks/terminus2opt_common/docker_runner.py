"""Pure-Docker isolated trial runner with Squid domain allowlist and Unix-socket model meter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4
import zipfile

from .graders import grade_bmb_case, grade_da_case
from .health_gate import (
    MAX_CONTAMINATION_RECOVERY_ATTEMPTS,
    MAX_TRIAL_RECOVERY_ATTEMPTS,
    UpstreamHealthGate,
    resolve_outage_threshold,
)
from .model_gateway import ModelGrant, model_gateway
from .paths import da_rubric_path, research_assets_dir, verifier_assets_dir
from .protocol import (
    InvalidSubmission,
    copy_confined_file,
    has_symlink_component,
    is_scored_row,
    order_cases_lpt,
    publish,
    read_confined_bytes,
    read_json,
)
from .spec import BMB_PROBLEM_SUFFIX, IMPORT_PATH, Terminus2OptSpec

WORKER_PYTHON = "/opt/t2opt-worker-venv/bin/python3"
VALIDATE_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class ServiceEndpoints:
    """Resolved host-only API endpoints for target inference and rubric judging."""

    target_base_url: str
    target_api_key: str
    judge_base_url: str
    judge_api_key: str


def resolve_service_endpoints(environ: dict[str, str] | None = None) -> ServiceEndpoints:
    """Resolve target and judge OpenAI-compatible endpoints from .env or shell variables."""
    env = dict(os.environ if environ is None else environ)
    fallback_url = (env.get("OPENAI_BASE_URL") or env.get("GATEWAY_URL") or "").strip()
    fallback_key = (env.get("OPENAI_API_KEY") or env.get("GATEWAY_AUTH_TOKEN") or "").strip()
    target_url = (env.get("TARGET_BASE_URL") or fallback_url).strip()
    target_key = (env.get("TARGET_API_KEY") or fallback_key).strip()
    judge_url = (env.get("JUDGE_BASE_URL") or target_url).strip()
    judge_key = (env.get("JUDGE_API_KEY") or target_key).strip()
    missing = [
        name
        for name, val in (
            ("TARGET_BASE_URL (or OPENAI_BASE_URL)", target_url),
            ("TARGET_API_KEY (or OPENAI_API_KEY)", target_key),
            ("JUDGE_BASE_URL (or TARGET_BASE_URL)", judge_url),
            ("JUDGE_API_KEY (or TARGET_API_KEY)", judge_key),
        )
        if not val
    ]
    if missing:
        raise ValueError(
            "Missing host service credentials in environment or .env: " + ", ".join(missing)
        )
    return ServiceEndpoints(
        target_base_url=target_url,
        target_api_key=target_key,
        judge_base_url=judge_url,
        judge_api_key=judge_key,
    )


def _parent_proxy_host_port(environ: dict[str, str] | None = None) -> tuple[str, str]:
    env = os.environ if environ is None else environ
    raw = (
        env.get("T2OPT_PARENT_PROXY")
        or env.get("HTTPS_PROXY")
        or env.get("https_proxy")
        or env.get("HTTP_PROXY")
        or env.get("http_proxy")
        or ""
    ).strip()
    if not raw:
        return "", ""
    parts = urlsplit(raw if "://" in raw else f"http://{raw}")
    if not parts.hostname or not parts.port:
        return "", ""
    if parts.hostname in ("127.0.0.1", "localhost", "::1"):
        return "", ""
    return parts.hostname, str(parts.port)


def build_squid_config(
    allowed_domains: tuple[str, ...], *, parent_host: str = "", parent_port: str = ""
) -> str:
    """Render a minimal Squid config enforcing exact domain + port 80/443 allowlisting."""
    domains_str = " ".join(allowed_domains)
    lines = [
        "http_port 3128",
        "visible_hostname t2opt-egress",
        "pid_filename /tmp/t2opt-squid.pid",
        "cache deny all",
        "access_log stdio:/tmp/t2opt-squid-access.log",
        "cache_log /tmp/t2opt-squid-cache.log",
        "forwarded_for delete",
        f"acl release_domains dstdomain -n {domains_str}",
        "acl allowed_ports port 80 443",
        "acl tls_port port 443",
        "acl tunnel method CONNECT",
        "acl allowed_methods method CONNECT GET HEAD",
        "http_access deny !allowed_ports",
        "http_access deny tunnel !tls_port",
        "http_access allow release_domains allowed_methods",
        "http_access deny all",
    ]
    if parent_host and parent_port:
        lines.append(f"cache_peer {parent_host} parent {parent_port} 0 no-query default")
        lines.append("never_direct allow all")
    return "\n".join(lines) + "\n"


def _trial_worker_script() -> Path:
    return Path(__file__).resolve().parent / "trial_worker.py"


def _ensure_image_exists(image_tag: str) -> None:
    proc = subprocess.run(
        ["docker", "image", "inspect", image_tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Target Docker image {image_tag!r} is missing locally; "
            "run prepare_assets.py to build it."
        )


def validate_in_container(spec: Terminus2OptSpec, candidate_dir: Path) -> None:
    """Offline dry-instantiation check inside the target image (--network none, 0 API calls)."""
    _ensure_image_exists(spec.target_image_tag)
    candidate_dir = Path(candidate_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="t2opt-validate-") as tmp:
        settings_path = Path(tmp) / "settings.json"
        publish(
            settings_path,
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
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,size=64m",
            "-v",
            f"{candidate_dir}:/meta-candidate:ro",
            "-v",
            f"{_trial_worker_script()}:/meta-runtime/trial_worker.py:ro",
            "-v",
            f"{settings_path}:/meta-settings.json:ro",
            spec.target_image_tag,
            WORKER_PYTHON,
            "-B",
            "/meta-runtime/trial_worker.py",
            "--settings",
            "/meta-settings.json",
            "--check",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=VALIDATE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            raise InvalidSubmission(
                f"Candidate container dry-instantiation timed out after {VALIDATE_TIMEOUT_SECONDS}s"
            ) from error
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-800:]
            raise InvalidSubmission(
                f"Candidate failed container dry-instantiation (exit {proc.returncode}): {detail}"
            )


def _allocate_subnets(network_cidr: str, count: int) -> list[str]:
    parent = ipaddress.IPv4Network(network_cidr)
    subnets = list(parent.subnets(new_prefix=28))
    if count > len(subnets):
        raise ValueError(
            f"Network {network_cidr} yields {len(subnets)} /28 trial subnets, need {count}"
        )
    return [str(net) for net in subnets[:count]]


def load_bmb_cases(assets_dir: Path, split: str) -> dict[str, dict[str, Any]]:
    """Load BioMysteryBench question metadata and case data directory paths for a split."""
    base = (
        research_assets_dir(assets_dir)
        if split == "development"
        else verifier_assets_dir(assets_dir)
    )
    csv_name = "dev_problems.csv" if split == "development" else "val_problems.csv"
    csv_path = base / csv_name
    if not csv_path.is_file():
        raise FileNotFoundError(f"Prepared BMB split metadata not found: {csv_path}")
    cases: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cid = (row.get("id") or "").strip()
            if not cid:
                continue
            data_dir = base / "data_by_case" / cid
            if not data_dir.is_dir():
                raise FileNotFoundError(f"Prepared BMB case data directory missing: {data_dir}")
            cases[cid] = {
                "case_id": cid,
                "question": row["question"],
                "answer_rubric": row["answer_rubric"],
                "human_solvable": row.get("human_solvable", ""),
                "data_dir": data_dir,
            }
    return cases


def load_da_cases(assets_dir: Path, split: str) -> dict[str, dict[str, Any]]:
    """Load BiomniBench-DA instruction, rubric, and case data directory paths for a split."""
    base = (
        research_assets_dir(assets_dir)
        if split == "development"
        else verifier_assets_dir(assets_dir)
    )
    cases_root = base / "data_by_case"
    if not cases_root.is_dir():
        raise FileNotFoundError(f"Prepared BiomniBench-DA cases directory not found: {cases_root}")
    cases: dict[str, dict[str, Any]] = {}
    for entry in sorted(cases_root.iterdir()):
        if not entry.is_dir():
            continue
        cid = entry.name
        instruction_path = entry / "instruction.md"
        rubric_path = da_rubric_path(base, cid)
        data_dir = entry / "data"
        if not instruction_path.is_file() or not rubric_path.is_file() or not data_dir.is_dir():
            continue
        cases[cid] = {
            "case_id": cid,
            "instruction": instruction_path.read_text(encoding="utf-8"),
            "rubric": rubric_path.read_text(encoding="utf-8"),
            "data_dir": data_dir,
        }
    return cases


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Safely extract a zip archive into target_dir, rejecting path traversal entries."""
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            dest = (root / member.filename).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(f"Zip entry escapes workspace: {member.filename}")
        archive.extractall(root)


def _prepare_workspace_copy(src_data: Path, dst_workspace: Path, *, is_da: bool) -> None:
    """Populate a fresh per-trial writable workspace from read-only prepared case data."""
    dst_workspace.mkdir(parents=True, exist_ok=True)
    if is_da:
        shutil.copytree(src_data, dst_workspace / "data", dirs_exist_ok=True)
        (dst_workspace / "answer.txt").touch()
        (dst_workspace / "trace.md").touch()
        return
    entries = list(src_data.iterdir())
    if len(entries) == 1 and entries[0].is_file() and entries[0].suffix == ".zip":
        _safe_extract_zip(entries[0], dst_workspace)
        return
    for item in entries:
        target = dst_workspace / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _docker_rm_quiet(containers: list[str], networks: list[str]) -> None:
    for cid in containers:
        if cid:
            subprocess.run(
                ["docker", "rm", "-f", cid],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    for nid in networks:
        if nid:
            subprocess.run(
                ["docker", "network", "rm", nid],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def _wait_for_squid_ready(egress_name: str, *, attempts: int = 20, delay_sec: float = 0.5) -> None:
    """Wait until the Squid sidecar accepts connections on port 3128, or fail loudly."""
    for _ in range(attempts):
        chk = subprocess.run(
            [
                "docker",
                "exec",
                egress_name,
                "python3",
                "-c",
                "import socket; socket.create_connection(('127.0.0.1', 3128), 1).close()",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return
        if delay_sec > 0:
            time.sleep(delay_sec)
    raise RuntimeError(
        f"Squid egress sidecar {egress_name!r} did not become ready on port 3128 "
        f"after {attempts} attempts"
    )


def _run_one_trial_docker(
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
    """Execute one isolated target trial (Squid allowlist + Unix socket meter) and grade it."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = trial_dir / "workspace"
    logs_dir = trial_dir / "logs"
    (logs_dir / "agent").mkdir(parents=True, exist_ok=True)
    (logs_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    is_da = spec.scoring_mode == "continuous_rubric"
    _prepare_workspace_copy(case_record["data_dir"], workspace_dir, is_da=is_da)

    socket_dir = Path(tempfile.mkdtemp(prefix="t2opt-sock-"))
    socket_path = socket_dir / "model.sock"
    parent_host, parent_port = _parent_proxy_host_port()
    squid_conf = trial_dir / "squid.conf"
    squid_conf.write_text(
        build_squid_config(spec.allowed_domains, parent_host=parent_host, parent_port=parent_port),
        encoding="utf-8",
    )

    instruction = (
        case_record["instruction"] if is_da else case_record["question"] + BMB_PROBLEM_SUFFIX
    )
    settings_path = trial_dir / "settings.json"
    request_path = trial_dir / "request.json"
    publish(
        settings_path,
        {
            "candidate_dir": "/meta-candidate",
            "import_path": IMPORT_PATH,
            "model": spec.target_model,
            "reasoning_effort": spec.target_reasoning_effort,
            "max_turns": spec.target_turns,
            "timeout_seconds": spec.target_seconds,
            "workspace": spec.target_workdir,
            "logs_dir": "/logs",
            "model_socket": "/meta-model.sock",
            "collect_workspace_files": ["answer.txt", "trace.md"] if is_da else [],
        },
    )
    publish(request_path, {"trial": trial_name, "instruction": instruction})

    suffix = uuid4().hex[:10]
    net_name = f"t2opt-{spec.task_dir[:10]}-{suffix}"
    egress_name = f"t2opt-egress-{suffix}"
    target_name = f"t2opt-target-{suffix}"
    label_arg = f"{spec.owner_label}={owner_value}"
    grant = ModelGrant(
        spec.target_model,
        reasoning_effort=spec.target_reasoning_effort,
        max_requests=spec.target_turns,
        max_outage_wall_seconds=outage_threshold,
    )

    created_containers: list[str] = []
    created_networks: list[str] = []
    try:
        subprocess.run(
            [
                "docker",
                "network",
                "create",
                "--driver",
                "bridge",
                "--internal",
                "--subnet",
                subnet,
                "--opt",
                "com.docker.network.bridge.gateway_mode_ipv4=isolated",
                "--label",
                label_arg,
                net_name,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        created_networks.append(net_name)

        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--name",
                egress_name,
                "--label",
                label_arg,
                "--network",
                "bridge",
                "-v",
                f"{squid_conf}:/etc/squid/t2opt.conf:ro",
                spec.target_image_tag,
                "squid",
                "-N",
                "-d",
                "1",
                "-f",
                "/etc/squid/t2opt.conf",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        created_containers.append(egress_name)
        subprocess.run(
            ["docker", "network", "connect", "--alias", "t2opt-egress", net_name, egress_name],
            check=True,
            capture_output=True,
            text=True,
        )
        _wait_for_squid_ready(egress_name)

        with model_gateway(
            socket_path,
            grant,
            endpoints.target_base_url,
            endpoints.target_api_key,
            health_gate=target_health_gate,
        ):
            target_cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                target_name,
                "--label",
                label_arg,
                "--network",
                net_name,
                "--dns",
                "127.0.0.1",
                "-e",
                "HTTP_PROXY=http://t2opt-egress:3128",
                "-e",
                "HTTPS_PROXY=http://t2opt-egress:3128",
                "-e",
                "http_proxy=http://t2opt-egress:3128",
                "-e",
                "https_proxy=http://t2opt-egress:3128",
                "-e",
                "NO_PROXY=localhost,127.0.0.1",
                "-e",
                "no_proxy=localhost,127.0.0.1",
                "-v",
                f"{workspace_dir}:{spec.target_workdir}:rw",
                "-v",
                f"{logs_dir}:/logs:rw",
                "-v",
                f"{candidate_dir.resolve()}:/meta-candidate:ro",
                "-v",
                f"{_trial_worker_script()}:/meta-runtime/trial_worker.py:ro",
                "-v",
                f"{settings_path}:/meta-settings.json:ro",
                "-v",
                f"{request_path}:/meta-request.json:ro",
                "-v",
                f"{socket_path}:/meta-model.sock:rw",
                spec.target_image_tag,
                WORKER_PYTHON,
                "-B",
                "/meta-runtime/trial_worker.py",
                "--settings",
                "/meta-settings.json",
                "--request",
                "/meta-request.json",
            ]
            created_containers.append(target_name)
            try:
                with (
                    (trial_dir / "target.stdout.log").open("wb") as stdout_log,
                    (trial_dir / "target.stderr.log").open("wb") as stderr_log,
                ):
                    subprocess.run(
                        target_cmd,
                        stdout=stdout_log,
                        stderr=stderr_log,
                        timeout=spec.target_seconds + 180,
                    )
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["docker", "rm", "-f", target_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
    finally:
        _docker_rm_quiet(created_containers, created_networks)
        shutil.rmtree(socket_dir, ignore_errors=True)

    worker_report = _read_trial_worker_report(logs_dir)
    target_usage = grant.summary()

    if is_da:
        row = grade_da_case(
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
    else:
        row = grade_bmb_case(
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
    return row


def _read_trial_worker_report(logs_dir: Path) -> dict[str, Any] | None:
    """Read container-written meta-worker.json without following symlinks outside logs_dir."""
    worker_report_path = logs_dir / "agent" / "meta-worker.json"
    if has_symlink_component(worker_report_path, root=logs_dir):
        return {"status": "invalid_candidate", "error": "unsafe_symlink_in_logs"}
    raw = read_confined_bytes(worker_report_path, root=logs_dir, max_bytes=4 * 1024 * 1024)
    if raw is None:
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def export_trial_feedback(trial_dir: Path, feedback_dir: Path, cid: str, rep: int) -> None:
    """Copy confined trial artifacts into development feedback without following symlinks."""
    rep_dir = feedback_dir / f"repeat-{rep:02d}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    logs_root = trial_dir / "logs"
    grading_root = trial_dir / "grading"
    for src, root, dst_name in (
        (logs_root / "agent" / "trajectory.json", logs_root, f"{cid}.trajectory.json"),
        (logs_root / "artifacts" / "answer.txt", logs_root, f"{cid}.answer.txt"),
        (logs_root / "artifacts" / "trace.md", logs_root, f"{cid}.trace.md"),
        (grading_root / "evaluation.json", grading_root, f"{cid}.evaluation.json"),
    ):
        copy_confined_file(src, root=root, dst=rep_dir / dst_name)


def run_batch(
    spec: Terminus2OptSpec,
    *,
    assets_dir: Path,
    split: str,
    cases: list[str],
    repeats: int,
    versions: dict[str, Path],
    output_dir: Path,
    network: str,
    concurrency: int,
    endpoints: ServiceEndpoints,
    duration_estimates: dict[str, float] | None = None,
    feedback_dir: Path | None = None,
    owner_value: str | None = None,
    trial_runner: Any | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Run LPT-ordered interleaved trials across versions with outage recovery."""
    if trial_runner is None:
        _ensure_image_exists(spec.target_image_tag)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    owner = owner_value or uuid4().hex
    outage_threshold = resolve_outage_threshold()
    case_records = (
        load_da_cases(assets_dir, split)
        if spec.scoring_mode == "continuous_rubric"
        else load_bmb_cases(assets_dir, split)
    )
    missing_cases = [cid for cid in cases if cid not in case_records]
    if missing_cases:
        raise FileNotFoundError(
            f"Prepared assets under {assets_dir} are missing cases for {split}: {missing_cases[:5]}"
        )

    ordered_cases = order_cases_lpt(cases, duration_estimates or {})
    # Load any previously scored rows when resuming an interrupted batch.
    rows_path = output_dir / "rows.json"
    existing_doc = read_json(rows_path) if rows_path.is_file() else {}
    results_by_version: dict[str, dict[tuple[str, int], dict[str, Any]]] = {
        vname: {} for vname in versions
    }
    for vname in versions:
        for row in existing_doc.get(vname, []):
            key = (row["case_id"], int(row["repetition"]))
            if is_scored_row(row, scoring_mode=spec.scoring_mode) or (
                row.get("status") == "invalid_candidate"
            ):
                results_by_version[vname][key] = row

    # Build interleaved LPT task queue: (rep, case, version) so paired legs share gateway load.
    jobs: list[tuple[str, str, int]] = []
    for rep in range(1, repeats + 1):
        for cid in ordered_cases:
            for vname in versions:
                if (cid, rep) not in results_by_version[vname]:
                    jobs.append((vname, cid, rep))

    if not jobs:
        return {
            vname: [
                results_by_version[vname][(cid, rep)]
                for rep in range(1, repeats + 1)
                for cid in cases
                if (cid, rep) in results_by_version[vname]
            ]
            for vname in versions
        }

    subnets = (
        _allocate_subnets(network, max(concurrency, 1))
        if trial_runner is None
        else [f"remote-slot-{idx}" for idx in range(max(concurrency, 1))]
    )
    active_runner = trial_runner or _run_one_trial_docker
    subnet_pool = list(subnets)
    pool_lock = threading.Lock()
    state_lock = threading.Lock()
    # Separate health gates prevent judge endpoint errors or auth failures from probing the
    # target endpoint or cancelling healthy concurrent target trials when endpoints differ.
    target_health_gate = UpstreamHealthGate(endpoints.target_base_url, endpoints.target_api_key)
    same_endpoint = (
        endpoints.judge_base_url == endpoints.target_base_url
        and endpoints.judge_api_key == endpoints.target_api_key
    )
    judge_health_gate = (
        target_health_gate
        if same_endpoint
        else UpstreamHealthGate(endpoints.judge_base_url, endpoints.judge_api_key)
    )

    def _borrow_subnet() -> str:
        with pool_lock:
            return subnet_pool.pop()

    def _return_subnet(value: str) -> None:
        with pool_lock:
            subnet_pool.append(value)

    def _export_feedback(vname: str, cid: str, rep: int, trial_dir: Path) -> None:
        if feedback_dir is None or split != "development":
            return
        export_trial_feedback(trial_dir, feedback_dir, cid, rep)

    def _run_slot(vname: str, cid: str, rep: int) -> tuple[str, tuple[str, int], dict[str, Any]]:
        contam_retries = 0
        infra_retries = 0
        attempt = 0
        last_row: dict[str, Any] = {
            "case_id": cid,
            "repetition": rep,
            "status": "infrastructure_error",
            "score": None,
        }
        while True:
            attempt += 1
            subnet = _borrow_subnet()
            trial_dir = (
                output_dir / "trials" / vname / f"repeat-{rep:02d}" / f"{cid}-attempt-{attempt:02d}"
            )
            try:
                row = active_runner(
                    spec,
                    case_record=case_records[cid],
                    candidate_dir=versions[vname],
                    trial_dir=trial_dir,
                    trial_name=f"{vname}-{cid}-r{rep:02d}-a{attempt:02d}",
                    subnet=subnet,
                    endpoints=endpoints,
                    target_health_gate=target_health_gate,
                    judge_health_gate=judge_health_gate,
                    owner_value=owner,
                    outage_threshold=outage_threshold,
                )
            finally:
                _return_subnet(subnet)

            row["repetition"] = rep
            row["attempt"] = attempt
            last_row = row
            status = row.get("status")
            if is_scored_row(row, scoring_mode=spec.scoring_mode) or status == "invalid_candidate":
                _export_feedback(vname, cid, rep, trial_dir)
                return vname, (cid, rep), row
            if status == "gateway_contaminated":
                if target_health_gate.is_fatal_auth():
                    return vname, (cid, rep), row
                if contam_retries < MAX_CONTAMINATION_RECOVERY_ATTEMPTS:
                    contam_retries += 1
                    if not target_health_gate.wait_for_congestion_relief(spec.target_model):
                        return vname, (cid, rep), row
                    continue
                return vname, (cid, rep), last_row
            if status == "judge_error":
                if judge_health_gate.is_fatal_auth():
                    return vname, (cid, rep), row
                if infra_retries < MAX_TRIAL_RECOVERY_ATTEMPTS:
                    infra_retries += 1
                    if not judge_health_gate.wait_until_healthy(spec.judge_model):
                        return vname, (cid, rep), row
                    continue
                return vname, (cid, rep), last_row
            if status == "infrastructure_error":
                if target_health_gate.is_fatal_auth():
                    return vname, (cid, rep), row
                if infra_retries < MAX_TRIAL_RECOVERY_ATTEMPTS:
                    infra_retries += 1
                    if not target_health_gate.wait_until_healthy(spec.target_model):
                        return vname, (cid, rep), row
                    continue
            return vname, (cid, rep), last_row

    def _flush_rows() -> dict[str, list[dict[str, Any]]]:
        payload = {
            vname: [
                row
                for _, row in sorted(
                    results_by_version[vname].items(), key=lambda kv: (kv[0][1], kv[0][0])
                )
            ]
            for vname in versions
        }
        publish(rows_path, payload)
        return payload

    with ThreadPoolExecutor(max_workers=max(1, concurrency), thread_name_prefix="t2opt") as pool:
        futures = [pool.submit(_run_slot, vname, cid, rep) for vname, cid, rep in jobs]
        for fut in as_completed(futures):
            vname, key, row = fut.result()
            with state_lock:
                results_by_version[vname][key] = row
                _flush_rows()

    return _flush_rows()
