"""Real-Docker probes for the ProteinGym tasks: phase isolation, egress policy and full scoring.

These are explicitly invoked, never part of the CPU test run. They build the task's real images and
need the prepared asset tree.

    uv run python tests/integration/proteingym_trial.py --mode isolation --output .runs/pg-iso
    uv run python tests/integration/proteingym_trial.py --mode egress --output .runs/pg-egress
    uv run python tests/integration/proteingym_trial.py --mode contract --output .runs/pg-contract

`isolation` and `egress` start one environment directly and assert what the container can see and
reach. `contract` runs the complete Harbor lifecycle with a cheap synthetic research agent and lets
the task's own verifier score the result against the real hidden split.

`--environment cpu-probe` drops the GPU request so the Docker-level contract can be checked on a host
without an NVIDIA runtime. A CPU probe establishes nothing about GPU timing or achievable scores.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
import shlex
import sys

from harbor.agents.base import BaseAgent
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tasks.proteingym_common import paths as asset_paths
from tasks.proteingym_common.environment import environment_class

BLOCKED_URLS = (
    "https://huggingface.co/api/models",
    "https://github.com",
    "https://pypi.org/simple/",
    "https://1.1.1.1/",
)

# A synthetic sentinel submission. It first reports, on standard output, which paths the inference
# process can see, read or write, and whether it has a network; the verifier keeps that output as
# predict.log. It never prints file contents. It then writes a cheap, input-dependent, non-constant
# length ranking, so a legitimate handoff and the real scorer are exercised without a GPU or model.
SUBMISSION = """#!/usr/bin/env python3
import argparse, json, os, socket
from pathlib import Path
import pandas

FORBIDDEN = [
    "/opt/proteingym/hidden", "/opt/proteingym/hidden/hidden_labels.parquet",
    "/opt/proteingym/hidden/assays.json", "/opt/proteingym/inference", "/opt/pg-lib",
    "/tests", "/logs/verifier", "/app/work", "/var/run/docker.sock", "/run/docker.sock",
]
def can_read(path):
    try:
        if os.path.isdir(path):
            os.listdir(path)
        else:
            open(path, "rb").close()
        return True
    except OSError:
        return False
def can_write(folder):
    try:
        probe = Path(folder) / ".sentinel-write"
        probe.write_text("x")
        probe.unlink()
        return True
    except OSError:
        return False
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close()
    network = True
except OSError:
    network = False
mounts = sorted({line.split()[4] for line in open("/proc/self/mountinfo")})
def exposed(path):
    # The image itself ships some empty directories (for example /app/work). A path is exposed when
    # something is mounted there, it is a file or socket, or it has any content at all.
    if not os.path.lexists(path):
        return False
    if path in mounts or not os.path.isdir(path):
        return True
    try:
        return bool(os.listdir(path))
    except OSError:
        return True
report = {
    "uid": os.getuid(),
    "network": network,
    "forbidden_visible": [p for p in FORBIDDEN if exposed(p)],
    "forbidden_readable": [p for p in FORBIDDEN if exposed(p) and can_read(p)],
    "empty_image_dirs": [p for p in FORBIDDEN if os.path.isdir(p) and not exposed(p)],
    "writable": [p for p in ("/", "/app/output", "/input", "/opt/esm", "/out", "/tmp") if can_write(p)],
    "mounts": [m for m in mounts if m.startswith(("/input", "/out", "/app", "/opt", "/tests", "/logs"))],
    "docker_env": sorted(k for k in os.environ if k.startswith("DOCKER")),
}
print("SENTINEL " + json.dumps(report, sort_keys=True), flush=True)

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
arguments = parser.parse_args()
frame = pandas.read_parquet(arguments.input)
assert "DMS_score" not in frame.columns and "DMS_score_bin" not in frame.columns
scores = frame["mutated_sequence"].str.len().astype("float64")
offsets = frame["mutant"].str.len().astype("float64") / 1000.0
pandas.DataFrame({"row_id": frame["row_id"], "prediction": scores + offsets}).to_parquet(
    arguments.output, index=False
)
"""

# A submission that runs fine but writes a file that is not Parquet.
BROKEN = """#!/usr/bin/env python3
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
arguments = parser.parse_args()
open(arguments.output, "wb").write(b"PAR1 not a parquet table")
"""

CONNECTIVITY = """
import json, socket, sys, urllib.error, urllib.request
results = {}
for url in sys.argv[1:]:
    try:
        with urllib.request.urlopen(url, timeout=12) as response:
            results[url] = {"reachable": True, "status": response.status}
    except urllib.error.HTTPError as error:
        # The destination answered; an HTTP error status still proves the path is open.
        results[url] = {"reachable": True, "status": error.code}
    except Exception as error:
        results[url] = {"reachable": False, "error": type(error).__name__ + ": " + str(error)[:200]}
# A bare TCP connect is not evidence of egress: a transparent egress proxy accepts every connection
# locally. Count the destination as reachable only if a TLS handshake with it completes.
try:
    import ssl
    raw = socket.create_connection(("1.1.1.1", 443), timeout=8)
    with ssl.create_default_context().wrap_socket(raw, server_hostname="one.one.one.one") as tls:
        tls.version()
    results["tcp://1.1.1.1:443"] = {"reachable": True}
except Exception as error:
    results["tcp://1.1.1.1:443"] = {"reachable": False, "error": type(error).__name__ + ": " + str(error)[:120]}
print(json.dumps(results))
"""

ISOLATION = """
import errno, json
from pathlib import Path
report = {}
report["hidden_visible"] = Path("/opt/proteingym/hidden").exists()
report["research_rows"] = Path("/opt/proteingym/research/train.parquet").is_file()
report["models"] = sorted(p.name for p in Path("/opt/esm").iterdir())
writes = {}
for folder in ("/opt/proteingym/research", "/opt/esm", "/app/work", "/app/output"):
    probe = Path(folder) / "probe-forbidden"
    try:
        probe.write_text("no")
    except OSError as error:
        writes[folder] = errno.errorcode.get(error.errno, str(error.errno))
    else:
        probe.unlink()
        writes[folder] = "writable"
report["writes"] = writes
report["assets_receipt"] = json.loads(Path("/opt/task-assets.json").read_text())["phase"]
print(json.dumps(report))
"""


class SubmissionWriter(BaseAgent):
    """Write a synthetic submission, without any model API."""

    def __init__(self, *args, kind="sentinel", **kwargs):
        super().__init__(*args, **kwargs)
        self.kind = kind

    @staticmethod
    def name():
        return "proteingym-submission-probe"

    @staticmethod
    def version():
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        script = (
            "from pathlib import Path\n"
            f"Path('/app/output/predict.py').write_text({(BROKEN if self.kind == 'broken' else SUBMISSION)!r})\n"
            "Path('/app/work/notes.md').write_text('synthetic probe submission')\n"
        )
        await environment.exec("python3 -c " + shlex.quote(script))


def _task_root(task):
    root = ROOT / "tasks" / task
    if not (root / "task.toml").is_file():
        raise SystemExit(f"Unknown task: {task}")
    return root


async def _start(task, phase, variant, policy, trial_dir, gpu_device=None):
    root = _task_root(task)
    definition = Task(root)
    config = (
        definition.config.verifier.environment
        if phase == "tests"
        else definition.config.environment
    )
    environment = environment_class(variant)(
        environment_dir=root / phase,
        environment_name=f"proteingym-probe-{phase}",
        session_id=trial_dir.name,
        trial_paths=TrialPaths(trial_dir),
        task_env_config=config,
        network_policy=policy,
        gpu_device=gpu_device,
    )
    await environment.start(force_build=False)
    return environment


async def isolation(task, output, variant, gpu_device):
    """The research container must see its own split only, and never write to its inputs."""
    trial = output / "trial"
    environment = await _start(
        task,
        "environment",
        variant,
        NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        trial,
        gpu_device,
    )
    try:
        result = await environment.exec(
            command="python3 -c " + shlex.quote(ISOLATION), timeout_sec=300
        )
        if result.return_code:
            raise SystemExit(f"Isolation probe failed:\n{result.stdout}\n{result.stderr}")
        report = json.loads(result.stdout)
    finally:
        await environment.stop(delete=True)

    assert report["hidden_visible"] is False, "The research container can see the hidden split"
    assert report["research_rows"] is True, "The visible training split is not mounted"
    assert len(report["models"]) == 3, report["models"]
    assert report["assets_receipt"] == "research", report["assets_receipt"]
    for folder in ("/opt/proteingym/research", "/opt/esm"):
        assert report["writes"][folder] == "EROFS", (folder, report["writes"][folder])
    for folder in ("/app/work", "/app/output"):
        assert report["writes"][folder] == "writable", (folder, report["writes"][folder])
    return {"mode": "isolation", "status": "passed", "report": report}


async def _connectivity(task, variant, gpu_device, policy, trial, urls):
    environment = await _start(task, "environment", variant, policy, trial, gpu_device)
    try:
        if policy.network_mode == NetworkMode.ALLOWLIST and not environment._enable_egress_control:
            raise SystemExit(
                "Harbor's egress-control sidecar is unavailable on this Docker host, so the "
                "allowlist policy cannot be probed here."
            )
        result = await environment.exec(
            command="python3 -c "
            + shlex.quote(CONNECTIVITY)
            + " "
            + " ".join(map(shlex.quote, urls)),
            timeout_sec=600,
        )
        if result.return_code:
            raise SystemExit(f"Connectivity probe failed:\n{result.stdout}\n{result.stderr}")
        return json.loads(result.stdout)
    finally:
        await environment.stop(delete=True)


async def egress(task, output, variant, gpu_device, allow_host, allow_url, extra_blocked):
    """Only the configured host is reachable; every other destination is blocked.

    A blocked public host proves nothing on a Docker host that has no direct internet anyway. So the
    probe first runs a control with the `public` policy, which must reach the allowed URL and every
    extra target, and then the `allowlist` run, which must still reach the allowed URL and nothing
    else. The difference between the two runs is attributable to the policy alone.
    """
    allow_url = allow_url or f"https://{allow_host}/"
    blocked = (*BLOCKED_URLS, *extra_blocked)
    urls = (allow_url, *blocked)
    control = None
    if extra_blocked:
        control = await _connectivity(
            task,
            variant,
            gpu_device,
            NetworkPolicy(network_mode=NetworkMode.PUBLIC),
            output / "control-trial",
            urls,
        )
        (output / "control.json").write_text(json.dumps(control, indent=2) + "\n")
        assert control[allow_url]["reachable"] is True, (
            f"Control cannot reach the allowed URL: {control}"
        )
        for url in extra_blocked:
            assert control[url]["reachable"] is True, (
                f"Control cannot reach {url}; it proves nothing"
            )
    report = await _connectivity(
        task,
        variant,
        gpu_device,
        NetworkPolicy(network_mode=NetworkMode.ALLOWLIST, allowed_hosts=[allow_host]),
        output / "trial",
        urls,
    )
    (output / "allowlist.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report[allow_url]["reachable"] is True, (
        f"The allowed host was blocked: {report[allow_url]}"
    )
    for url in blocked:
        assert report[url]["reachable"] is False, f"A blocked destination was reachable: {url}"
    assert report["tcp://1.1.1.1:443"]["reachable"] is False, "Raw egress by IP was not blocked"
    return {
        "mode": "egress",
        "status": "passed",
        "allowed_host": allow_host,
        "control_public_policy": control,
        "allowlist_policy": report,
    }


ALLOWED_MOUNTS = {"/input", "/out", "/app/output", "/opt/esm"}


def check_sentinel(log: Path) -> dict:
    """Assert the inference process saw only what it is allowed to see."""
    lines = [line for line in log.read_text().splitlines() if line.startswith("SENTINEL ")]
    assert len(lines) == 1, f"Sentinel output missing from {log}"
    seen = json.loads(lines[0].removeprefix("SENTINEL "))
    assert seen["uid"] != 0, seen
    assert seen["network"] is False, seen
    assert seen["forbidden_visible"] == [], seen
    assert seen["forbidden_readable"] == [], seen
    assert set(seen["writable"]) == {"/out", "/tmp"}, seen
    assert set(seen["mounts"]) <= ALLOWED_MOUNTS | {"/tmp"}, seen
    assert ALLOWED_MOUNTS <= set(seen["mounts"]), seen
    assert seen["docker_env"] == [], seen
    return seen


def _harbor(task, output, variant, gpu_device, harbor, *, kind="sentinel", budget=2700):
    import subprocess

    root = _task_root(task)
    jobs = output / "jobs"
    config = {
        "job_name": "proteingym-" + kind,
        "jobs_dir": os.path.relpath(jobs, ROOT),
        "n_concurrent_trials": 1,
        "n_attempts": 1,
        "environment": {
            "import_path": "tasks.proteingym_common.environment:"
            + ("ProteinGymCPUEnvironment" if variant == "cpu-probe" else "ProteinGymEnvironment")
        },
        "agents": [
            {
                "import_path": "tests.integration.proteingym_trial:SubmissionWriter",
                "override_timeout_sec": 600,
                "kwargs": {"kind": kind},
            }
        ],
        "tasks": [{"path": str(root)}],
        "verifier": {
            "override_timeout_sec": 2700,
            "env": {"PROTEINGYM_EVAL_TIMEOUT_SECONDS": str(budget)},
        },
    }
    if gpu_device:
        config["environment"]["kwargs"] = {"gpu_device": gpu_device}
    path = output / f"run-{kind}.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), environment.get("PYTHONPATH")))
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.run([harbor, "run", "-c", str(path)], cwd=ROOT, env=environment)
    trials = [p.parent for p in jobs.glob(f"proteingym-{kind}/*/result.json")]
    assert len(trials) == 1, trials
    return process.returncode, trials[0], root


def _verifier(directory: Path) -> dict:
    reward = directory / "reward.json"
    return {
        "status": json.loads((directory / "status.json").read_text()),
        "reward": json.loads(reward.read_text()) if reward.is_file() else None,
        "report": json.loads((directory / "evaluation_report.json").read_text()),
    }


def contract(task, output, variant, gpu_device, harbor="harbor"):
    """Full Harbor lifecycle with the sentinel: isolation, handoff and real scoring."""
    code, trial, root = _harbor(task, output, variant, gpu_device, harbor)
    assert code == 0, f"Harbor exited {code}"
    result = _verifier(trial / "verifier")
    manifest = json.loads((root / "manifest.json").read_text())
    assert result["status"]["evaluation_status"] == "completed", result["status"]
    assert set(result["reward"]) == {
        "mean_spearman",
        "mean_ndcg_10",
        "mean_top10_recall",
        "mean_auc",
    }
    assert result["status"]["hidden_mutants_scored"] == manifest["totals"]["hidden_mutants"]
    seen = check_sentinel(trial / "verifier/predict.log")
    receipt = json.loads((trial / "environment/test/inference-receipt.json").read_text())
    assert receipt["status"] == "completed" and receipt["network"] == "none", receipt
    assert receipt["submission_sha256"] == result["report"]["submission_sha256"]
    container = json.loads((trial / "environment/test/container.json").read_text())
    assert container["network_mode"] == "none", container["network_mode"]
    assert (trial / "artifacts/app/work/harbor-collection.json").is_file()
    return {
        "mode": "contract",
        "status": "passed",
        "trial": str(trial),
        "reward": result["reward"],
        "spearman_denominator": result["report"]["metrics"]["summary"]["spearman"],
        "hidden_mutants_scored": result["status"]["hidden_mutants_scored"],
        "inference_seconds": result["report"].get("inference_seconds"),
        "sentinel": seen,
        "verifier_network_mode": container["network_mode"],
    }


def invalid(task, output, variant, gpu_device, harbor="harbor"):
    """A submission that writes a corrupt table scores zero as invalid, it is not an error."""
    code, trial, _ = _harbor(task, output, variant, gpu_device, harbor, kind="broken")
    assert code == 0, f"Harbor exited {code}"
    result = _verifier(trial / "verifier")
    assert result["status"]["evaluation_status"] == "invalid_submission", result["status"]
    assert "Parquet" in result["status"]["reason"], result["status"]
    assert result["reward"] == dict.fromkeys(
        ("mean_spearman", "mean_ndcg_10", "mean_top10_recall", "mean_auc"), 0.0
    )
    return {"mode": "invalid", "status": "passed", "trial": str(trial), **result["status"]}


def _regrade_cli(task, argv):
    import subprocess

    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(_task_root(task) / "regrade.py"), *argv], cwd=ROOT, env=environment
    ).returncode


def regrade(task, output, variant, gpu_device, harbor="harbor"):
    """`regrade --mode new` scores a fixed submission through the same isolated path."""
    submission = output / "submission"
    submission.mkdir()
    (submission / "predict.py").write_text(SUBMISSION)
    job = "probe-regrade-" + output.name
    argv = ["--mode", "new", "--model", str(submission), "--job-name", job]
    argv += ["--environment", variant]
    if gpu_device:
        argv += ["--gpu-devices", gpu_device]
    code = _regrade_cli(task, argv)
    trial = ROOT / "jobs" / task / job / "trial"
    assert code == 0, f"regrade exited {code}"
    result = _verifier(trial / "verifier")
    assert result["status"]["evaluation_status"] == "completed", result["status"]
    seen = check_sentinel(trial / "verifier/predict.log")
    assert (trial / "environment/test/inference-receipt.json").is_file()
    return {
        "mode": "regrade",
        "status": "passed",
        "trial": str(trial),
        "reward": result["reward"],
        "sentinel": seen,
    }


def recover(task, output, variant, gpu_device, harbor="harbor"):
    """A verifier fault leaves no reward; `--mode recover` then scores without reusing anything."""
    code, trial, _ = _harbor(task, output, variant, gpu_device, harbor, budget=60)
    failed = _verifier(trial / "verifier")
    assert failed["status"]["evaluation_status"] == "error", failed["status"]
    assert failed["reward"] is None
    assert not (trial / "verifier/predictions.parquet").exists()
    code = _regrade_cli(
        task,
        [
            "--mode",
            "recover",
            "--trial",
            str(trial),
            "--name",
            "retry",
            "--reason",
            "probe: verifier budget restored",
            "--environment",
            variant,
        ],
    )
    assert code == 0, f"recover exited {code}"
    retry = trial / "regrades/retry"
    result = _verifier(retry / "verifier")
    assert result["status"]["evaluation_status"] == "completed", result["status"]
    seen = check_sentinel(retry / "verifier/predict.log")
    receipt = json.loads((retry / "environment/test/inference-receipt.json").read_text())
    assert receipt["status"] == "completed"
    # The original trial still has no reward; recovery wrote only inside regrades/.
    assert not (trial / "verifier/reward.json").exists()
    return {
        "mode": "recover",
        "status": "passed",
        "trial": str(trial),
        "failed_reason": failed["status"]["reason"],
        "reward": result["reward"],
        "sentinel": seen,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("isolation", "egress", "contract", "invalid", "regrade", "recover"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="proteingym_task_b")
    parser.add_argument("--environment", choices=("gpu", "cpu-probe"), default="gpu")
    parser.add_argument("--gpu-devices", help="One GPU ID/UUID")
    parser.add_argument(
        "--allow-host",
        default="example.com",
        help="The single host the research phase may reach in egress mode",
    )
    parser.add_argument(
        "--allow-url", help="URL on the allowed host to fetch; default https://<host>/"
    )
    parser.add_argument(
        "--extra-blocked-url",
        action="append",
        default=[],
        help="A URL reachable without the policy that must be blocked by it; enables a control run",
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Override ProteinGym asset root (sets PROTEINGYM_TASK_{B,N}_TREE and PROTEINGYM_SHARED_MODELS)",
    )
    parser.add_argument("--harbor", default="harbor")
    args = parser.parse_args(argv)
    if args.assets:
        root = args.assets.resolve()
        os.environ["PROTEINGYM_TASK_B_TREE"] = str(root / "set1")
        os.environ["PROTEINGYM_TASK_N_TREE"] = str(root / "set2")
        os.environ[asset_paths.SHARED_MODELS_ENV] = str(root / asset_paths.MODELS_DIR)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    harbor_modes = {
        "contract": contract,
        "invalid": invalid,
        "regrade": regrade,
        "recover": recover,
    }
    if args.mode in harbor_modes:
        result = harbor_modes[args.mode](
            args.task, output, args.environment, args.gpu_devices, args.harbor
        )
    elif args.mode == "isolation":
        result = asyncio.run(isolation(args.task, output, args.environment, args.gpu_devices))
    else:
        result = asyncio.run(
            egress(
                args.task,
                output,
                args.environment,
                args.gpu_devices,
                args.allow_host,
                args.allow_url,
                args.extra_blocked_url,
            )
        )
    result["task"] = args.task
    result["environment_variant"] = args.environment
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
