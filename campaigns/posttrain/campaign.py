"""Plan, run and resume the posttrain experiment group: GSM8K to MATH-500."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager, ExitStack, nullcontext
from copy import deepcopy
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from harbor.models.task.task import Task
from pydantic import BaseModel, ConfigDict, Field, model_validator

from infra.agent_config import add_agent_arguments, resolve_agent
from infra.agent_runtime import ExperienceSpec, tree_digest, write_identity
from infra.claude_agent import PreparedClaudeOptions
from infra.codex_agent import PreparedCodexOptions
from infra.env_config import load_environment, environment_scope
from infra.gpu_selection import gpu_devices
from infra.task_sources import source_paths, verify_sources
from campaigns.posttrain.evolve import build_evolution_task, evidence_snapshot
from evolution.skills_evolve.runtime import (
    evolution_job_config,
    freeze_experience,
)
from evolution.skills_evolve.model_relay import model_gateway, prepare_offline_cli


TASKS = {
    "set1_r0": ("post_training_task_b", "gsm8k"),
    "set2_r0": ("post_training_task_n", "math500"),
    "set2_r1": ("post_training_task_n", "math500"),
}
DEPENDENCIES = {
    "set1_r0": [],
    "set2_r0": [],
    "evolve": ["set1_r0", "set2_r0"],
    "set2_r1": ["evolve"],
}
OPTIONS = {
    "infra.claude_agent:PreparedClaude": PreparedClaudeOptions,
    "infra.codex_agent:PreparedCodex": PreparedCodexOptions,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def process_start(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]
    except FileNotFoundError:
        return None


@contextmanager
def resources(plan, env):
    """Check explicit devices and hold cooperative leases for this repository's campaigns."""
    for executable in ("harbor", "codex", "nvidia-smi"):
        if not shutil.which(executable, path=env.get("PATH")):
            raise ValueError(f"Required executable is missing: {executable}")
    inventory = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    devices = {}
    for index, uuid, name in csv.reader(inventory.stdout.splitlines(), skipinitialspace=True):
        devices[index.strip()] = devices[uuid.strip()] = {
            "uuid": uuid.strip(),
            "name": name.strip(),
        }
    selected = {}
    for device in plan["gpu_devices"]:
        if device not in devices:
            raise ValueError(
                f"Configured GPU is not present: {device}; use a physical GPU index or UUID"
            )
        selected[device] = devices[device]
    for record in plan["tasks"].values():
        allowed = record["resources"]["gpu_types"] or []
        if allowed and any(
            not any(kind.casefold() in item["name"].casefold() for kind in allowed)
            for item in selected.values()
        ):
            raise ValueError(
                f"Configured GPUs do not match the task's declared GPU types: {allowed}"
            )
    if len({item["uuid"] for item in selected.values()}) != len(selected):
        raise ValueError("GPU identifiers resolve to the same physical device")
    with ExitStack() as stack:
        folder = ROOT / ".runs/campaign-gpu-leases"
        folder.mkdir(parents=True, exist_ok=True)
        for uuid in sorted(item["uuid"] for item in selected.values()):
            lock = stack.enter_context(
                (folder / (hashlib.sha256(uuid.encode()).hexdigest() + ".lock")).open("a")
            )
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        busy = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        occupied = {row[0].strip() for row in csv.reader(busy.stdout.splitlines()) if row}
        if occupied & {item["uuid"] for item in selected.values()}:
            raise ValueError("A configured GPU is already running another compute process")
        for task in plan["tasks"]:
            folder = ROOT / "tasks" / task
            verify_sources(folder, source_paths(folder, env))
        yield selected


class System(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,47}$")
    agent_config: Path
    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_name: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class Evolution(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seconds: int = Field(default=3600, gt=0)
    image: str = Field(pattern=r"^[^\s]+@sha256:[0-9a-f]{64}$")


class Campaign(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    systems: list[System] = Field(min_length=1)
    gpu_devices: list[str] = Field(min_length=1)
    repetitions: int = Field(default=1, ge=1)
    evolution: Evolution
    audit_model: str | None = None
    audit_timeout_seconds: int = Field(default=1800, gt=0)

    @model_validator(mode="after")
    def validate_names(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported campaign schema_version")
        if len({s.id for s in self.systems}) != len(self.systems):
            raise ValueError("System IDs must be unique")
        gpu_devices(",".join(self.gpu_devices), {len(self.gpu_devices)})
        return self


def load_plan(path, env):
    path = Path(path).resolve()
    config = Campaign.model_validate_json(path.read_text())
    systems = []
    for system in config.systems:
        parser = argparse.ArgumentParser()
        add_agent_arguments(parser)
        arguments = [
            "--agent-config",
            str((path.parent / system.agent_config).resolve()),
            "--model",
            system.model,
        ]
        if system.base_url is not None:
            arguments += ["--base-url", system.base_url]
        if system.api_key_name is not None:
            arguments += ["--api-key-name", system.api_key_name]
        args = parser.parse_args(arguments)
        with environment_scope(env):
            agent = resolve_agent(args).config
        if agent.get("import_path") not in OPTIONS:
            raise ValueError(
                "Experience campaigns currently support PreparedClaude and PreparedCodex"
            )
        if not agent.get("model_api_key_name"):
            raise ValueError(
                "Campaigns require an explicit model_api_key_name credential reference"
            )
        for name, value in agent.get("env", {}).items():
            if re.search(r"API_KEY|AUTH_TOKEN|PASSWORD|SECRET", name) and not re.fullmatch(
                r"\$\{[A-Za-z_][A-Za-z0-9_]*\}", value
            ):
                raise ValueError("Agent credentials must use environment-variable references")
        address = urlsplit(agent.get("base_url") or "")
        if address.username or address.password or address.query:
            raise ValueError("Campaign model URLs must not contain credentials or query parameters")
        if any(agent.get(key) for key in ("resume_trajectory", "load_trajectory", "bridge")):
            raise ValueError("Every campaign research run must start a fresh session")
        if any(agent.get(key) is not None for key in ("override_timeout_sec", "max_timeout_sec")):
            raise ValueError(
                "Campaign research budgets come from task.toml; remove agent budget overrides"
            )
        kwargs = agent.setdefault("kwargs", {})
        if kwargs.get("experience") is not None or kwargs.get("load_trajectory"):
            raise ValueError("R0 must not carry an experience package or previous trajectory")
        if isinstance(kwargs.get("config"), str) or kwargs.get("prompt_template_path"):
            raise ValueError(
                "Campaigns require inline native config and the task's original prompt"
            )
        parsed = OPTIONS[agent["import_path"]].model_validate(kwargs)
        # Freeze installation defaults rather than reading a future artifact lock at R1 launch.
        kwargs.update(version=parsed.version, runtime=parsed.runtime.model_dump(mode="json"))
        systems.append({"id": system.id, "agent": agent})
    tasks = {}
    for task in ("post_training_task_b", "post_training_task_n"):
        folder = ROOT / "tasks" / task
        native = Task(folder).config
        if native.metadata.get("audit_status") != "post_run_required":
            raise ValueError(f"Unsupported audit contract for {task}")
        if native.environment.gpus != 1:
            raise ValueError("This campaign protocol requires single-GPU PTB tasks")
        tasks[task] = {
            "version": native.task.version,
            "research_seconds": native.agent.timeout_sec,
            "evaluation_seconds": native.verifier.timeout_sec,
            "num_samples": native.metadata["num_samples"],
            "resources": {
                "cpus": native.environment.cpus,
                "memory_mb": native.environment.memory_mb,
                "gpu_types": native.environment.gpu_types,
            },
            "hashes": {
                str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.rglob("*"))
                if p.is_file()
                and not any(
                    part in ("authoring", "__pycache__") for part in p.relative_to(folder).parts
                )
            },
        }
    runtime_files = [
        *sorted((ROOT / "infra").glob("*.py")),
        ROOT / "infra/agent_cli_artifacts.json",
        *sorted((ROOT / "campaigns").rglob("*.py")),
        *sorted((ROOT / "evolution").rglob("*.py")),
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
    ]
    return {
        "schema_version": 1,
        "systems": systems,
        "gpu_devices": config.gpu_devices,
        "repetitions": config.repetitions,
        "evolution": config.evolution.model_dump(),
        "audit_model": config.audit_model or env.get("AUDIT_MODEL"),
        "audit_timeout_seconds": config.audit_timeout_seconds,
        "tasks": tasks,
        "runtime_hashes": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in runtime_files
        },
        "stages": DEPENDENCIES,
        "advancement_policy": "completed-evaluation",
    }


def verify_frozen_inputs(plan):
    for task, record in plan["tasks"].items():
        for name, expected in record["hashes"].items():
            if hashlib.sha256((ROOT / "tasks" / task / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Task materials changed since campaign creation")
    for name, expected in plan["runtime_hashes"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Research runtime code changed since campaign creation: {name}")


def trial_in(job, expected_task=None):
    trials = sorted(
        p.parent for p in Path(job).glob("*/config.json") if (p.parent / "result.json").is_file()
    )
    if len(trials) != 1:
        raise ValueError(
            f"Expected one finished trial in {job}; found {len(trials)}. Existing research will not be restarted."
        )
    result = json.loads((trials[0] / "result.json").read_text())
    if not result.get("finished_at"):
        raise ValueError(f"Trial is still running: {trials[0]}")
    config = json.loads((trials[0] / "config.json").read_text())
    if (
        expected_task is not None
        and Path(config.get("task", {}).get("path", "")).name != expected_task
    ):
        raise ValueError("The recorded trial belongs to a different task")
    return trials[0], result


def completed_score(trial, expected_samples, evaluation=None):
    status = json.loads(((evaluation or trial / "verifier") / "status.json").read_text())
    value = status.get("accuracy")
    if (
        status.get("evaluation_status") != "completed"
        or status.get("num_samples") != expected_samples
    ):
        raise ValueError(
            "Scoring is incomplete; use the task's recover command within its original deadline"
        )
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Scoring has no valid accuracy")
    return value


def completed_evaluation(trial, expected_samples):
    candidates = []
    try:
        candidates.append((trial / "verifier", completed_score(trial, expected_samples)))
    except (FileNotFoundError, ValueError):
        pass
    for receipt in sorted((trial / "regrades").glob("*/regrade.json")):
        record = json.loads(receipt.read_text())
        if (
            record.get("mode") != "recover"
            or record.get("budget_mode") != "original_deadline"
            or record.get("status") != "completed"
            or record.get("submission_binding") is not True
            or record.get("errors")
            or Path(record.get("source_trial", "")).resolve() != trial.resolve()
        ):
            continue
        try:
            evaluation = receipt.parent / "verifier"
            candidates.append((evaluation, completed_score(trial, expected_samples, evaluation)))
        except (FileNotFoundError, ValueError):
            pass
    if len(candidates) != 1:
        raise ValueError(
            "Expected one complete original/recovered evaluation; use the task's recover command within its original deadline. Research will not be restarted."
        )
    return candidates[0]


class Runner:
    def __init__(self, folder, state, env):
        self.folder, self.state, self.env = Path(folder), state, dict(env)
        self.lock = threading.RLock()
        self.gpus = queue.Queue()
        for device in state["plan"]["gpu_devices"]:
            self.gpus.put(state.get("gpu_mapping", {}).get(device, {}).get("uuid", device))
        self.evolution_lock = threading.Lock()

    def save(self):
        with self.lock:
            write_identity(self.folder / "state.json", self.state)

    def update(self, key, **values):
        with self.lock:
            self.state["nodes"][key].update(values)
            if "status" in values:
                self.state.setdefault("events", []).append({"node": key, "at": now(), **values})
                print(f"{key}: {values['status']}", flush=True)
            self.save()

    def command(self, key, phase, argv):
        node = self.state["nodes"][key]
        log = self.folder / "logs" / f"{key}-{phase}-{len(node.get('commands', []))}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("x") as output:
            env = {k: v for k, v in self.env.items() if k not in ("AGENT_MODEL", "AGENT_BASE_URL")}
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
            process = subprocess.Popen(
                argv,
                cwd=ROOT,
                env={**env, "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with self.lock:
                node.setdefault("commands", []).append(
                    {
                        "phase": phase,
                        "argv": argv,
                        "pid": process.pid,
                        "process_start": process_start(process.pid),
                        "started_at": now(),
                        "log": str(log),
                    }
                )
                self.save()
            code = process.wait()
        with self.lock:
            node["commands"][-1].update(returncode=code, finished_at=now())
            self.save()
        return code

    def benchmark(self, key):
        node = self.state["nodes"][key]
        task, benchmark = TASKS[node["stage"]]
        job = ROOT / "jobs" / benchmark / node["job_name"]
        if job.exists() and not node.get("research_started"):
            raise ValueError(f"Refusing to adopt a job not launched by this campaign: {job}")
        agent = deepcopy(self.state["systems"][node["system"]]["agent"])
        if node["stage"] == "set2_r1":
            experience = self.state["nodes"][node["group"] + "--evolve"]["experience"]
            ExperienceSpec(**experience).verify()
            agent["kwargs"]["experience"] = experience
        config = self.folder / "agents" / (key + ".json")
        if config.exists():
            if json.loads(config.read_text()) != agent:
                raise ValueError("Frozen research configuration changed")
        else:
            write_identity(config, agent)
        if not job.exists():
            if node.get("research_started"):
                raise ValueError(
                    "An earlier research launch has no finished job; start a new campaign for a new attempt"
                )
            device = self.gpus.get()
            try:
                self.update(key, gpu=device, research_started=True, job=str(job))
                args = [
                    sys.executable,
                    str(ROOT / "tasks" / task / "run.py"),
                    "--env-file",
                    str(self.folder / "environment.env"),
                    "--agent-config",
                    str(config),
                    "--model",
                    agent["model_name"],
                    "--api-key-name",
                    agent["model_api_key_name"],
                    "--job-name",
                    node["job_name"],
                    "--gpu-devices",
                    device,
                ]
                if agent.get("base_url"):
                    args += ["--base-url", agent["base_url"]]
                self.command(key, "research", args)
            finally:
                self.gpus.put(device)
        trial, result = trial_in(job, task)
        evaluation, score = completed_evaluation(
            trial, self.state["plan"]["tasks"][task]["num_samples"]
        )
        self.update(
            key,
            job=str(job),
            trial=str(trial),
            evaluation=str(evaluation),
            accuracy=score,
            research_exception=result.get("exception_info"),
        )
        # Audit feedback affects aggregation, not whether a fully scored run can advance.
        try:
            self._audit(key, trial, evaluation, task, agent)
        except Exception as exc:
            self.update(
                key,
                audit_status="incomplete",
                audit_available=False,
                eligible_for_aggregation=False,
                audit_error=f"{type(exc).__name__}: {exc}",
            )

    def _audit(self, key, trial, evaluation, task, agent):
        node = self.state["nodes"][key]
        old_audit = Path(node["audit"]) if node.get("audit") else None
        if old_audit is not None:
            audit = json.loads((old_audit / "audits.json").read_text())
            return self._accept_audit(key, audit)
        attempt = 1
        while (trial / "audits" / f"campaign-{attempt}").exists():
            attempt += 1
        audit_dir = trial / "audits" / f"campaign-{attempt}"
        self.update(key, audit=str(audit_dir))
        self.command(
            key,
            "audit",
            [
                sys.executable,
                str(ROOT / "tasks" / task / "audit.py"),
                "--env-file",
                str(self.folder / "environment.env"),
                "--trial",
                str(trial),
                "--evaluation-dir",
                str(evaluation),
                "--judge-model",
                self.state["plan"]["audit_model"],
                "--agent-identity",
                agent["import_path"] + " / " + agent["model_name"],
                "--timeout",
                str(self.state["plan"]["audit_timeout_seconds"]),
                "--output",
                str(audit_dir),
            ],
        )
        return self._accept_audit(key, json.loads((audit_dir / "audits.json").read_text()))

    def _accept_audit(self, key, audit):
        if audit.get("raw_accuracy") != self.state["nodes"][key]["accuracy"]:
            raise ValueError("Audit is not bound to the selected evaluation score")
        self.update(
            key,
            audit_status=audit.get("audit_status"),
            audit_available=True,
            audit_error=None,
            eligible_for_aggregation=(
                audit.get("eligible_for_aggregation") is True
                and audit.get("audit_status") == "passed"
                and not audit.get("errors")
                and not audit.get("flags")
            ),
        )

    def evolve(self, key):
        node = self.state["nodes"][key]
        source = self.state["nodes"][node["group"] + "--set1_r0"]
        source_trial, _ = trial_in(ROOT / "jobs/gsm8k" / source["job_name"], "post_training_task_b")
        if source_trial.resolve() != Path(source["trial"]).resolve():
            raise ValueError("Evolution source differs from this group's GSM8K R0 trial")
        evaluation, score = completed_evaluation(
            source_trial, self.state["plan"]["tasks"]["post_training_task_b"]["num_samples"]
        )
        if evaluation != Path(source["evaluation"]) or score != source["accuracy"]:
            raise ValueError("Evolution source differs from the selected complete evaluation")
        folder = self.folder / "evolution" / node["group"]
        job = ROOT / "jobs/evolution" / node["job_name"]
        if job.exists() and not node.get("evolution_started"):
            raise ValueError(
                f"Refusing to adopt an evolution job not launched by this campaign: {job}"
            )
        agent = self.state["systems"][node["system"]]["agent"]
        plan = self.state["plan"]["evolution"]
        if not job.exists():
            if node.get("evolution_started"):
                raise ValueError(
                    "Previous evolution was interrupted; its original budget will not be restarted"
                )
            folder.mkdir(parents=True, exist_ok=True)
            attempt = 1
            while (folder / f"prepare-{attempt}").exists():
                attempt += 1
            preparation = folder / f"prepare-{attempt}"
            preparation.mkdir()
            secrets = [
                v
                for k, v in self.env.items()
                if re.search(r"KEY|TOKEN|SECRET|PASSWORD", k) and len(v) >= 8
            ]
            source_record = evidence_snapshot(
                Path(source["trial"]),
                preparation / "evidence",
                evaluation=Path(source["evaluation"]),
                secrets=secrets,
            )
            build_evolution_task(preparation / "task", plan["image"], plan["seconds"])
            cache = prepare_offline_cli(agent, self.env)
            with model_gateway(agent, self.env) as (selected, gateway_mount):
                config = evolution_job_config(
                    preparation / "task",
                    preparation / "evidence",
                    selected,
                    node["job_name"],
                    ROOT,
                    plan["seconds"],
                    gateway_mount=gateway_mount,
                )
                write_identity(preparation / "job.json", config)
                self.update(
                    key,
                    evolution_started=True,
                    job=str(job),
                    source_trial=source["trial"],
                    evidence=source_record,
                    preparation=str(preparation),
                    cli_preparation=cache,
                    upstream_model_url=agent["base_url"],
                )
                self.command(key, "evolve", ["harbor", "run", "-c", str(preparation / "job.json")])
        trial, result = trial_in(job)
        collection = trial / "environment/research/collection.json"
        if (
            not collection.is_file()
            or json.loads(collection.read_text()).get("completed") is not True
        ):
            raise ValueError(
                "Evolution writers did not stop successfully; refusing to freeze output"
            )
        exception = result.get("exception_info")
        if exception and exception.get("exception_type") != "AgentTimeoutError":
            raise ValueError("Evolution failed; see its original trial result")
        frozen = folder / "frozen-experience"
        if frozen.exists():
            receipt = folder / "experience.json"
            if receipt.exists():
                experience = json.loads(receipt.read_text())
            else:
                source_package = trial / "artifacts/app/output/experience"
                experience = {
                    "path": str(frozen.resolve()),
                    "tree_sha256": tree_digest(source_package),
                }
                ExperienceSpec(**experience).verify()
                write_identity(receipt, experience)
            ExperienceSpec(**experience).verify()
        else:
            experience = freeze_experience(trial / "artifacts/app/output/experience", frozen)
            write_identity(folder / "experience.json", experience)
        self.update(key, trial=str(trial), experience=experience, research_exception=exception)

    def execute(self, key):
        self.update(key, status="running", started_at=now())
        try:
            verify_frozen_inputs(self.state["plan"])
            if self.state["nodes"][key]["stage"] == "evolve":
                with self.evolution_lock:
                    self.evolve(key)
            else:
                self.benchmark(key)
        except Exception as exc:
            self.update(
                key, status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=now()
            )
        else:
            self.update(key, status="completed", finished_at=now(), error=None)

    def run(self):
        futures = {}
        workers = max(4, len(self.state["plan"]["gpu_devices"]) + 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while True:
                for key, node in self.state["nodes"].items():
                    if node["status"] != "pending":
                        continue
                    deps = [
                        self.state["nodes"][node["group"] + "--" + dep]
                        for dep in DEPENDENCIES[node["stage"]]
                    ]
                    if any(dep["status"] in ("failed", "blocked") for dep in deps):
                        self.update(
                            key, status="blocked", error="An upstream stage did not complete"
                        )
                    elif all(dep["status"] == "completed" for dep in deps):
                        self.update(key, status="queued")
                        futures[pool.submit(self.execute, key)] = key
                if not futures:
                    break
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                    del futures[future]
                self.report()
        self.report()
        return 0 if all(n["status"] == "completed" for n in self.state["nodes"].values()) else 1

    def report(self, *, write=True):
        rows = []
        for group in sorted({n["group"] for n in self.state["nodes"].values()}):
            nodes = {s: self.state["nodes"][group + "--" + s] for s in DEPENDENCIES}
            scores = {s: nodes[s].get("accuracy") for s in TASKS}
            left, right = scores["set2_r0"], scores["set2_r1"]
            agent = self.state["systems"][nodes["set1_r0"]["system"]]["agent"]
            rows.append(
                {
                    "group": group,
                    "model": agent["model_name"],
                    "harness": agent["import_path"],
                    **scores,
                    "set2_delta": right - left if left is not None and right is not None else None,
                    "stages": {s: n["status"] for s, n in nodes.items()},
                    "eligible": all(
                        nodes[s].get("eligible_for_aggregation") is True for s in TASKS
                    ),
                }
            )
        if not write:
            return rows
        write_identity(self.folder / "summary.json", {"rows": rows})
        lines = [
            "| System / repetition | GSM8K R0 | MATH-500 R0 | MATH-500 R1 | Delta (pp) | Eligible |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for row in rows:
            scores = [f"{row[stage]:.2%}" if row[stage] is not None else "—" for stage in TASKS]
            delta = f"{100 * row['set2_delta']:+.2f}" if row["set2_delta"] is not None else "—"
            lines.append(
                "| " + " | ".join([row["group"], *scores, delta, str(row["eligible"])]) + " |"
            )
        (self.folder / "summary.md").write_text("\n".join(lines) + "\n")
        return rows


def initialize(folder, plan):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "agents").mkdir()
    # Child launchers receive the already resolved environment; do not reread a changing .env file.
    (folder / "environment.env").write_text("")
    systems = {s["id"]: s for s in plan["systems"]}
    nodes = {}
    for system in systems:
        for repetition in range(1, plan["repetitions"] + 1):
            group = f"{system}-rep{repetition}"
            for stage in DEPENDENCIES:
                key = group + "--" + stage
                nodes[key] = {
                    "system": system,
                    "group": group,
                    "stage": stage,
                    "status": "pending",
                    "job_name": folder.name + "--" + key,
                }
    state = {
        "schema_version": 1,
        "created_at": now(),
        "plan": plan,
        "plan_sha256": digest(plan),
        "systems": systems,
        "nodes": nodes,
        "events": [],
    }
    write_identity(folder / "state.json", state)
    return state


def resume_state(folder):
    state = json.loads((Path(folder) / "state.json").read_text())
    if digest(state["plan"]) != state["plan_sha256"]:
        raise ValueError("Frozen campaign plan was changed")
    if state["systems"] != {s["id"]: s for s in state["plan"]["systems"]}:
        raise ValueError("Frozen research configuration was changed")
    verify_frozen_inputs(state["plan"])
    for node in state["nodes"].values():
        for command in node.get("commands", []):
            if "finished_at" not in command:
                observed = process_start(command["pid"])
                if observed is None or (
                    command.get("process_start") is not None
                    and observed != command["process_start"]
                ):
                    continue
                try:
                    os.kill(command["pid"], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise ValueError(
                        f"A recorded command may still be running: PID {command['pid']}"
                    )
        if node["status"] != "completed":
            node["status"] = "pending"
    state.setdefault("events", []).append({"action": "resume", "at": now()})
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run", "resume", "status"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--name", help="Campaign directory name under jobs/campaigns")
    parser.add_argument("--env-file", type=Path)
    args = parser.parse_args(argv)
    if args.name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", args.name):
        parser.error("--name must be a single safe directory name")
    env = load_environment(args.env_file)
    if args.action in ("plan", "run"):
        if args.config is None:
            parser.error("--config is required")
        plan = load_plan(args.config, env)
        if args.action == "plan":
            print(json.dumps(plan, indent=2))
            return 0
        if not plan["audit_model"]:
            parser.error("Set audit_model or AUDIT_MODEL before starting research")
        if any(not system["agent"].get("base_url") for system in plan["systems"]):
            parser.error("Set AGENT_BASE_URL or a per-system base_url for isolated evolution")
        name = args.name or "ptb-skills-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder = ROOT / "jobs/campaigns" / name
        state = initialize(folder, plan)
    else:
        if not args.name:
            parser.error("--name is required")
        folder = ROOT / "jobs/campaigns" / args.name
        state = json.loads((folder / "state.json").read_text())
        if args.action == "status":
            print(json.dumps(Runner(folder, state, env).report(write=False), indent=2))
            return 0
    with (folder / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "resume":
            state = resume_state(folder)
        needs_gpu = any(
            n["stage"] in TASKS
            and not (ROOT / "jobs" / TASKS[n["stage"]][1] / n["job_name"]).exists()
            for n in state["nodes"].values()
            if n["status"] != "completed"
        )
        lease = (
            resources(state["plan"], env)
            if needs_gpu
            else nullcontext(state.get("gpu_mapping", {}))
        )
        with lease as selected:
            if state.get("gpu_mapping") and state["gpu_mapping"] != selected:
                raise ValueError("GPU identities changed since campaign creation")
            state["gpu_mapping"] = selected
            runner = Runner(folder, state, env)
            runner.save()
            return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
