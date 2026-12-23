"""Host-side Harbor Task B evaluation, GPU slot leasing, and outcome parsing.

Task-family adapters supply a :class:`FamilySearchSpec` describing how to launch Task B and how to
validate its completed verifier outputs. This module never imports ``tasks/`` or
``evolution/families/``, preserving strict one-way layering.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from evolution.search.algorithm import Evaluation
from evolution.search.store import Node
from evolution.skills_evolve.runner import CLAUDE_MODEL_ALIAS_KEYS, SAFE_JOB_NAME_RE
from evolution.skills_evolve.runtime import trial_in
from infra.agent_runtime import write_identity
from infra.gpu_selection import gpu_devices as normalize_gpu_devices
from infra.task_launcher import (
    format_env_kwarg_cli_args,
    merge_environment_kwargs,
    validate_environment_import_path,
)

__all__ = [
    "FamilySearchSpec",
    "HarborTaskEvaluator",
    "NearTaskSpec",
    "ResolvedTaskOptions",
    "TrialOutcome",
    "build_candidate_agent_config",
    "parse_gpu_slots",
    "parse_standard_trial_outcome",
]


@dataclass(frozen=True)
class TrialOutcome:
    """Parsed evaluation outcome for one finished Harbor trial."""

    status: str  # "completed" | "invalid_submission" | "broken"
    reward: float | None = None
    reason: str | None = None
    trial: str | None = None
    evaluation: str = "verifier"
    metrics: dict[str, Any] | None = None


@dataclass(frozen=True)
class NearTaskSpec:
    """Held-out Task N specification for optional post-evolution transfer evaluation."""

    task_name: str
    task_run_script: Path
    jobs_dir: Path
    metric_key: str
    gpus_per_trial: int
    parse_trial_outcome_fn: Callable[[Path, Path | None], TrialOutcome]
    supports_task_hours: bool = False
    valid_task_hours: tuple[int, ...] = ()
    default_task_hours: int | None = None
    supports_task_gpus: bool = False


@dataclass(frozen=True)
class ResolvedTaskOptions:
    """Family-resolved extra CLI flags and per-worker slot flags for task launchers."""

    task_args: tuple[str, ...] = ()
    slot_args: tuple[tuple[str, ...], ...] | None = None
    near_task_args: tuple[str, ...] = ()
    plan_fields: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FamilySearchSpec:
    """Task-family contract supplied by ``evolution/families/<family>/`` to closed-loop search."""

    family_name: str
    task_name: str
    task_run_script: Path
    jobs_dir: Path
    metric_key: str
    gpus_per_trial: int
    default_turn_seconds: int
    guidance: str
    evidence_snapshot_fn: Callable[..., dict[str, Any]]
    parse_trial_outcome_fn: Callable[[Path, Path | None], TrialOutcome]
    supports_task_hours: bool = False
    valid_task_hours: tuple[int, ...] = ()
    default_task_hours: int | None = None
    supports_task_gpus: bool = False
    near_task: NearTaskSpec | None = None
    archive_summary_fn: Callable[[Path, Path], dict[str, str]] | None = None
    add_cli_args_fn: Callable[[argparse.ArgumentParser], None] | None = None
    extract_cli_options_fn: Callable[[argparse.Namespace], dict[str, Any]] | None = None
    resolve_task_options_fn: Callable[..., ResolvedTaskOptions] | None = None


def parse_gpu_slots(
    gpu_devices: str | None,
    *,
    gpus_per_trial: int,
    parallel: int,
) -> list[str | None]:
    """Partition ``--gpu-devices`` into non-overlapping GPU slots for concurrent workers."""
    if gpus_per_trial == 0:
        if gpu_devices is not None:
            raise ValueError("This task family is CPU-only and does not accept --gpu-devices")
        return [None] * parallel

    if gpu_devices is None:
        if parallel > 1:
            raise ValueError(
                f"--gpu-devices is required when --parallel={parallel} on a GPU task family "
                "(preventing concurrent trials from colliding on the same GPU)"
            )
        return [None]

    raw_devices = [part.strip() for part in gpu_devices.split(",") if part.strip()]
    normalized = normalize_gpu_devices(",".join(raw_devices), {len(raw_devices)})
    devices = normalized.split(",")
    if len(devices) % gpus_per_trial != 0:
        raise ValueError(
            f"--gpu-devices count ({len(devices)}) must be a multiple of GPUs per trial "
            f"({gpus_per_trial})"
        )
    slots = [
        ",".join(devices[i : i + gpus_per_trial]) for i in range(0, len(devices), gpus_per_trial)
    ]
    if parallel > len(slots):
        raise ValueError(
            f"--parallel ({parallel}) exceeds available GPU slots ({len(slots)} from "
            f"{len(devices)} devices with {gpus_per_trial} GPU(s) per trial)"
        )
    return slots[:parallel]


def build_candidate_agent_config(
    base_agent_config_path: Path,
    experience: dict[str, str] | None,
    *,
    import_path: str,
    model: str | None = None,
    base_url: str | None = None,
    api_key_name: str | None = None,
) -> dict[str, Any]:
    """Derive a clean AgentConfig referencing env vars only, attaching ``experience`` if present."""
    agent = deepcopy(json.loads(Path(base_agent_config_path).read_text(encoding="utf-8")))
    if model is not None:
        agent["model_name"] = model
        if import_path == "infra.claude_agent:PreparedClaude":
            env_map = agent.get("env")
            if isinstance(env_map, dict):
                for key in CLAUDE_MODEL_ALIAS_KEYS:
                    if key in env_map:
                        env_map[key] = model
    if base_url is not None:
        agent["base_url"] = base_url
    if api_key_name is not None:
        agent["model_api_key_name"] = api_key_name
    kwargs = agent.setdefault("kwargs", {})
    if experience is not None:
        kwargs["experience"] = deepcopy(experience)
    else:
        kwargs.pop("experience", None)
    return agent


def parse_standard_trial_outcome(
    trial: Path,
    *,
    metric_key: str,
    evaluation: Path | None = None,
    validate_completed_fn: Callable[[Path, dict[str, Any]], Any] | None = None,
    status_reward_key: str | None = None,
) -> TrialOutcome:
    """Read verifier ``status.json`` and ``reward.json`` into a 3-state :class:`TrialOutcome`."""
    trial = Path(trial).resolve()
    eval_dir = Path(evaluation).resolve() if evaluation is not None else (trial / "verifier")
    try:
        eval_rel = str(eval_dir.relative_to(trial))
    except ValueError:
        return TrialOutcome(
            status="broken",
            reason=f"evaluation directory escapes trial root: {eval_dir}",
            trial=str(trial),
        )

    status_path = eval_dir / "status.json"
    if not status_path.is_file():
        return TrialOutcome(
            status="broken",
            reason=f"missing {eval_rel}/status.json",
            trial=str(trial),
            evaluation=eval_rel,
        )
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return TrialOutcome(
            status="broken",
            reason=f"unreadable {eval_rel}/status.json: {error}",
            trial=str(trial),
            evaluation=eval_rel,
        )

    eval_status = status.get("evaluation_status")
    if eval_status == "invalid_submission":
        return TrialOutcome(
            status="invalid_submission",
            reward=None,
            reason=str(status.get("reason") or "invalid_submission"),
            trial=str(trial),
            evaluation=eval_rel,
        )
    if eval_status != "completed":
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=str(status.get("reason") or f"evaluation_status={eval_status!r}"),
            trial=str(trial),
            evaluation=eval_rel,
        )
    if status.get("eligible_for_aggregation") is False:
        return TrialOutcome(
            status="broken",
            reward=None,
            reason="evaluation marked eligible_for_aggregation=false",
            trial=str(trial),
            evaluation=eval_rel,
        )

    if validate_completed_fn is not None:
        try:
            validate_completed_fn(eval_dir, status)
        except Exception as error:
            return TrialOutcome(
                status="broken",
                reward=None,
                reason=f"feedback validation failed: {error}",
                trial=str(trial),
                evaluation=eval_rel,
            )

    reward_value: float | None = None
    reward_path = eval_dir / "reward.json"
    rewards_doc: dict[str, Any] = {}
    if reward_path.is_file():
        try:
            rewards_doc = json.loads(reward_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            return TrialOutcome(
                status="broken",
                reward=None,
                reason=f"unreadable {eval_rel}/reward.json: {error}",
                trial=str(trial),
                evaluation=eval_rel,
            )
        if metric_key in rewards_doc:
            reward_value = rewards_doc[metric_key]

    if reward_value is None and status_reward_key is not None and status_reward_key in status:
        reward_value = status[status_reward_key]

    if type(reward_value) not in (int, float) or not math.isfinite(float(reward_value)):
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"missing or non-finite reward for metric {metric_key!r}",
            trial=str(trial),
            evaluation=eval_rel,
        )

    return TrialOutcome(
        status="completed",
        reward=float(reward_value),
        reason=None,
        trial=str(trial),
        evaluation=eval_rel,
        metrics=rewards_doc or {metric_key: float(reward_value)},
    )


def _safe_eval_job_name(prefix: str, node_id: int, replicate: int, attempt: int) -> str:
    suffix = f"-n{node_id:03d}-r{replicate}" + (f"-t{attempt}" if attempt > 1 else "")
    candidate = f"{prefix}{suffix}"
    if len(candidate) <= 96 and SAFE_JOB_NAME_RE.fullmatch(candidate):
        return candidate
    digest = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:8]
    max_prefix = 96 - len(suffix) - len(digest) - 1
    trimmed = prefix[: max(1, max_prefix)].rstrip("._-") or "evo"
    return f"{trimmed}-{digest}{suffix}"


class HarborTaskEvaluator:
    """Concurrent host-side evaluator invoking ``tasks/<task_b>/run.py`` with GPU slot leasing."""

    def __init__(
        self,
        *,
        spec: FamilySearchSpec,
        evolution_job_name: str,
        base_agent_config_path: Path,
        agent_import_path: str,
        replicates: int = 1,
        max_retries: int = 1,
        gpu_slots: list[str | None] | None = None,
        extra_task_args: Sequence[str] = (),
        slot_args: Sequence[Sequence[str]] | None = None,
        task_hours: int | None = None,
        task_gpus: int | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key_name: str | None = None,
        env_file: Path | None = None,
        env: dict[str, str] | None = None,
        env_import_path: str | None = None,
        env_backend: str | None = None,
        env_kwargs: dict[str, Any] | list[tuple[str, Any]] | None = None,
        root: Path | None = None,
        subprocess_runner: Callable[[list[str], Path, Path, dict[str, str]], int] | None = None,
    ) -> None:
        if env_import_path is not None and env_backend is not None:
            raise ValueError("Cannot combine --env-import-path with --env-backend")
        if env_import_path is not None:
            validate_environment_import_path(env_import_path)
        if env_backend is not None:
            validate_environment_import_path(env_backend, flag="--env-backend")
        self.spec = spec
        self.evolution_job_name = evolution_job_name
        self.base_agent_config_path = Path(base_agent_config_path).resolve()
        self.agent_import_path = agent_import_path
        self.replicates = replicates
        self.max_retries = max_retries
        self.extra_task_args = tuple(str(arg) for arg in extra_task_args)
        self.task_hours = task_hours
        self.task_gpus = task_gpus
        self.model = model
        self.base_url = base_url
        self.api_key_name = api_key_name
        self.env_file = Path(env_file).resolve() if env_file is not None else None
        self.env = dict(env) if env is not None else {}
        self.env_import_path = env_import_path
        self.env_backend = env_backend
        self.env_kwargs = merge_environment_kwargs(env_kwargs)
        self.root = (
            Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        )
        self.subprocess_runner = subprocess_runner

        slots = list(gpu_slots) if gpu_slots is not None else [None]
        if slot_args is not None:
            per_slot = [tuple(str(arg) for arg in args) for args in slot_args]
            if len(per_slot) != len(slots):
                raise ValueError(
                    f"slot_args length ({len(per_slot)}) must match worker slot count ({len(slots)})"
                )
        else:
            per_slot = [() for _ in slots]
        self._slots: asyncio.Queue[tuple[str | None, tuple[str, ...]]] = asyncio.Queue()
        for gpu_slot, worker_args in zip(slots, per_slot):
            self._slots.put_nowait((gpu_slot, worker_args))

    def build_command(
        self,
        *,
        agent_config_path: Path,
        job_name: str,
        gpu_slot: str | None,
        slot_args: Sequence[str] = (),
    ) -> list[str]:
        """Assemble the task ``run.py`` CLI command line for one replicate."""
        cmd = [
            sys.executable,
            "-B",
            str(self.spec.task_run_script),
            "--agent-config",
            str(agent_config_path),
            "--job-name",
            job_name,
        ]
        # Forward explicit agent overrides so .env AGENT_MODEL / AGENT_BASE_URL cannot clobber them.
        if self.model is not None:
            cmd += ["--model", self.model]
        if self.base_url is not None:
            cmd += ["--base-url", self.base_url]
        if self.api_key_name is not None:
            cmd += ["--api-key-name", self.api_key_name]
        if self.spec.supports_task_hours and self.task_hours is not None:
            cmd += ["--hours", str(self.task_hours)]
        if self.spec.supports_task_gpus and self.task_gpus is not None:
            cmd += ["--gpus", str(self.task_gpus)]
        if gpu_slot is not None and self.spec.gpus_per_trial > 0:
            cmd += ["--gpu-devices", gpu_slot]
        if self.extra_task_args:
            cmd += list(self.extra_task_args)
        if slot_args:
            cmd += [str(arg) for arg in slot_args]
        if self.env_file is not None:
            cmd += ["--env-file", str(self.env_file)]
        if self.env_import_path is not None:
            cmd += ["--env-import-path", self.env_import_path]
        elif self.env_backend is not None:
            cmd += ["--env-backend", self.env_backend]
        if self.env_kwargs:
            cmd += format_env_kwarg_cli_args(self.env_kwargs)
        return cmd

    async def evaluate_config(
        self,
        agent_config_path: Path,
        eval_dir: Path,
        *,
        label: str = "near",
    ) -> Evaluation:
        """Evaluate an existing frozen ``agent_config_path`` (e.g. held-out Task N transfer)."""
        eval_dir = Path(eval_dir)
        eval_dir.mkdir(parents=True, exist_ok=True)
        slot_entry = await self._slots.get()
        gpu_slot, worker_args = slot_entry
        try:
            outcomes: list[dict[str, Any]] = []
            for replicate in range(1, self.replicates + 1):
                outcome = await asyncio.to_thread(
                    self._run_replicate_with_retries,
                    0,
                    replicate,
                    Path(agent_config_path).resolve(),
                    eval_dir,
                    gpu_slot,
                    slot_args=worker_args,
                    label=label,
                )
                outcomes.append(outcome)
            evaluation = Evaluation.from_outcomes(eval_dir, outcomes)
            write_identity(
                eval_dir / "evaluation.json",
                {
                    "task_name": self.spec.task_name,
                    "metric_key": self.spec.metric_key,
                    "agent_config": str(Path(agent_config_path).resolve()),
                    "reward": evaluation.reward,
                    "invalid": evaluation.invalid,
                    "broken": evaluation.broken,
                    "error": evaluation.error,
                    "primary_trial": evaluation.primary_trial,
                    "primary_evaluation": evaluation.primary_evaluation,
                    "outcomes": outcomes,
                },
            )
            return evaluation
        finally:
            self._slots.put_nowait(slot_entry)

    async def measure(self, node: Node, eval_dir: Path) -> Evaluation:
        """Evaluate ``node`` across ``replicates`` runs, leasing one worker slot."""
        eval_dir = Path(eval_dir)
        eval_dir.mkdir(parents=True, exist_ok=True)

        agent_config_path = eval_dir.parent / "agent-config.json"
        agent_config = build_candidate_agent_config(
            self.base_agent_config_path,
            node.fields.get("experience"),
            import_path=self.agent_import_path,
            model=self.model,
            base_url=self.base_url,
            api_key_name=self.api_key_name,
        )
        write_identity(agent_config_path, agent_config)

        slot_entry = await self._slots.get()
        gpu_slot, worker_args = slot_entry
        try:
            outcomes: list[dict[str, Any]] = []
            for replicate in range(1, self.replicates + 1):
                outcome = await asyncio.to_thread(
                    self._run_replicate_with_retries,
                    node.id,
                    replicate,
                    agent_config_path,
                    eval_dir,
                    gpu_slot,
                    slot_args=worker_args,
                )
                outcomes.append(outcome)
            evaluation = Evaluation.from_outcomes(eval_dir, outcomes)
            write_identity(
                eval_dir / "evaluation.json",
                {
                    "node_id": node.id,
                    "metric_key": self.spec.metric_key,
                    "reward": evaluation.reward,
                    "invalid": evaluation.invalid,
                    "broken": evaluation.broken,
                    "error": evaluation.error,
                    "primary_trial": evaluation.primary_trial,
                    "primary_evaluation": evaluation.primary_evaluation,
                    "outcomes": outcomes,
                },
            )
            return evaluation
        finally:
            self._slots.put_nowait(slot_entry)

    def _run_replicate_with_retries(
        self,
        node_id: int,
        replicate: int,
        agent_config_path: Path,
        eval_dir: Path,
        gpu_slot: str | None,
        *,
        slot_args: Sequence[str] = (),
        label: str | None = None,
    ) -> dict[str, Any]:
        last_record: dict[str, Any] = {
            "replicate": replicate,
            "status": "broken",
            "reward": None,
            "reason": "no attempts executed",
        }
        prefix = f"{self.evolution_job_name}-{label}" if label else self.evolution_job_name
        for attempt in range(1, self.max_retries + 2):
            job_name = _safe_eval_job_name(prefix, node_id, replicate, attempt)
            job_dir = self.spec.jobs_dir / job_name

            # On resume, reuse an already-finished non-broken trial instead of re-launching.
            if job_dir.exists():
                existing = self._inspect_job_dir(job_dir, job_name, replicate, attempt)
                if existing["status"] in ("completed", "invalid_submission"):
                    return existing
                last_record = existing
                continue

            cmd = self.build_command(
                agent_config_path=agent_config_path,
                job_name=job_name,
                gpu_slot=gpu_slot,
                slot_args=slot_args,
            )
            log_path = eval_dir / f"r{replicate}-try{attempt}.log"
            rc = self._exec_subprocess(cmd, log_path)
            record = self._inspect_job_dir(job_dir, job_name, replicate, attempt, exit_code=rc)
            record["log"] = str(log_path)
            record["gpu_slot"] = gpu_slot
            if slot_args:
                record["slot_args"] = list(slot_args)
            last_record = record
            if record["status"] in ("completed", "invalid_submission"):
                return record
        return last_record

    def _exec_subprocess(self, cmd: list[str], log_path: Path) -> int:
        # Keep the symlinked venv bin/ directory (do not resolve sys.executable) so `harbor` resolves.
        bin_dir = str(Path(sys.executable).parent)
        sub_env = dict(self.env) if self.env else dict(os.environ)
        existing_path = sub_env.get("PATH", "")
        if bin_dir not in existing_path.split(os.pathsep):
            sub_env["PATH"] = os.pathsep.join(filter(None, (bin_dir, existing_path)))
        if self.subprocess_runner is not None:
            return int(self.subprocess_runner(cmd, self.root, log_path, sub_env))
        with log_path.open("wb") as stream:
            completed = subprocess.run(
                cmd,
                cwd=self.root,
                env=sub_env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return int(completed.returncode)

    def _inspect_job_dir(
        self,
        job_dir: Path,
        job_name: str,
        replicate: int,
        attempt: int,
        *,
        exit_code: int | None = None,
    ) -> dict[str, Any]:
        try:
            trial, _ = trial_in(job_dir, expected_task=self.spec.task_name)
        except Exception as error:
            reason = f"task launch exited {exit_code}; {error}" if exit_code else str(error)
            return {
                "replicate": replicate,
                "attempt": attempt,
                "job_name": job_name,
                "job_dir": str(job_dir),
                "trial": None,
                "evaluation": None,
                "status": "broken",
                "reward": None,
                "reason": reason,
            }

        outcome = self.spec.parse_trial_outcome_fn(trial, None)
        return {
            "replicate": replicate,
            "attempt": attempt,
            "job_name": job_name,
            "job_dir": str(job_dir),
            "trial": outcome.trial or str(trial),
            "evaluation": outcome.evaluation,
            "status": outcome.status,
            "reward": outcome.reward,
            "reason": outcome.reason,
            "metrics": outcome.metrics,
        }
