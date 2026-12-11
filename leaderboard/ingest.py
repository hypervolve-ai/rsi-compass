"""Ingest verified Harbor trial or Posttrain campaign artifacts into leaderboard entries."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leaderboard.aggregate import DEFAULT_ENTRIES_DIR, DEFAULT_REGISTRY, load_leaderboard
from leaderboard.schema import (
    AuditStatus,
    EvaluationStatus,
    EvolutionEntry,
    MeasurementRecord,
    ResearchEntry,
    TaskSpec,
)


def _canonical_submission_digest(submission_path: Path) -> str | None:
    if not submission_path.is_file():
        return None
    payload = json.loads(submission_path.read_text(encoding="utf-8"))
    hashes = payload.get("sha256")
    if isinstance(hashes, str) and hashes:
        return hashes
    if isinstance(hashes, dict) and hashes:
        encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
    return None


def _normalize_eval_status(raw: str | None) -> EvaluationStatus:
    if raw == "completed":
        return "completed"
    if raw == "invalid_submission":
        return "invalid_submission"
    if raw == "incomplete":
        return "incomplete"
    if raw in ("error", "infrastructure_error"):
        return "infrastructure_error"
    raise ValueError(f"Unsupported evaluation_status in status.json: {raw!r}")


def _extract_audit_info(audit_file: Path, task: TaskSpec) -> tuple[AuditStatus, list[str], bool]:
    if not audit_file.is_file():
        default_status: AuditStatus = "optional" if task.audit_policy == "optional" else "not_run"
        return default_status, [], False
    report = json.loads(audit_file.read_text(encoding="utf-8"))
    raw_status = report.get("audit_status", "incomplete")
    if raw_status not in ("passed", "flagged", "incomplete", "not_run", "optional"):
        raise ValueError(f"Unsupported audit_status in {audit_file}: {raw_status!r}")
    raw_flags = report.get("flags", [])
    if isinstance(raw_flags, dict):
        flags = sorted(key for key, value in raw_flags.items() if value)
    elif isinstance(raw_flags, list):
        flags = [str(item) for item in raw_flags]
    else:
        flags = []
    audit_eligible = bool(report.get("eligible_for_aggregation", False))
    return raw_status, flags, audit_eligible


def extract_trial_measurement(
    trial_dir: Path,
    task: TaskSpec,
    *,
    evaluation_dir: Path | None = None,
    audit_dir: Path | None = None,
    source_ref: str | None = None,
    cost_usd: float | None = None,
    gpu_hours: float | None = None,
    notes: str | None = None,
) -> MeasurementRecord:
    """Extract a validated MeasurementRecord from a Harbor trial's verifier and audit outputs."""
    trial_dir = Path(trial_dir)
    eval_dir = Path(evaluation_dir) if evaluation_dir is not None else trial_dir / "verifier"
    status_file = eval_dir / "status.json"
    if not status_file.is_file():
        raise FileNotFoundError(f"Missing verifier status report: {status_file}")
    status_payload = json.loads(status_file.read_text(encoding="utf-8"))
    eval_status = _normalize_eval_status(status_payload.get("evaluation_status"))

    recorded_version = status_payload.get("task_version")
    if recorded_version is not None and str(recorded_version) != task.task_version:
        raise ValueError(
            f"Trial task_version {recorded_version!r} does not match registry "
            f"version {task.task_version!r} for {task.id}"
        )

    raw_score: float | None = None
    score: float | None = None
    reward_file = eval_dir / "reward.json"
    if eval_status == "completed":
        if not reward_file.is_file():
            raise FileNotFoundError(f"Completed evaluation missing reward.json: {reward_file}")
        rewards = json.loads(reward_file.read_text(encoding="utf-8"))
        if task.metric_key not in rewards:
            raise ValueError(
                f"Metric {task.metric_key!r} not found in {reward_file}; keys={sorted(rewards)}"
            )
        value = rewards[task.metric_key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Non-finite reward for {task.metric_key}: {value!r}")
        raw_score = float(value)
        score = round(raw_score * task.display_scale_factor, 6)
    elif eval_status == "invalid_submission":
        raw_score = 0.0
        score = 0.0

    resolved_audit_dir = Path(audit_dir) if audit_dir is not None else trial_dir / "audits"
    audit_status, audit_flags, audit_eligible = _extract_audit_info(
        resolved_audit_dir / "audits.json", task
    )

    if eval_status != "completed":
        eligible = False
    elif task.audit_policy == "gate":
        eligible = audit_status == "passed" and audit_eligible
    else:
        # Both 'objective' (JEV) and 'optional' (ProteinGym) use objective completion
        # for aggregation eligibility while preserving any recorded audit status/flags.
        eligible = bool(status_payload.get("eligible_for_aggregation", True))

    submission_digest = _canonical_submission_digest(eval_dir / "submission.json")
    resolved_ref = source_ref
    if resolved_ref is None:
        try:
            resolved_ref = trial_dir.resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            resolved_ref = str(trial_dir)

    return MeasurementRecord(
        score=score,
        raw_score=raw_score if task.display_scale_factor != 1.0 else None,
        n_runs=1,
        task_version=task.task_version,
        evaluation_status=eval_status,
        audit_status=audit_status,
        audit_flags=audit_flags,
        eligible_for_aggregation=eligible,
        verification_level="verified_artifact",
        cost_usd=cost_usd,
        gpu_hours=gpu_hours,
        submission_sha256=submission_digest,
        source_ref=resolved_ref,
        notes=notes,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def ingest_trial(
    *,
    trial_dir: Path,
    task_id: str,
    system_id: str,
    method_id: str | None = None,
    method_name: str | None = None,
    display_name: str | None = None,
    harness: str | None = None,
    model: str | None = None,
    evaluation_dir: Path | None = None,
    audit_dir: Path | None = None,
    cost_usd: float | None = None,
    gpu_hours: float | None = None,
    notes: str | None = None,
    registry_path: Path = DEFAULT_REGISTRY,
    entries_dir: Path = DEFAULT_ENTRIES_DIR,
    write: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Build or update a research/evolution entry JSON from a Harbor trial directory."""
    loaded = load_leaderboard(registry_path=registry_path, entries_dir=entries_dir)
    tasks = loaded.registry.task_map()
    if task_id not in tasks:
        raise ValueError(f"Unknown task_id: {task_id!r}")
    task = tasks[task_id]
    measurement = extract_trial_measurement(
        trial_dir,
        task,
        evaluation_dir=evaluation_dir,
        audit_dir=audit_dir,
        cost_usd=cost_usd,
        gpu_hours=gpu_hours,
        notes=notes,
    )

    if method_id is None:
        target = entries_dir / "research" / f"{system_id}.json"
        if target.is_file():
            entry = ResearchEntry.model_validate(json.loads(target.read_text(encoding="utf-8")))
        else:
            if not (display_name and harness and model):
                raise ValueError(
                    "Creating a new research entry requires --display-name, --harness and --model"
                )
            entry = ResearchEntry(
                schema_version=1,
                system_id=system_id,
                display_name=display_name,
                harness=harness,
                model=model,
                results={},
            )
        entry.results[task_id] = measurement
        payload = entry.model_dump(exclude_none=True)
    else:
        entry_id = f"{system_id}__{method_id}"
        target = entries_dir / "evolution" / f"{entry_id}.json"
        if target.is_file():
            evo = EvolutionEntry.model_validate(json.loads(target.read_text(encoding="utf-8")))
        else:
            evo = EvolutionEntry(
                schema_version=1,
                entry_id=entry_id,
                base_system_id=system_id,
                method_id=method_id,
                method_name=method_name or method_id,
            )
        bucket = {
            "base": evo.in_task_si,
            "near": evo.near_transfer_si,
            "gap": evo.cross_gap_si,
        }[task.tier]
        bucket[task_id] = measurement
        payload = evo.model_dump(exclude_none=True)

    if write:
        _write_json(target, payload)
        # Re-validate the full leaderboard to guarantee cross-file consistency.
        load_leaderboard(registry_path=registry_path, entries_dir=entries_dir)
    return target, payload


def ingest_posttrain_campaign(
    *,
    campaign_dir: Path,
    system_id: str,
    method_id: str = "skills-evolve",
    method_name: str = "Skills Evolve",
    group_filter: str | None = None,
    display_name: str | None = None,
    harness: str | None = None,
    model: str | None = None,
    registry_path: Path = DEFAULT_REGISTRY,
    entries_dir: Path = DEFAULT_ENTRIES_DIR,
    write: bool = False,
) -> list[tuple[Path, dict[str, Any]]]:
    """Import GSM8K R0, MATH-500 R0 and MATH-500 R1 from a Posttrain campaign summary."""
    campaign_dir = Path(campaign_dir)
    summary_path = campaign_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing campaign summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = summary.get("rows", [])
    if not rows:
        raise ValueError(f"Campaign summary has no rows: {summary_path}")
    if group_filter is not None:
        matched = [row for row in rows if row.get("group") == group_filter]
        if len(matched) != 1:
            raise ValueError(f"Expected 1 row matching group={group_filter!r}, got {len(matched)}")
        row = matched[0]
    elif len(rows) == 1:
        row = rows[0]
    else:
        raise ValueError(
            "Campaign summary contains multiple groups; pass --group to choose one explicitly"
        )

    loaded = load_leaderboard(registry_path=registry_path, entries_dir=entries_dir)
    tasks = loaded.registry.task_map()
    task_b = tasks["post_training_task_b"]
    task_n = tasks["post_training_task_n"]
    eligible = bool(row.get("eligible", False))
    audit_status: AuditStatus = "passed" if eligible else "incomplete"
    try:
        source_ref = campaign_dir.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        source_ref = str(campaign_dir)

    def _from_accuracy(value: Any, task: TaskSpec) -> MeasurementRecord | None:
        if value is None:
            return None
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Non-finite campaign score for {task.id}: {value!r}")
        raw = float(value)
        return MeasurementRecord(
            score=round(raw * task.display_scale_factor, 6),
            raw_score=raw,
            n_runs=1,
            task_version=task.task_version,
            evaluation_status="completed",
            audit_status=audit_status,
            eligible_for_aggregation=eligible,
            verification_level="verified_artifact",
            source_ref=f"{source_ref}/summary.json#{row['group']}",
        )

    research_path = entries_dir / "research" / f"{system_id}.json"
    if research_path.is_file():
        research = ResearchEntry.model_validate(
            json.loads(research_path.read_text(encoding="utf-8"))
        )
    else:
        research = ResearchEntry(
            schema_version=1,
            system_id=system_id,
            display_name=display_name or str(row.get("model", system_id)),
            harness=harness or str(row.get("harness", "unknown")),
            model=model or str(row.get("model", system_id)),
            results={},
        )

    b_rec = _from_accuracy(row.get("set1_r0"), task_b)
    n_r0_rec = _from_accuracy(row.get("set2_r0"), task_n)
    n_r1_rec = _from_accuracy(row.get("set2_r1"), task_n)
    if b_rec is not None:
        research.results["post_training_task_b"] = b_rec
    if n_r0_rec is not None:
        research.results["post_training_task_n"] = n_r0_rec

    entry_id = f"{system_id}__{method_id}"
    evo_path = entries_dir / "evolution" / f"{entry_id}.json"
    if evo_path.is_file():
        evo = EvolutionEntry.model_validate(json.loads(evo_path.read_text(encoding="utf-8")))
    else:
        evo = EvolutionEntry(
            schema_version=1,
            entry_id=entry_id,
            base_system_id=system_id,
            method_id=method_id,
            method_name=method_name,
        )
    if n_r1_rec is not None:
        evo.near_transfer_si["post_training_task_n"] = n_r1_rec

    updates = [
        (research_path, research.model_dump(exclude_none=True)),
        (evo_path, evo.model_dump(exclude_none=True)),
    ]
    if write:
        for path, payload in updates:
            _write_json(path, payload)
        load_leaderboard(registry_path=registry_path, entries_dir=entries_dir)
    return updates
