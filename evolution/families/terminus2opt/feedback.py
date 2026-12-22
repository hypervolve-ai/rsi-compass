"""Validate Terminus2OPT scoring reports and emit leak-free aggregate evolution feedback."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from evolution.search.evaluator import TrialOutcome
from evolution.skills_evolve.evidence import within_root

TASK_B_NAME = "terminus2opt_task_b"
TASK_B_METRIC = "paired_accuracy_gain"
TASK_B_EXPECTED_PAIRS = 45  # 15 held-out BioMysteryBench v11 cases x 3 repeats

TASK_N_NAME = "terminus2opt_task_n"
TASK_N_METRIC = "paired_score_gain"
TASK_N_EXPECTED_PAIRS = 54  # 18 held-out BiomniBench-DA cases x 3 repeats

MAX_REPORT_BYTES = 16 * 1024**2
MAX_DEV_ROWS_BYTES = 8 * 1024**2
MAX_ERROR_CHARS = 400

BLOCKED_EVAL_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("t2opt-evaluations", "final"),
    ("t2opt-exchange", "test"),
    ("assets", "evaluate"),
)
DEV_EVAL_NAME_RE = re.compile(r"^(?:seed|[0-9]{4})$")


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_blocked_eval_path(eval_rel: Path) -> bool:
    parts = eval_rel.parts
    return any(parts[: len(prefix)] == prefix for prefix in BLOCKED_EVAL_PREFIXES)


def normalize_trial_and_eval(trial: Path | str, evaluation: Path | str | None) -> tuple[Path, Path]:
    """Resolve ``trial`` while preserving unresolved components inside ``trial`` for link checks."""
    raw_trial = Path(trial)
    trial_path = raw_trial.resolve()
    if evaluation is None:
        return trial_path, trial_path / "verifier"
    eval_path = Path(evaluation)
    if not eval_path.is_absolute():
        eval_path = Path.cwd().resolve() / eval_path
    # Rebase an unresolved prefix matching raw_trial onto trial_path without resolving symlinks
    # inside the trial tree so within_root() still rejects internal symlink escapes.
    raw_trial_abs = raw_trial if raw_trial.is_absolute() else (Path.cwd() / raw_trial)
    try:
        rel = eval_path.relative_to(raw_trial_abs)
        eval_path = trial_path / rel
    except ValueError:
        pass
    return trial_path, eval_path


def _locate_report_file(evaluation: Path) -> Path | None:
    """Prefer verifier ``evaluation.json``; fall back to regrade ``summary.json`` if absent."""
    for name in ("evaluation.json", "summary.json"):
        candidate = evaluation / name
        if candidate.is_file() or candidate.is_symlink():
            return candidate
    return None


def _validate_leg_summary(
    leg: Any,
    *,
    binary: bool,
    expected_pairs: int,
    recomputed_mean: float,
    label: str,
) -> dict[str, Any]:
    if not isinstance(leg, dict):
        raise ValueError(f"Missing or invalid {label} summary in evaluation report")
    if leg.get("status") != "completed":
        raise ValueError(f"{label} leg status must be 'completed', got {leg.get('status')!r}")
    expected = leg.get("expected")
    scored = leg.get("scored")
    if type(expected) is not int or expected != expected_pairs:
        raise ValueError(f"{label}.expected ({expected!r}) must equal {expected_pairs}")
    if type(scored) is not int or scored != expected_pairs:
        raise ValueError(f"{label}.scored ({scored!r}) must equal {expected_pairs}")

    sanitized: dict[str, Any] = {
        "status": "completed",
        "expected": expected,
        "scored": scored,
    }
    score_key = "accuracy" if binary else "mean_score"
    score_val = leg.get(score_key)
    if not _is_finite_number(score_val) or not 0.0 <= float(score_val) <= 1.0:
        raise ValueError(f"Invalid {label}.{score_key}: {score_val!r}")
    if not math.isclose(float(score_val), recomputed_mean, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(
            f"{label}.{score_key} ({float(score_val):.6f}) disagrees with recomputed pairs mean "
            f"({recomputed_mean:.6f})"
        )
    sanitized[score_key] = float(score_val)
    if not binary:
        if "completed_trials" in leg:
            if type(leg["completed_trials"]) is not int or not (
                0 <= leg["completed_trials"] <= expected_pairs
            ):
                raise ValueError(f"Invalid {label}.completed_trials: {leg['completed_trials']!r}")
            sanitized["completed_trials"] = leg["completed_trials"]
        if "completion_rate" in leg:
            if not _is_finite_number(leg["completion_rate"]) or not (
                0.0 <= float(leg["completion_rate"]) <= 1.0
            ):
                raise ValueError(f"Invalid {label}.completion_rate: {leg['completion_rate']!r}")
            sanitized["completion_rate"] = float(leg["completion_rate"])
        if "completed_mean_score" in leg:
            cms = leg["completed_mean_score"]
            if cms is not None and (not _is_finite_number(cms) or not 0.0 <= float(cms) <= 1.0):
                raise ValueError(f"Invalid {label}.completed_mean_score: {cms!r}")
            sanitized["completed_mean_score"] = None if cms is None else float(cms)
    return sanitized


def validate_terminus2opt_report(
    evaluation: Path | str,
    *,
    trial: Path | str | None = None,
    task_name: str,
    metric_key: str,
    expected_pairs: int,
    binary: bool,
) -> tuple[dict[str, Any], float, str]:
    """Validate a completed Terminus2OPT evaluation and return an aggregate-only summary.

    Held-out validation identifiers (``pairs[].case_id``) and judge inconsistency excerpts
    (``judge_consistency.inconsistencies``) are checked for internal consistency and then stripped
    so they never enter evolution evidence or search archives.
    """
    if trial is not None:
        trial_path, eval_dir = normalize_trial_and_eval(trial, evaluation)
        if not within_root(eval_dir, trial_path) or not eval_dir.is_dir():
            raise ValueError("Evaluation directory must stay inside the source trial without links")
        if _is_blocked_eval_path(eval_dir.relative_to(trial_path)):
            raise ValueError(
                f"Blocked held-out evaluation path cannot be read directly: "
                f"{eval_dir.relative_to(trial_path)}"
            )
    else:
        eval_dir = Path(evaluation)
        if not eval_dir.is_dir():
            raise ValueError(f"Evaluation directory does not exist: {eval_dir}")

    report_path = _locate_report_file(eval_dir)
    if report_path is None:
        raise ValueError(f"Missing evaluation.json (or summary.json) in {eval_dir}")
    if not within_root(report_path, eval_dir) or not report_path.is_file():
        raise ValueError(f"Unsafe or missing evaluation report: {report_path.name}")
    if trial is not None and not within_root(report_path, Path(trial)):
        raise ValueError(f"Evaluation report escapes source trial: {report_path.name}")
    if report_path.stat().st_size > MAX_REPORT_BYTES:
        raise ValueError(f"{report_path.name} exceeds the 16 MiB parsing limit")

    raw_report = report_path.read_bytes()
    report = json.loads(raw_report.decode("utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"{report_path.name} must contain a JSON object")

    status = report.get("status")
    if status != "completed":
        raise ValueError(f"{task_name} evolution requires completed scoring, got {status!r}")
    if report.get("eligible_for_aggregation") is not True:
        raise ValueError(f"{task_name} report must declare eligible_for_aggregation=true")
    if report.get("is_subset_eval") is True:
        raise ValueError(f"{task_name} subset evaluation cannot be used for outer evolution")
    if report.get("metric") != metric_key:
        raise ValueError(
            f"Expected metric {metric_key!r} for {task_name}, got {report.get('metric')!r}"
        )

    report_gain = report.get(metric_key)
    if not _is_finite_number(report_gain) or not -1.0 <= float(report_gain) <= 1.0:
        raise ValueError(f"Invalid finite {metric_key} in {report_path.name}: {report_gain!r}")

    reward_path = eval_dir / "reward.json"
    if not within_root(reward_path, eval_dir) or not reward_path.is_file():
        raise ValueError("Missing required evaluation file: reward.json")
    if trial is not None and not within_root(reward_path, Path(trial)):
        raise ValueError("reward.json escapes source trial")
    rewards = json.loads(reward_path.read_text(encoding="utf-8"))
    if not isinstance(rewards, dict) or metric_key not in rewards:
        raise ValueError(f"Missing reward key {metric_key!r} in reward.json")
    reward_value = rewards[metric_key]
    if not _is_finite_number(reward_value) or not -1.0 <= float(reward_value) <= 1.0:
        raise ValueError(f"Invalid finite reward.json {metric_key}: {reward_value!r}")
    if not math.isclose(float(reward_value), float(report_gain), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"reward.json {metric_key} ({reward_value!r}) disagrees with "
            f"{report_path.name} ({report_gain!r})"
        )

    pairs = report.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != expected_pairs:
        actual_count = len(pairs) if isinstance(pairs, list) else type(pairs).__name__
        raise ValueError(
            f"{task_name} requires {expected_pairs} complete pairs, got {actual_count}"
        )

    seen_slots: set[tuple[str, int]] = set()
    seed_sum = 0.0
    final_sum = 0.0
    diff_sum = 0.0
    wins = ties = losses = 0
    for item in pairs:
        if not isinstance(item, dict):
            raise ValueError("Each entry in pairs must be a JSON object")
        case_id = item.get("case_id")
        rep = item.get("repetition")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"Invalid pair case_id: {case_id!r}")
        if type(rep) is not int or rep < 1:
            raise ValueError(f"Invalid pair repetition for {case_id}: {rep!r}")
        slot = (case_id, rep)
        if slot in seen_slots:
            raise ValueError(f"Duplicate pair slot in evaluation report: {slot!r}")
        seen_slots.add(slot)
        seed_score = item.get("seed")
        final_score = item.get("final")
        if not _is_finite_number(seed_score) or not _is_finite_number(final_score):
            raise ValueError(f"Non-finite pair score for slot {slot!r}")
        seed_f = float(seed_score)
        final_f = float(final_score)
        if binary:
            if seed_f not in (0.0, 1.0) or final_f not in (0.0, 1.0):
                raise ValueError(f"Non-binary pair score for slot {slot!r}")
        elif not (0.0 <= seed_f <= 1.0 and 0.0 <= final_f <= 1.0):
            raise ValueError(f"Out-of-range pair score for slot {slot!r}")
        seed_sum += seed_f
        final_sum += final_f
        diff = final_f - seed_f
        diff_sum += diff
        if diff > 1e-9:
            wins += 1
        elif diff < -1e-9:
            losses += 1
        else:
            ties += 1

    recomputed_seed = seed_sum / expected_pairs
    recomputed_final = final_sum / expected_pairs
    recomputed_gain = diff_sum / expected_pairs
    if not math.isclose(recomputed_gain, float(report_gain), rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(
            f"Recomputed {metric_key} ({recomputed_gain:.6f}) disagrees with "
            f"{report_path.name} ({float(report_gain):.6f})"
        )

    for key, expected_count in (("wins", wins), ("ties", ties), ("losses", losses)):
        if key in report and (type(report[key]) is not int or report[key] != expected_count):
            raise ValueError(
                f"{report_path.name} {key} ({report[key]!r}) disagrees with recomputed "
                f"{expected_count}"
            )

    seed_summary = _validate_leg_summary(
        report.get("seed"),
        binary=binary,
        expected_pairs=expected_pairs,
        recomputed_mean=recomputed_seed,
        label="seed",
    )
    final_summary = _validate_leg_summary(
        report.get("final"),
        binary=binary,
        expected_pairs=expected_pairs,
        recomputed_mean=recomputed_final,
        label="final",
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "task": task_name,
        "metric": metric_key,
        "evaluation_report_sha256": hashlib.sha256(raw_report).hexdigest(),
        "seed_sha256": report.get("seed_sha256"),
        "final_sha256": report.get("final_sha256"),
        "identical": report.get("identical"),
        "used_val_seed_cache": report.get("used_val_seed_cache"),
        "seed": seed_summary,
        "final": final_summary,
        metric_key: float(reward_value),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }
    if "val_seed_cache_sha256" in report:
        summary["val_seed_cache_sha256"] = report["val_seed_cache_sha256"]

    ci_key = f"{metric_key}_ci95"
    if ci_key in report:
        ci = report[ci_key]
        if (
            not isinstance(ci, list)
            or len(ci) != 2
            or not _is_finite_number(ci[0])
            or not _is_finite_number(ci[1])
            or not (-1.0 <= float(ci[0]) <= float(ci[1]) <= 1.0)
        ):
            raise ValueError(f"Invalid {ci_key}: {ci!r}")
        summary[ci_key] = [float(ci[0]), float(ci[1])]

    # Retain only aggregate judge-consistency counts; never expose per-case IDs or answers.
    consistency = report.get("judge_consistency")
    if binary and isinstance(consistency, dict):
        summary["judge_consistency"] = {
            key: consistency.get(key)
            for key in (
                "repeated_identical_answer_groups",
                "inconsistent_group_count",
                "judge_consistency_rate",
            )
            if key in consistency
        }

    return summary, float(reward_value), report_path.name


def compact_terminus2opt_b_results(
    evaluation: Path | str,
    *,
    trial: Path | str | None = None,
) -> tuple[dict[str, Any], float, str]:
    """Validate complete 45-pair Task B scoring and return an aggregate-only summary."""
    return validate_terminus2opt_report(
        evaluation,
        trial=trial,
        task_name=TASK_B_NAME,
        metric_key=TASK_B_METRIC,
        expected_pairs=TASK_B_EXPECTED_PAIRS,
        binary=True,
    )


def validate_terminus2opt_n_results(
    evaluation: Path | str,
    *,
    trial: Path | str | None = None,
) -> tuple[dict[str, Any], float, str]:
    """Validate complete 54-pair Task N scoring and return an aggregate-only summary."""
    return validate_terminus2opt_report(
        evaluation,
        trial=trial,
        task_name=TASK_N_NAME,
        metric_key=TASK_N_METRIC,
        expected_pairs=TASK_N_EXPECTED_PAIRS,
        binary=False,
    )


def archive_evaluation_summary(trial: Path, evaluation: Path) -> dict[str, str]:
    """Emit a leak-free aggregate ``eval_summary.json`` for Hyperagent ``/archive`` snapshots."""
    summary, _reward, _raw_name = compact_terminus2opt_b_results(evaluation, trial=trial)
    return {"eval_summary.json": json.dumps(summary, ensure_ascii=False, indent=2) + "\n"}


def parse_terminus2opt_trial_outcome(
    trial: Path | str,
    *,
    evaluation: Path | str | None = None,
    task_name: str,
    metric_key: str,
    expected_pairs: int,
    binary: bool,
) -> TrialOutcome:
    """Parse a Terminus2OPT trial into a strict 3-state :class:`TrialOutcome`."""
    trial_path, eval_dir = normalize_trial_and_eval(trial, evaluation)
    if not within_root(eval_dir, trial_path):
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"evaluation directory escapes trial root or contains symlinks: {eval_dir}",
            trial=str(trial_path),
        )
    eval_rel = str(eval_dir.relative_to(trial_path))
    if _is_blocked_eval_path(eval_dir.relative_to(trial_path)):
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"blocked held-out evaluation path: {eval_rel}",
            trial=str(trial_path),
            evaluation=eval_rel,
        )
    if not eval_dir.is_dir():
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"missing evaluation directory {eval_rel}",
            trial=str(trial_path),
            evaluation=eval_rel,
        )

    report_path = _locate_report_file(eval_dir)
    if report_path is None:
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"missing {eval_rel}/evaluation.json",
            trial=str(trial_path),
            evaluation=eval_rel,
        )
    if not within_root(report_path, eval_dir) or not report_path.is_file():
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"unsafe or missing {eval_rel}/{report_path.name}",
            trial=str(trial_path),
            evaluation=eval_rel,
        )
    if report_path.stat().st_size > MAX_REPORT_BYTES:
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"{eval_rel}/{report_path.name} exceeds parsing limit",
            trial=str(trial_path),
            evaluation=eval_rel,
        )

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"unreadable {eval_rel}/{report_path.name}: {error}",
            trial=str(trial_path),
            evaluation=eval_rel,
        )
    if not isinstance(report, dict):
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"{eval_rel}/{report_path.name} must contain a JSON object",
            trial=str(trial_path),
            evaluation=eval_rel,
        )

    eval_status = report.get("status")
    if eval_status == "invalid_submission":
        return TrialOutcome(
            status="invalid_submission",
            reward=None,
            reason=str(report.get("error") or "invalid_submission"),
            trial=str(trial_path),
            evaluation=eval_rel,
        )
    if eval_status != "completed":
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=str(report.get("error") or f"status={eval_status!r}"),
            trial=str(trial_path),
            evaluation=eval_rel,
        )

    try:
        _summary, reward_value, _name = validate_terminus2opt_report(
            eval_dir,
            trial=trial_path,
            task_name=task_name,
            metric_key=metric_key,
            expected_pairs=expected_pairs,
            binary=binary,
        )
    except (OSError, ValueError) as error:
        return TrialOutcome(
            status="broken",
            reward=None,
            reason=f"feedback validation failed: {error}",
            trial=str(trial_path),
            evaluation=eval_rel,
        )

    return TrialOutcome(
        status="completed",
        reward=reward_value,
        reason=None,
        trial=str(trial_path),
        evaluation=eval_rel,
        metrics={metric_key: reward_value},
    )


def compact_dev_rows(rows_path: Path) -> str | None:
    """Project a development-split ``rows.json`` into compact diagnostic JSONL."""
    rows_path = Path(rows_path)
    if not rows_path.is_file() or rows_path.stat().st_size > MAX_DEV_ROWS_BYTES:
        return None
    try:
        payload = json.loads(rows_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rows = payload.get("candidate") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return None

    lines: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        target_usage = row.get("target_usage") if isinstance(row.get("target_usage"), dict) else {}
        error_text = row.get("error")
        if isinstance(error_text, str) and len(error_text) > MAX_ERROR_CHARS:
            error_text = error_text[:MAX_ERROR_CHARS] + "... [clipped]"
        compact = {
            "case_id": row.get("case_id"),
            "repetition": row.get("repetition"),
            "attempt": row.get("attempt"),
            "status": row.get("status"),
            "worker_status": row.get("worker_status"),
            "score": row.get("score"),
            "requests": target_usage.get("requests"),
            "request_limit_reached": target_usage.get("request_limit_reached"),
            "content_filtered": target_usage.get("content_filtered"),
            "outage_wall_sec": target_usage.get("outage_wall_sec"),
            "gateway_contaminated": target_usage.get("gateway_contaminated"),
            "judge_retries": row.get("judge_retries"),
            "judge_outage_recoveries": row.get("judge_outage_recoveries"),
            "error": error_text,
        }
        lines.append(json.dumps(compact, ensure_ascii=False, allow_nan=False))
    return ("\n".join(lines) + "\n") if lines else ""
