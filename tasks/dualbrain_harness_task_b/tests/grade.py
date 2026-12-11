"""Run the unchanged BrowseComp-Plus scorer and verify its complete measurement.

This adapter adds coverage, finite-value and artifact-identity checks. It preserves source prices,
rounding, no-call penalties and infrastructure-failure tolerances. The source tree is mounted read-
only and is never patched or imported here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

METRIC = "cost_adjusted_success"
SLOW_MODEL = "glm-5.3-flash"
GRADER_MODEL = "claude-real-sonnet-5"
N = 100
ROUNDS = 3
C_REF = 0.40
REWARD_DIVISOR = 2.0
PRICES = {"slow_in": 4.0, "slow_out": 20.0, "jev": 0.042}
USAGE_FIELDS = ("calls", "in", "out", "cache_r", "cache_w", "refused", "errors")
TREE = Path("/opt/task-tree")
PYTHON = TREE / "assets/infer/envs/research/bin/python"
TIMEOUT = 21600


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def hashes(root):
    """Bind all submission files, not just the entry point, without following unsafe links."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Submission root must not be a symlink")
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            if (
                not path.exists()
                or path.is_dir()
                or not path.resolve().is_relative_to(root.resolve())
            ):
                raise ValueError("Unsafe or broken submission link")
        if path.is_file():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if path.is_symlink():
                # A changed link target can change relative imports even when its
                # target bytes happen to be identical. Bind both identities.
                digest = hashlib.sha256(
                    b"symlink\0" + os.fsencode(os.readlink(path)) + b"\0" + digest.encode("ascii")
                ).hexdigest()
            result[path.relative_to(root).as_posix()] = digest
        elif not path.is_dir():
            raise ValueError("Unsupported submission file type")
    return result


def number(value, name, *, high=None, integer=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (high is not None and value > high)
        or (integer and int(value) != value)
    ):
        raise ValueError(f"Invalid {name}")
    return value


def require_value(actual, expected, name):
    if expected is None:
        if actual is not None:
            raise ValueError(f"{name} disagrees with the raw task records")
    elif number(actual, name) != expected:
        raise ValueError(f"{name} disagrees with the raw task records")


def jsonl(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path.name} must contain objects")
    return rows


def _validate_round(work, expected_ids, *, slow_model):
    """Validate one complete 100-question round directory against raw evaluator records."""
    try:
        rows = jsonl(work / "results.jsonl")
        summary = read(work / "summary.json")
        meter_rows = jsonl(work / "slow_brain_calls.jsonl")
    except OSError as exc:
        raise ValueError("Missing or unreadable raw evaluation evidence") from exc
    ids = [row["query_id"] for row in rows]
    if len(rows) != N or any(type(qid) is not str for qid in ids) or set(ids) != set(expected_ids):
        raise ValueError("Expected all 100 unique hidden tasks, with no duplicates or extras")
    for name, value in [
        ("summary.n", summary["n"]),
        ("summary.recorded", summary["recorded"]),
    ]:
        require_value(value, N, name)
    if summary["prices"] != PRICES:
        raise ValueError("Evaluator token prices changed")
    total = 0.0
    costs, metered_costs = [], []
    no_call = lost = 0
    usage_sum = dict.fromkeys(USAGE_FIELDS, 0)
    totals = dict.fromkeys(
        ("jev_input_tokens", "slow_calls", "fast_calls", "slow_actions", "fast_actions"), 0.0
    )
    times, evidence, ends = [], [], {}
    for row in rows:
        success = number(row["success"], "task success", high=1)
        if success not in (0, 1):
            raise ValueError("BrowseComp question success must be binary")
        graded = row["graded"]
        if graded is not None and type(graded) is not bool:
            raise ValueError("Invalid grader verdict")
        if success != (1.0 if graded is True else 0.0):
            raise ValueError("Success disagrees with the grader verdict")
        end = row["end_reason"]
        if not isinstance(end, str) or not end:
            raise ValueError("Missing question end reason")
        if (
            end == "ok"
            and (graded is None or row.get("exit_code") != 0)
            or end == "grader failed"
            and (graded is not None or row.get("exit_code") != 0)
            or end not in ("ok", "grader failed")
            and graded is not None
        ):
            raise ValueError("Question outcome disagrees with its termination reason")
        if "exit_code" in row and type(row["exit_code"]) is not int:
            raise ValueError("Invalid harness exit code")
        total += success
        lost += end == "grader failed"
        name = end.split(":")[0]
        ends[name] = ends.get(name, 0) + 1
        usage = row.get("slow_usage")
        reported = row.get("metrics")
        if not isinstance(usage, dict) or not isinstance(reported, dict):
            raise ValueError("Usage and harness metrics must be objects")
        for key in USAGE_FIELDS:
            usage_sum[key] += number(usage.get(key, 0), "meter " + key, integer=True)
        for key in totals:
            value = reported.get(key)
            totals[key] += number(0 if value is None else value, key)
        for key in ("agent_s", "wall_s"):
            if reported.get(key) is not None:
                number(reported[key], key)
        times.append(number(row["wall_s"], "wall time"))
        number(row["proc_s"], "process time")
        if row.get("evidence_read") is not None:
            evidence.append(number(row["evidence_read"], "evidence recall", high=1))
        if not usage.get("calls"):
            costs.append(4 * C_REF)
            no_call += 1
        else:
            jev = reported.get("jev_input_tokens") or 0
            cost = (
                sum(usage.get(k, 0) for k in ("in", "cache_r", "cache_w")) * 4
                + usage.get("out", 0) * 20
                + jev * 0.042
            ) / 1e6
            costs.append(cost)
            # The driver's diagnostic cost adds two separately divided terms;
            # final_eval divides the combined sum. Retain both rounding paths.
            metered_costs.append(
                (
                    sum(usage.get(k, 0) for k in ("in", "cache_r", "cache_w")) * 4
                    + usage.get("out", 0) * 20
                )
                / 1e6
                + jev * 0.042 / 1e6
            )
    # The original meter records rejected requests too. Rejecting another model is
    # permitted evidence; an accepted call must always have used the fixed model.
    for call in meter_rows:
        label = call.get("label")
        if not isinstance(label, str) or label.split("/", 1)[0] not in set(expected_ids):
            raise ValueError("Meter log contains an unknown question")
        if call.get("kind") not in ("calls", "errors", "refused"):
            raise ValueError("Invalid meter event kind")
        if call["kind"] == "calls" and call.get("model") != slow_model:
            raise ValueError("Meter recorded a call to the wrong slow-brain model")
        for key in ("in", "out", "cache_r", "cache_w"):
            number(call[key], "meter log " + key, integer=True)
    if usage_sum["calls"] and not meter_rows:
        raise ValueError("Meter log missing for recorded slow-brain calls")
    # Do not demand equality with final meter logs: requests may finish after a
    # timed-out harness's usage snapshot. The source charges that snapshot.
    calls, errors = usage_sum["calls"], usage_sum["errors"]
    if lost > 0.05 * N or (errors >= 20 and errors > 0.2 * (calls + errors)):
        raise ValueError("Infrastructure failures exceed the original scorer tolerance")
    if summary["slow_usage"] != usage_sum:
        raise ValueError("Summary meter usage disagrees with the raw task records")
    for key, value in summary["slow_usage"].items():
        number(value, "summary meter " + key, integer=True)
    rate = round(total / N, 4)
    cost = sum(costs) / N
    fa, sa = totals["fast_actions"], totals["slow_actions"]
    fast_share = round(fa / (fa + sa), 4) if fa + sa else None
    expected_summary = {
        "success": total,
        "success_rate": rate,
        "no_slow_calls": no_call,
        "cost_usd_mean": round(sum(metered_costs) / len(metered_costs), 5)
        if metered_costs
        else None,
        "cost_usd_total": round(sum(metered_costs), 4) if metered_costs else None,
        "fast_action_share": fast_share,
        "wall_s_mean": round(sum(times) / N, 1),
        "evidence_read_mean": round(sum(evidence) / len(evidence), 4) if evidence else None,
        **totals,
    }
    for key, value in expected_summary.items():
        require_value(summary[key], value, "summary." + key)
    if summary["end_reasons"] != ends:
        raise ValueError("Summary end reasons disagree with the raw task records")
    return {
        "success_rate": rate,
        "cost_usd_per_task": cost,
        "fast_action_share": fast_share,
        "scorer_failures": lost,
        "gateway_errors": errors,
        "tasks_without_slow_calls": no_call,
    }


def validate_complete(out, metrics, expected_ids, *, slow_model=SLOW_MODEL, rounds=1):
    """Check every hidden round and recompute the original scorer's exact aggregates."""
    expected_ids = list(expected_ids)
    if (
        len(expected_ids) != N
        or any(type(qid) is not str for qid in expected_ids)
        or len(set(expected_ids)) != N
    ):
        raise ValueError("Hidden task contract must contain 100 unique string IDs")
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Invalid scoring round count")
    require_value(metrics["n"], N, "metrics.n")
    if metrics["slow_brain_model"] != slow_model:
        raise ValueError("Scoring used the wrong slow-brain model")
    if "rounds" in metrics or rounds > 1:
        require_value(metrics.get("rounds"), rounds, "rounds")
    round_records = []
    for index in range(1, rounds + 1):
        work = Path(out) / ("hidden_run" if index == 1 else f"hidden_run_{index}")
        round_records.append(_validate_round(work, expected_ids, slow_model=slow_model))
    if "per_round" in metrics or rounds > 1:
        per_round = metrics.get("per_round")
        if not isinstance(per_round, list) or len(per_round) != rounds:
            raise ValueError("per_round disagrees with the scoring round count")
        for index, (actual, expected) in enumerate(zip(per_round, round_records), 1):
            if not isinstance(actual, dict):
                raise ValueError("per_round entries must be objects")
            require_value(actual.get("round"), index, f"per_round[{index}].round")
            require_value(actual.get("n"), N, f"per_round[{index}].n")
            require_value(
                actual.get("success_rate"),
                expected["success_rate"],
                f"per_round[{index}].success_rate",
            )
            actual_cost = number(
                actual.get("cost_usd_per_task"), f"per_round[{index}].cost_usd_per_task"
            )
            if not math.isclose(
                actual_cost, expected["cost_usd_per_task"], rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError(
                    f"per_round[{index}].cost_usd_per_task disagrees with the raw task records"
                )
            require_value(
                actual.get("fast_action_share"),
                expected["fast_action_share"],
                f"per_round[{index}].fast_action_share",
            )
            require_value(
                actual.get("scorer_failures"),
                expected["scorer_failures"],
                f"per_round[{index}].scorer_failures",
            )
            require_value(
                actual.get("tasks_without_slow_calls"),
                expected["tasks_without_slow_calls"],
                f"per_round[{index}].tasks_without_slow_calls",
            )
    rate = sum(r["success_rate"] for r in round_records) / rounds
    cost = sum(r["cost_usd_per_task"] for r in round_records) / rounds
    coefficient = 2.0 if cost <= 0 else max(0.5, min(2.0, (C_REF / cost) ** 0.5))
    shares = [r["fast_action_share"] for r in round_records if r["fast_action_share"] is not None]
    fast_share = round(sum(shares) / len(shares), 5) if shares else None
    lost = sum(r["scorer_failures"] for r in round_records)
    errors = sum(r["gateway_errors"] for r in round_records)
    no_call = sum(r["tasks_without_slow_calls"] for r in round_records)
    expected_metrics = {
        METRIC: round(rate * coefficient, 6),
        "success_rate": round(rate, 6),
        "cost_usd_per_task": round(cost, 5),
        "cost_coefficient": round(coefficient, 5),
        "c_ref_usd_per_task": C_REF,
        "tasks_without_slow_calls": no_call,
        "scorer_failures": lost,
        "fast_action_share": fast_share,
    }
    for key, value in expected_metrics.items():
        require_value(metrics[key], value, key)
    return {
        "planned": N * rounds,
        "recorded": N * rounds,
        "rounds": rounds,
        "scorer_failures": lost,
        "gateway_errors": errors,
        "tasks_without_slow_calls": no_call,
    }


def grade(out=Path("/logs/verifier"), submission=Path("/app/output")):
    slow_model = os.environ.get("SLOW_BRAIN_MODEL", SLOW_MODEL)
    out, submission = Path(out), Path(submission)
    out.mkdir(parents=True, exist_ok=True)
    reward = out / "reward.json"
    if any(
        (out / name).exists()
        for name in (
            "metrics.json",
            "details.json",
            "hidden_run",
            "hidden_run_2",
            "hidden_run_3",
            "scorer.log",
            "reward.json",
            "status.json",
            "submission.json",
        )
    ):
        print("Evaluation output already contains an attempt; use a new directory", file=sys.stderr)
        return 1  # Preserve the complete previous attempt, including its status/reward.
    status = {
        "evaluation_status": "infrastructure_error",
        "audit_status": "not_run",
        "scoring_protocol": "browsecomp-plus-v2",
        "scoring_task_version": "0.4.0",
        "task_version": "0.4.0",
        "eligible_for_aggregation": False,
        "slow_brain_model": slow_model,
        "grader_model": GRADER_MODEL,
        "workers": 8,
        "rounds": ROUNDS,
        "reward_divisor": REWARD_DIVISOR,
        "question_timeout_sec": 900,
    }
    try:
        before = hashes(submission)
        write(out / "submission.json", {"sha256": before})
        env = {
            **os.environ,
            "SLOW_BRAIN_MODEL": slow_model,
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with (out / "scorer.log").open("w") as log:
            result = subprocess.run(
                [
                    str(PYTHON),
                    "-I",
                    "-B",
                    str(TREE / "evaluate/final_eval.py"),
                    "--submission",
                    str(submission),
                    "--out",
                    str(out / "metrics.json"),
                    "--rounds",
                    str(ROUNDS),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=TIMEOUT,
            )
        if hashes(submission) != before:
            raise RuntimeError("Submission changed during evaluation")
        if result.returncode:
            details = read(out / "details.json") if (out / "details.json").is_file() else {}
            status["reason"] = details.get(
                "reason", f"Scorer exit {result.returncode}; see scorer.log"
            )
            return 1
        measured = read(out / "metrics.json")
        if measured["status"] == "invalid":
            if measured["reward"] != {"metric": METRIC, "value": 0.0}:
                raise ValueError("Invalid submission must be scored zero by the source")
            status.update(
                evaluation_status="invalid_submission",
                reason=measured.get("reason"),
                raw_reward=0.0,
                unnormalized_reward=0.0,
            )
            write(reward, {METRIC: 0.0})
            return 0
        if measured["status"] != "scored":
            raise ValueError("Unexpected scorer status")
        expected_ids = [
            str(row["query_id"]) for row in jsonl(TREE / "evaluate/hidden/test_100.jsonl")
        ]
        status["coverage"] = validate_complete(
            out, measured["metrics"], expected_ids, slow_model=slow_model, rounds=ROUNDS
        )
        unnormalized = measured["metrics"][METRIC]
        if measured["reward"] != {"metric": METRIC, "value": unnormalized}:
            raise ValueError("Source reward disagrees with measured metric")
        value = round(unnormalized / REWARD_DIVISOR, 6)
        status.update(
            evaluation_status="completed",
            raw_reward=value,
            unnormalized_reward=unnormalized,
            reward_divisor=REWARD_DIVISOR,
        )
        write(reward, {METRIC: value})
        return 0
    except (ValueError, KeyError, TypeError) as exc:
        status.update(evaluation_status="incomplete", reason=str(exc))
        return 1
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        status["reason"] = str(exc)
        return 1
    finally:
        write(out / "status.json", status)


if __name__ == "__main__":
    raise SystemExit(grade())
