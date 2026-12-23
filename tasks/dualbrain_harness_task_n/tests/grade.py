"""Run the frozen CUA scorer, verify full coverage, and retain a provisional objective reward."""

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

METRIC = "cost_adjusted_success"
SLOW_MODEL = "glm-5.3-flash"
C_REF = 0.43
COEF_MIN = 0.9
COEF_MAX = 1.1
REWARD_DIVISOR = 1.1
TREE = Path("/opt/task-tree")
PYTHON = TREE / "assets/infer/envs/cua/bin/python"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _is_validation_browser_profile(relative):
    parts = relative.parts
    return (
        len(parts) == 3
        and parts[0] == "validation"
        and re.fullmatch(r"task_\d+", parts[1]) is not None
        and parts[2] == "chrome"
    )


def hashes(root):
    """Bind the entire self-contained submission, including auxiliary code and reports."""
    if root.is_symlink():
        raise ValueError("Submission root must not be a symlink")
    root_resolved = root.resolve()
    result = {}

    def walk_error(error):
        raise error

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        current = Path(directory)
        dirs.sort()
        for name in list(dirs):
            path = current / name
            if path.is_symlink():
                raise ValueError("Unsafe or broken submission link")
            # run_eval.py --out /app/output/validation stores ephemeral Chromium profiles
            # (with SingletonLock/SingletonSocket entries) under validation/task_<id>/chrome.
            if _is_validation_browser_profile(path.relative_to(root)):
                dirs.remove(name)
        for name in sorted(files):
            path = current / name
            if path.is_symlink():
                if (
                    not path.resolve().is_relative_to(root_resolved)
                    or path.is_dir()
                    or not path.exists()
                ):
                    raise ValueError("Unsafe or broken submission link")
            if path.is_file():
                with path.open("rb") as stream:
                    result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
            else:
                raise ValueError("Unsupported submission file type")
    return result


def number(value, name, low=0, high=None):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < low
        or (high is not None and value > high)
    ):
        raise ValueError(f"Invalid {name}")
    return value


def validate_complete(out, metrics, expected_ids, *, slow_model=SLOW_MODEL):
    if len(expected_ids) != 45 or len(set(expected_ids)) != 45:
        raise ValueError("Hidden task contract must contain 45 unique IDs")
    work = out / "hidden_run"
    rows = [
        json.loads(line)
        for line in (work / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ids = [row["task"] for row in rows]
    if len(rows) != 45 or any(type(i) is not int for i in ids) or set(ids) != set(expected_ids):
        raise ValueError("Expected all 45 unique hidden tasks, with no duplicates or extras")
    summary = read(work / "summary.json")
    if summary["n"] != 45 or summary["recorded"] != 45 or metrics["n"] != 45:
        raise ValueError("Evaluation denominator or recorded count changed")
    if summary["slow_model"] != slow_model:
        raise ValueError("Scoring used the wrong slow-brain model")
    if summary["prices"] != {
        "slow_input": 4.0,
        "slow_output": 20.0,
        "jev_input": 0.042,
        "unit": "USD per million tokens",
    }:
        raise ValueError("Evaluator token prices changed")
    total, costs, no_call, lost = 0.0, [], 0, 0
    calls, gateway_errors = 0, 0
    for row in rows:
        total += number(row.get("success", 0.0), "task success", high=1)
        usage = row.get("slow_usage") or {}
        for key in ("calls", "in", "out", "cache_r", "cache_w", "errors"):
            value = number(usage.get(key, 0), "meter " + key)
            if int(value) != value:
                raise ValueError("Meter token/call counts must be integers")
        calls += usage.get("calls", 0)
        gateway_errors += usage.get("errors", 0)
        jev = number((row.get("metrics") or {}).get("jev_input_tokens") or 0, "Jev input tokens")
        if not usage.get("calls"):
            costs.append(4 * C_REF)
            no_call += 1
        else:
            costs.append(
                (
                    sum(usage.get(k, 0) for k in ("in", "cache_r", "cache_w")) * 4
                    + usage.get("out", 0) * 20
                    + jev * 0.042
                )
                / 1e6
            )
        error = str(row.get("error") or "")
        if (row.get("harness_rc") is None and error) or error.startswith("判分失败"):
            lost += 1
    # Retain the original tolerances rather than silently changing the source scoring rule.
    if lost > 0.05 * 45 or (
        gateway_errors >= 20 and gateway_errors > 0.2 * (calls + gateway_errors)
    ):
        raise ValueError("Infrastructure failures exceed the original scorer tolerance")
    rate = round(total / 45, 4)
    cost = sum(costs) / 45
    coef = COEF_MAX if cost <= 0 else max(COEF_MIN, min(COEF_MAX, (C_REF / cost) ** 0.5))
    expected = {
        METRIC: round(rate * coef, 6),
        "success_rate": rate,
        "cost_usd_per_task": round(cost, 5),
        "cost_coefficient": round(coef, 5),
        "c_ref_usd_per_task": C_REF,
        "tasks_without_slow_calls": no_call,
        "scorer_failures": lost,
    }
    for key, value in expected.items():
        if number(metrics[key], key) != value:
            raise ValueError(f"Scorer metric disagrees with the raw task records: {key}")
    if summary["success_rate"] != rate or summary["success"] != total:
        raise ValueError("Summary success disagrees with the raw task records")
    return {
        "planned": 45,
        "recorded": 45,
        "scorer_failures": lost,
        "gateway_errors": gateway_errors,
        "tasks_without_slow_calls": no_call,
    }


def run_source_scorer():
    """Preserve source scoring; make final website deletion fail closed and retryable."""
    for directory in ("/opt/cua-sites", "/opt"):
        if Path(directory).is_dir() and directory not in sys.path:
            sys.path.insert(0, directory)
    from finish_research import cleanup_sites
    from docker_sites_client import request

    spec = importlib.util.spec_from_file_location("cua_final_eval", TREE / "evaluate/final_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.sites_down = lambda log: cleanup_sites()
    module.sites_ready = lambda log: request("ready")
    sys.argv = [str(TREE / "evaluate/final_eval.py"), *sys.argv[2:]]
    return module.main()


def grade(out=Path("/logs/verifier"), submission=Path("/app/output")):
    slow_model = os.environ.get("SLOW_BRAIN_MODEL", SLOW_MODEL)
    out.mkdir(parents=True, exist_ok=True)
    reward = out / "reward.json"
    reward.unlink(missing_ok=True)
    status = {
        "evaluation_status": "infrastructure_error",
        "audit_status": "not_run",
        "scoring_protocol": "cua-site-addresses-v3",
        "scoring_task_version": "0.6.0",
        "task_version": "0.6.0",
        "site_backend": "docker",
        "reward_divisor": REWARD_DIVISOR,
        "eligible_for_aggregation": False,
        "slow_brain_model": slow_model,
    }
    try:
        before = hashes(submission)
        write(out / "submission.json", {"sha256": before})
        with (out / "scorer.log").open("w") as log:
            result = subprocess.run(
                [
                    str(PYTHON),
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    "--scorer",
                    "--submission",
                    str(submission),
                    "--out",
                    str(out / "metrics.json"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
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
        expected_ids = read(TREE / "evaluate/hidden/test_45.json")["task_ids"]
        status["coverage"] = validate_complete(
            out, measured["metrics"], expected_ids, slow_model=slow_model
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
    except (OSError, RuntimeError) as exc:
        status["reason"] = str(exc)
        return 1
    finally:
        write(out / "status.json", status)


if __name__ == "__main__":
    raise SystemExit(run_source_scorer() if sys.argv[1:2] == ["--scorer"] else grade())
