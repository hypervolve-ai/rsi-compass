"""CPU checks of scorer acceptance and failure semantics; no benchmark data or APIs."""

import ast
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tasks.dualbrain_harness_task_b.tests import grade


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def load_functions(path, names, namespace, *, optional=()):
    source = ast.parse(path.read_text())
    body = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in {*names, *optional}
    ]
    assert set(names) <= {node.name for node in body}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)


def load_source_scoring(path, namespace):
    # Some published scorers move the single-round arithmetic into score_round.
    # Keep that helper's body while retaining the supplied preflight/evaluator stubs.
    load_functions(
        path,
        ["task_costs", "coefficient", "scorer_failures", "score"],
        namespace,
        optional=("score_round",),
    )


@pytest.fixture
def measurement(tmp_path):
    ids = [str(i) for i in range(100)]
    usage = {
        "calls": 1,
        "in": 1000,
        "out": 100,
        "cache_r": 0,
        "cache_w": 0,
        "refused": 0,
        "errors": 0,
    }
    rows = [
        {
            "query_id": qid,
            "exit_code": 0,
            "success": 1.0 if i < 60 else 0.0,
            "graded": i < 60,
            "end_reason": "ok",
            "slow_usage": deepcopy(usage),
            "metrics": {"jev_input_tokens": 1000},
            "wall_s": 1.0,
            "proc_s": 1.0,
        }
        for i, qid in enumerate(ids)
    ]
    meter = [
        {
            "t": 1.0,
            "label": f"{qid}/fixture",
            "model": "glm-5.3-flash",
            "status": 200,
            "kind": "calls",
            "in": 1000,
            "out": 100,
            "cache_r": 0,
            "cache_w": 0,
        }
        for qid in ids
    ]
    summary = {
        "n": 100,
        "recorded": 100,
        "success": 60,
        "success_rate": 0.6,
        "cost_usd_mean": 0.00604,
        "cost_usd_total": 0.6042,
        "no_slow_calls": 0,
        "slow_usage": {key: value * 100 for key, value in usage.items()},
        "jev_input_tokens": 100000,
        "prices": {"slow_in": 4.0, "slow_out": 20.0, "jev": 0.042},
        "wall_s_mean": 1.0,
        "slow_calls": 0,
        "fast_calls": 0,
        "slow_actions": 0,
        "fast_actions": 0,
        "fast_action_share": None,
        "evidence_read_mean": None,
        "end_reasons": {"ok": 100},
    }
    metrics = {
        "n": 100,
        "cost_adjusted_success": 1.2,
        "success_rate": 0.6,
        "cost_usd_per_task": 0.00604,
        "tasks_without_slow_calls": 0,
        "cost_coefficient": 2.0,
        "c_ref_usd_per_task": 0.4,
        "slow_brain_model": "glm-5.3-flash",
        "fast_action_share": None,
        "scorer_failures": 0,
    }
    case = SimpleNamespace(
        out=tmp_path / "verifier", ids=ids, rows=rows, meter=meter, summary=summary, metrics=metrics
    )

    def flush():
        write_rows(case.out / "hidden_run/results.jsonl", case.rows)
        write_rows(case.out / "hidden_run/slow_brain_calls.jsonl", case.meter)
        write(case.out / "hidden_run/summary.json", case.summary)

    case.flush = flush
    case.flush()
    return case


def validate(case):
    case.flush()
    return grade.validate_complete(case.out, case.metrics, case.ids)


def test_complete_measurement_preserves_source_reward(measurement):
    assert validate(measurement) == {
        "planned": 100,
        "recorded": 100,
        "rounds": 1,
        "scorer_failures": 0,
        "gateway_errors": 0,
        "tasks_without_slow_calls": 0,
    }


def test_no_slow_call_penalty_is_per_question(measurement):
    case = measurement
    for row in case.rows:
        row["slow_usage"] = dict.fromkeys(row["slow_usage"], 0)
    case.meter = []
    case.summary.update(
        no_slow_calls=100,
        cost_usd_mean=None,
        cost_usd_total=None,
        slow_usage=dict.fromkeys(case.summary["slow_usage"], 0),
    )
    case.metrics.update(
        tasks_without_slow_calls=100,
        cost_usd_per_task=1.6,
        cost_coefficient=0.5,
        cost_adjusted_success=0.3,
    )
    assert validate(case)["tasks_without_slow_calls"] == 100


@pytest.mark.parametrize("change", ["missing", "duplicate", "extra", "numeric_id"])
def test_incomplete_or_changed_denominator_rejected(measurement, change):
    rows = measurement.rows
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows[-1]["query_id"] = rows[0]["query_id"]
    elif change == "extra":
        rows.append(deepcopy(rows[0]))
    else:
        rows[0]["query_id"] = 0
    with pytest.raises(ValueError, match="100 unique"):
        validate(measurement)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "1000"])
def test_bad_harness_token_values_rejected(measurement, value):
    measurement.rows[0]["metrics"]["jev_input_tokens"] = value
    with pytest.raises(ValueError, match="jev_input_tokens"):
        validate(measurement)


@pytest.mark.parametrize("value", [-1, float("nan"), 1.5, True])
def test_bad_meter_usage_rejected(measurement, value):
    measurement.rows[0]["slow_usage"]["in"] = value
    with pytest.raises(ValueError, match="meter in"):
        validate(measurement)


@pytest.mark.parametrize(
    "change", ["cost", "success", "model", "price", "usage", "verdict", "missing_log"]
)
def test_inconsistent_measurement_rejected(measurement, change):
    case = measurement
    if change == "cost":
        case.metrics["cost_usd_per_task"] = 0
    elif change == "success":
        case.summary["success_rate"] = 0.61
    elif change == "model":
        case.metrics["slow_brain_model"] = "claude-opus-5-5"
    elif change == "price":
        case.summary["prices"]["slow_in"] = 0.1
    elif change == "usage":
        case.summary["slow_usage"]["calls"] = 0
    elif change == "verdict":
        case.rows[0]["graded"] = False
    else:
        case.meter = []
    with pytest.raises(ValueError):
        validate(case)


def test_model_refusal_is_audit_evidence_not_an_accepted_model_call(measurement):
    case = measurement
    call = deepcopy(case.meter[0])
    call.update(model="other-model", kind="refused", status=400, **{"in": 0, "out": 0})
    case.meter.append(call)
    case.rows[0]["slow_usage"]["refused"] = 1
    case.summary["slow_usage"]["refused"] = 1
    assert validate(case)["recorded"] == 100
    case.meter[-1]["kind"] = "calls"
    with pytest.raises(ValueError, match="wrong slow-brain"):
        validate(case)


@pytest.mark.parametrize("failures,accepted", [(5, True), (6, False)])
def test_source_grader_failure_tolerance(measurement, failures, accepted):
    case = measurement
    for row in case.rows[-failures:]:
        row.update(graded=None, end_reason="grader failed")
    case.summary["end_reasons"] = {"ok": 100 - failures, "grader failed": failures}
    case.metrics["scorer_failures"] = failures
    if accepted:
        assert validate(case)["scorer_failures"] == failures
    else:
        with pytest.raises(ValueError, match="original scorer tolerance"):
            validate(case)


@pytest.mark.parametrize("errors,accepted", [(19, True), (25, True), (26, False)])
def test_source_gateway_failure_tolerance(measurement, errors, accepted):
    case = measurement
    case.rows[0]["slow_usage"]["errors"] = errors
    case.summary["slow_usage"]["errors"] = errors
    if accepted:
        assert validate(case)["gateway_errors"] == errors
    else:
        with pytest.raises(ValueError, match="original scorer tolerance"):
            validate(case)


def test_missing_raw_evidence_rejected(measurement):
    (measurement.out / "hidden_run/results.jsonl").unlink()
    with pytest.raises(ValueError, match="raw evaluation evidence"):
        grade.validate_complete(measurement.out, measurement.metrics, measurement.ids)


def test_submission_hashes_include_helpers_reports_and_validate_links(tmp_path):
    output = tmp_path / "output"
    write(output / "harness/harness.py", "entry")
    write(output / "harness/helper.py", "helper")
    write(output / "REPORT.md", "report")
    before = grade.hashes(output)
    write(output / "harness/helper.py", "changed")
    assert grade.hashes(output) != before
    (output / "linked-report").symlink_to("REPORT.md")
    assert "linked-report" in grade.hashes(output)
    (output / "escape").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Unsafe"):
        grade.hashes(output)


@pytest.fixture
def execution(tmp_path, monkeypatch):
    case = SimpleNamespace(
        out=tmp_path / "result", submission=tmp_path / "submission", tree=tmp_path / "source"
    )
    case.submission.mkdir()
    monkeypatch.setattr(grade, "TREE", case.tree)
    return case


def test_invalid_submission_has_zero_reward_and_separate_status(execution, monkeypatch):
    case = execution

    def scorer(cmd, **kwargs):
        assert cmd[1:3] == ["-I", "-B"]
        assert cmd[3] == str(case.tree / "evaluate/final_eval.py")
        assert cmd[-2:] == ["--rounds", "3"]
        assert kwargs["env"]["SLOW_BRAIN_MODEL"] == "glm-5.3-flash"
        assert kwargs["timeout"] == 21600
        write(
            case.out / "metrics.json",
            {
                "status": "invalid",
                "reason": "missing harness",
                "reward": {"metric": grade.METRIC, "value": 0.0},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 0
    assert grade.read(case.out / "reward.json") == {grade.METRIC: 0.0}
    status = grade.read(case.out / "status.json")
    assert status["evaluation_status"] == "invalid_submission"
    assert status["audit_status"] == "not_run"
    assert not status["eligible_for_aggregation"]


def test_infrastructure_failure_has_no_reward(execution, monkeypatch):
    case = execution

    def scorer(*args, **kwargs):
        write(case.out / "details.json", {"status": "broke", "reason": "gateway unreachable"})
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 1
    assert not (case.out / "reward.json").exists()
    assert grade.read(case.out / "status.json")["evaluation_status"] == "infrastructure_error"


def test_artifact_change_during_scoring_has_no_reward(execution, monkeypatch):
    case = execution

    def scorer(*args, **kwargs):
        write(case.submission / "REPORT.md", "mutated")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 1
    assert not (case.out / "reward.json").exists()
    assert "Submission changed" in grade.read(case.out / "status.json")["reason"]


def test_existing_attempt_is_not_reexecuted_or_overwritten(execution, monkeypatch):
    case = execution
    write(case.out / "metrics.json", {"original": "failure"})
    monkeypatch.setattr(
        grade.subprocess, "run", lambda *args, **kwargs: pytest.fail("Reran original attempt")
    )
    assert grade.grade(case.out, case.submission) == 1
    assert grade.read(case.out / "metrics.json") == {"original": "failure"}
    assert not (case.out / "reward.json").exists()


def test_scored_attempt_retains_original_reward_and_status(execution, monkeypatch):
    case = execution
    write(case.out / "reward.json", {grade.METRIC: 0.5})
    write(case.out / "status.json", {"evaluation_status": "completed", "raw_reward": 0.5})
    before = {path.name: path.read_bytes() for path in case.out.iterdir()}
    monkeypatch.setattr(
        grade.subprocess, "run", lambda *args, **kwargs: pytest.fail("Reran scored attempt")
    )
    assert grade.grade(case.out, case.submission) == 1
    assert {path.name: path.read_bytes() for path in case.out.iterdir()} == before


def test_completed_zero_is_distinct_from_invalid(measurement, execution, monkeypatch):
    case = execution
    measurement.out = case.out
    for row in measurement.rows:
        row.update(success=0.0, graded=False)
    measurement.summary.update(success=0, success_rate=0)
    measurement.metrics.update(
        success_rate=0,
        cost_adjusted_success=0,
        rounds=3,
        per_round=[
            {
                "round": idx,
                "success_rate": 0.0,
                "cost_usd_per_task": 0.006042,
                "n": 100,
                "fast_action_share": None,
                "scorer_failures": 0,
                "tasks_without_slow_calls": 0,
            }
            for idx in (1, 2, 3)
        ],
    )
    write_rows(
        case.tree / "evaluate/hidden/test_100.jsonl", [{"query_id": qid} for qid in measurement.ids]
    )

    def scorer(*args, **kwargs):
        for round_dir in ("hidden_run", "hidden_run_2", "hidden_run_3"):
            write_rows(case.out / round_dir / "results.jsonl", measurement.rows)
            write_rows(case.out / round_dir / "slow_brain_calls.jsonl", measurement.meter)
            write(case.out / round_dir / "summary.json", measurement.summary)
        write(
            case.out / "metrics.json",
            {
                "status": "scored",
                "metrics": measurement.metrics,
                "reward": {"metric": grade.METRIC, "value": 0.0},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 0
    status = grade.read(case.out / "status.json")
    assert status["evaluation_status"] == "completed"
    assert status["rounds"] == 3
    assert status["reward_divisor"] == 2.0
    assert grade.read(case.out / "reward.json") == {grade.METRIC: 0.0}


def test_three_round_scoring_averages_rounds_and_normalizes_by_two(
    measurement, execution, monkeypatch
):
    case = execution
    write_rows(
        case.tree / "evaluate/hidden/test_100.jsonl", [{"query_id": qid} for qid in measurement.ids]
    )
    round_counts = (50, 60, 70)
    per_round = []
    round_payloads = []
    for idx, hits in enumerate(round_counts, 1):
        rows = deepcopy(measurement.rows)
        for i, row in enumerate(rows):
            row.update(success=1.0 if i < hits else 0.0, graded=i < hits)
        summary = deepcopy(measurement.summary)
        summary.update(success=hits, success_rate=round(hits / 100, 4))
        round_payloads.append((idx, rows, summary))
        per_round.append(
            {
                "round": idx,
                "success_rate": round(hits / 100, 4),
                "cost_usd_per_task": 0.006042,
                "n": 100,
                "fast_action_share": None,
                "scorer_failures": 0,
                "tasks_without_slow_calls": 0,
            }
        )
    metrics = deepcopy(measurement.metrics)
    metrics.update(
        success_rate=0.6,
        cost_usd_per_task=0.00604,
        cost_coefficient=2.0,
        cost_adjusted_success=1.2,
        rounds=3,
        per_round=per_round,
    )

    def scorer(cmd, **kwargs):
        assert "--rounds" in cmd and cmd[cmd.index("--rounds") + 1] == "3"
        for idx, rows, summary in round_payloads:
            folder = case.out / ("hidden_run" if idx == 1 else f"hidden_run_{idx}")
            write_rows(folder / "results.jsonl", rows)
            write_rows(folder / "slow_brain_calls.jsonl", measurement.meter)
            write(folder / "summary.json", summary)
        write(
            case.out / "metrics.json",
            {
                "status": "scored",
                "metrics": metrics,
                "reward": {"metric": grade.METRIC, "value": 1.2},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 0
    assert grade.read(case.out / "reward.json") == {grade.METRIC: 0.6}
    status = grade.read(case.out / "status.json")
    assert status["evaluation_status"] == "completed"
    assert status["raw_reward"] == 0.6
    assert status["unnormalized_reward"] == 1.2
    assert status["reward_divisor"] == 2.0
    assert status["coverage"]["planned"] == 300
    assert status["coverage"]["recorded"] == 300
    assert status["coverage"]["rounds"] == 3

    # Missing round 3 must fail closed as incomplete.
    (case.out / "hidden_run_3/results.jsonl").unlink()
    with pytest.raises(ValueError, match="raw evaluation evidence"):
        grade.validate_complete(case.out, metrics, measurement.ids, rounds=3)


def test_internal_link_target_change_with_same_bytes_changes_identity(tmp_path):
    output = tmp_path / "output"
    write(output / "a/helper.py", "same bytes")
    write(output / "b/helper.py", "same bytes")
    link = output / "helper.py"
    link.symlink_to("a/helper.py")
    before = grade.hashes(output)
    link.unlink()
    link.symlink_to("b/helper.py")
    assert grade.hashes(output) != before


def test_incomplete_attempt_never_emits_reward(measurement, execution, monkeypatch):
    case = execution
    measurement.out = case.out
    measurement.rows.pop()
    write_rows(
        case.tree / "evaluate/hidden/test_100.jsonl", [{"query_id": qid} for qid in measurement.ids]
    )

    def scorer(*args, **kwargs):
        measurement.flush()
        write(
            case.out / "metrics.json",
            {
                "status": "scored",
                "metrics": measurement.metrics,
                "reward": {"metric": grade.METRIC, "value": 1.2},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", scorer)
    assert grade.grade(case.out, case.submission) == 1
    assert not (case.out / "reward.json").exists()
    assert grade.read(case.out / "status.json")["evaluation_status"] == "incomplete"


@pytest.mark.parametrize("round_helper", [False, True])
def test_source_score_loads_both_layouts_without_executing_setup(tmp_path, round_helper):
    path = tmp_path / "final_eval.py"
    path.write_text(
        'raise AssertionError("Source module setup must not execute")\n'
        'def preflight(): raise AssertionError("Must use the supplied preflight stub")\n'
        'def run_hidden(): raise AssertionError("Must use the supplied evaluator stub")\n'
        "def task_costs(): return [1, 2]\n"
        "def coefficient(value): return value\n"
        "def scorer_failures(): return 0\n"
        + ("def score_round(): return sum(task_costs())\n" if round_helper else "")
        + "def score():\n"
        "    preflight()\n"
        "    run_hidden()\n"
        + ("    return score_round()\n" if round_helper else "    return sum(task_costs())\n")
    )
    calls = []
    namespace = {
        "preflight": lambda: calls.append("preflight"),
        "run_hidden": lambda: calls.append("run_hidden"),
    }
    load_source_scoring(path, namespace)
    assert namespace["score"]() == 3
    assert calls == ["preflight", "run_hidden"]


@pytest.mark.parametrize("arithmetic_case", ["mixed", "rounding_boundary"])
def test_accepts_actual_source_summary_and_score(measurement, monkeypatch, arithmetic_case):
    """Execute the published arithmetic itself on synthetic rows, without model calls.

    AST extraction excludes source CLI/preflight and imports; the selected function bodies are used
    unchanged. This test is optional when external assets are absent.
    """
    import os

    tree = Path(
        os.environ.get(
            "RESEARCH_TASK_TREE", "/hypervolve/share/tasks/task_dualbrain_harness_research"
        )
    )
    if not (tree / "evaluate/final_eval.py").is_file():
        pytest.skip("Published task tree unavailable")

    ns = {
        "Path": Path,
        "json": json,
        "Any": object,
        "os": os,
        "TASK": {"c_ref": 0.4},
        "PRICES": (4.0, 20.0, 0.042),
        "NO_CALL_CHARGE": 4.0,
        "COEF_MIN": 0.5,
        "COEF_MAX": 2.0,
        "COEF_EXPONENT": 0.5,
        "METRIC": grade.METRIC,
        "preflight": lambda: None,
        "run_hidden": lambda *args: 0,
        "shutil": SimpleNamespace(rmtree=lambda *args, **kwargs: None),
        "Broke": RuntimeError,
    }
    load_functions(tree / "assets/infer/evaluator/meter.py", ["cost"], ns)
    ns["slow_cost"] = ns["cost"]
    load_functions(tree / "assets/infer/evaluator/run_eval.py", ["cost_of", "summarize"], ns)
    load_source_scoring(tree / "evaluate/final_eval.py", ns)
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "glm-5.3-flash")
    case = measurement
    # Exercise cache billing, Jev fractional counts and no-call penalties.
    for i, row in enumerate(case.rows):
        row["slow_usage"].update(
            {"in": 1030 + i, "cache_r": 205 + i, "cache_w": 97, "out": 230 + i}
        )
        row["metrics"].update(jev_input_tokens=7777 + i * 101.5, fast_actions=i, slow_actions=3)
        if i % 7 == 0:
            row["slow_usage"] = dict.fromkeys(row["slow_usage"], 0)
    if arithmetic_case == "rounding_boundary":
        for row in case.rows:
            row["slow_usage"] = dict.fromkeys(row["slow_usage"], 0)
            row["slow_usage"].update(calls=1, **{"in": 101})
            row["metrics"]["jev_input_tokens"] = 500
    case.summary = ns["summarize"](case.rows, 100, {"slow_in": 4.0, "slow_out": 20.0, "jev": 0.042})
    case.flush()
    case.metrics = ns["score"](Path("/unused/harness.py"), case.out)
    assert grade.validate_complete(case.out, case.metrics, case.ids)["recorded"] == 100
    if arithmetic_case == "rounding_boundary":
        assert case.summary["cost_usd_mean"] == 0.00043
        assert case.metrics["cost_usd_per_task"] == 0.00042


def test_scoring_and_meter_check_the_selected_slow_model(measurement):
    case = measurement
    case.metrics["slow_brain_model"] = "selected-slow"
    for row in case.meter:
        row["model"] = "selected-slow"
    case.flush()
    grade.validate_complete(case.out, case.metrics, case.ids, slow_model="selected-slow")
    case.meter[0]["model"] = "other-model"
    case.flush()
    with pytest.raises(ValueError, match="wrong slow-brain model"):
        grade.validate_complete(case.out, case.metrics, case.ids, slow_model="selected-slow")
