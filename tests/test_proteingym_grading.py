"""Metric definitions, the submission contract and the ProteinGym verifier's failure semantics."""

import json
import math
import textwrap

import pyarrow
import pyarrow.parquet as parquet
import pytest

from tasks.proteingym_common import metrics as metric_module
from tasks.proteingym_common.contract import (
    InvalidSubmission,
    validate_output_tree,
    validate_predictions,
)
from tasks.proteingym_common.grading import REWARD_KEYS, grade

ASSAYS = ("assay_01", "assay_02")
ROWS_PER_ASSAY = 12


def write_parquet(path, columns):
    parquet.write_table(pyarrow.table(columns), path)


def build_assets(directory, assays=ASSAYS, rows=ROWS_PER_ASSAY, single_class=()):
    """A miniature hidden split with the same column contract as the real one."""
    directory.mkdir(parents=True, exist_ok=True)
    row_ids, assay_ids, mutants, sequences, wildtypes, scores, labels = [], [], [], [], [], [], []
    identifier = 1
    for assay in assays:
        for index in range(rows):
            row_ids.append(identifier)
            assay_ids.append(assay)
            mutants.append(f"A{index + 1}C")
            sequences.append("ACDEFGHIKL"[: (index % 9) + 1])
            wildtypes.append("ACDEFGHIKL")
            scores.append(float(index) * (1.0 if assay == assays[0] else -1.0))
            labels.append(1.0 if assay in single_class else float(index % 2))
            identifier += 1
    write_parquet(
        directory / "hidden_inputs.parquet",
        {
            "row_id": row_ids,
            "assay_id": assay_ids,
            "mutant": mutants,
            "mutated_sequence": sequences,
            "wildtype_sequence": wildtypes,
        },
    )
    write_parquet(
        directory / "hidden_labels.parquet",
        {"row_id": row_ids, "assay_id": assay_ids, "DMS_score": scores, "DMS_score_bin": labels},
    )
    (directory / "assays.json").write_text(
        json.dumps(
            {
                "set": "fixture",
                "assays": [
                    {
                        "assay_id": assay,
                        "dms_id": f"UPSTREAM_{assay}",
                        "test_fold": 0,
                        "hidden_mutants": rows,
                    }
                    for assay in assays
                ],
            }
        )
    )
    return row_ids


def write_submission(directory, body):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "predict.py").write_text(textwrap.dedent(body))
    return directory


PERFECT = """
    import argparse
    import pyarrow, pyarrow.parquet as parquet

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    table = parquet.read_table(args.input)
    ids = table.column("row_id").to_pylist()
    assays = table.column("assay_id").to_pylist()
    mutants = table.column("mutant").to_pylist()
    # Reproduce the fixture's own ordering, which makes this a perfect ranker.
    values = []
    for assay, mutant in zip(assays, mutants):
        position = int(mutant[1:-1]) - 1
        values.append(float(position) * (1.0 if assay == "assay_01" else -1.0))
    parquet.write_table(pyarrow.table({"row_id": ids, "prediction": values}), args.output)
"""


def emulate_inference(output, hidden, inference_dir, budget):
    """Test stand-in for the separate inference container: same layout and receipt, no Docker.

    It exists only here. Production scoring has no path that runs the submission in-process.
    """
    import subprocess
    import sys

    from tasks.proteingym_common import inference as module

    inputs = hidden / module.INPUT_NAME
    if not inputs.is_file():
        return None
    paths = module.prepare(inference_dir, inputs)
    receipt = {"submission_sha256": module.tree_digests(output)}
    timeout = budget - module.REPORTING_RESERVE_SEC
    with (inference_dir / module.LOG).open("wb") as log:
        try:
            code = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(output / "predict.py"),
                    "--input",
                    str(paths["input"] / module.INPUT_NAME),
                    "--output",
                    str(paths["output"] / module.PREDICTIONS),
                ],
                cwd=output,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(timeout, 0.1),
                check=False,
            ).returncode
            receipt.update(status="completed" if code == 0 else "nonzero_exit", exit_code=code)
        except subprocess.TimeoutExpired:
            receipt.update(status="timeout", timeout_seconds=timeout)
    receipt["seconds"] = 0.5
    (inference_dir / module.RECEIPT).write_text(json.dumps(receipt))
    return receipt


def isolated_grade(output, hidden, report_dir, budget):
    inference_dir = report_dir.parent / "inference"
    emulate_inference(output, hidden, inference_dir, budget)
    return grade(output, hidden, report_dir, budget, inference_dir)


def run_grade(tmp_path, body=PERFECT, *, budget=600, assets=None, submission_files=None):
    hidden = assets if assets is not None else tmp_path / "hidden"
    if assets is None:
        build_assets(hidden)
    output = (
        write_submission(tmp_path / "output", body) if body is not None else (tmp_path / "output")
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, content in (submission_files or {}).items():
        (output / name).write_text(content)
    report_dir = tmp_path / "verifier"
    code = isolated_grade(output, hidden, report_dir, budget)
    status = json.loads((report_dir / "status.json").read_text())
    reward_path = report_dir / "reward.json"
    reward = json.loads(reward_path.read_text()) if reward_path.is_file() else None
    report = json.loads((report_dir / "evaluation_report.json").read_text())
    return code, status, reward, report


def test_a_perfect_ranker_scores_every_metric_at_its_maximum(tmp_path):
    code, status, reward, report = run_grade(tmp_path)
    assert code == 0
    assert status["evaluation_status"] == "completed"
    assert status["eligible_for_aggregation"] is True
    assert set(reward) == set(REWARD_KEYS)
    assert reward["mean_spearman"] == pytest.approx(1.0)
    assert reward["mean_ndcg_10"] == pytest.approx(1.0)
    assert reward["mean_top10_recall"] == pytest.approx(1.0)
    assert status["hidden_mutants_scored"] == 2 * ROWS_PER_ASSAY
    summary = report["metrics"]["summary"]
    assert summary["spearman"]["assays_scored"] == summary["spearman"]["assays_total"] == 2
    # The report carries the per-assay detail and the upstream identity of each assay.
    assert set(report["metrics"]["per_assay"]) == set(ASSAYS)
    assert report["assay_identity"]["assay_01"]["dms_id"] == "UPSTREAM_assay_01"
    assert report["submission_sha256"]["predict.py"]
    assert report["prediction_sha256"]


def test_a_reversed_ranker_is_scored_not_rejected(tmp_path):
    body = PERFECT.replace("values.append(float(position)", "values.append(-float(position)")
    code, status, reward, _ = run_grade(tmp_path, body)
    assert code == 0
    assert status["evaluation_status"] == "completed"
    assert reward["mean_spearman"] == pytest.approx(-1.0)


# The exact write statement in PERFECT, so each invalid case can rewrite just that line.
WRITE = 'parquet.write_table(pyarrow.table({"row_id": ids, "prediction": values}), args.output)'

INVALID_CASES = {
    "missing_entrypoint": (None, "Missing executable entry point"),
    "nonzero_exit": ("\nimport sys\nsys.exit(3)\n", "exited with code 3"),
    "no_output_file": (
        "\nimport argparse\np=argparse.ArgumentParser()\np.add_argument('--input')\np.add_argument('--output')\np.parse_args()\n",
        "did not write a prediction table",
    ),
    "constant_prediction": (
        PERFECT.replace(
            'values.append(float(position) * (1.0 if assay == "assay_01" else -1.0))',
            "values.append(1.0)",
        ),
        "constant submission",
    ),
    "nan_prediction": (
        PERFECT.replace(
            'values.append(float(position) * (1.0 if assay == "assay_01" else -1.0))',
            "values.append(float('nan'))",
        ),
        "finite",
    ),
    "duplicate_row_id": (
        PERFECT.replace(WRITE, "ids[1] = ids[0]\n    " + WRITE),
        "Duplicate row_id",
    ),
    "unknown_row_id": (
        PERFECT.replace(WRITE, "ids[0] = 999999\n    " + WRITE),
        "Unknown row_id",
    ),
    "short_table": (
        PERFECT.replace(WRITE, WRITE.replace("ids", "ids[:-1]").replace("values", "values[:-1]")),
        "Expected",
    ),
    "missing_column": (
        PERFECT.replace('"prediction": values', '"score": values'),
        "exactly the columns",
    ),
}


@pytest.mark.parametrize("case", sorted(INVALID_CASES))
def test_every_contract_violation_scores_zero_without_an_error(tmp_path, case):
    body, expected = INVALID_CASES[case]
    code, status, reward, report = run_grade(tmp_path, body)
    assert code == 0, f"{case} must complete the protocol, not fail it"
    assert status["evaluation_status"] == "invalid_submission"
    assert status["eligible_for_aggregation"] is False
    assert expected in status["reason"], status["reason"]
    assert reward == dict.fromkeys(REWARD_KEYS, 0.0)
    assert report["invalid_submission_reason"] == status["reason"]
    # An invalid submission still gets an identity receipt when there is anything to digest.
    assert "submission_sha256" in report


def test_a_link_escaping_the_submission_is_rejected(tmp_path):
    hidden = tmp_path / "hidden"
    build_assets(hidden)
    output = write_submission(tmp_path / "output", PERFECT)
    secret = tmp_path / "outside.txt"
    secret.write_text("not submitted")
    (output / "escape").symlink_to(secret)
    code = isolated_grade(output, hidden, tmp_path / "verifier", 600)
    status = json.loads((tmp_path / "verifier/status.json").read_text())
    assert code == 0
    assert status["evaluation_status"] == "invalid_submission"
    assert "escapes" in status["reason"]


def test_a_submission_that_never_finishes_is_invalid_not_an_error(tmp_path):
    body = "\nimport time\ntime.sleep(30)\n"
    code, status, reward, _ = run_grade(tmp_path, body, budget=121)
    assert code == 0
    assert status["evaluation_status"] == "invalid_submission"
    assert "did not finish" in status["reason"]
    assert reward == dict.fromkeys(REWARD_KEYS, 0.0)


def test_missing_verifier_inputs_are_an_error_with_no_reward(tmp_path):
    code, status, reward, _ = run_grade(tmp_path, assets=tmp_path / "absent")
    assert code == 1
    assert status["evaluation_status"] == "error"
    assert status["eligible_for_aggregation"] is False
    assert reward is None


def test_a_budget_below_the_reporting_reserve_is_an_error(tmp_path):
    code, status, reward, _ = run_grade(tmp_path, budget=30)
    assert code == 1
    assert status["evaluation_status"] == "error"
    assert "reporting reserve" in status["reason"]
    assert reward is None


def test_an_assay_whose_labels_cannot_support_a_metric_is_excluded_not_zeroed(tmp_path):
    hidden = tmp_path / "hidden"
    build_assets(hidden, single_class=("assay_02",))
    output = write_submission(tmp_path / "output", PERFECT)
    code = isolated_grade(output, hidden, tmp_path / "verifier", 600)
    report = json.loads((tmp_path / "verifier/evaluation_report.json").read_text())
    reward = json.loads((tmp_path / "verifier/reward.json").read_text())
    assert code == 0
    summary = report["metrics"]["summary"]
    assert summary["auc"]["assays_scored"] == 1
    assert summary["auc"]["assays_total"] == 2
    assert "auc" in report["metrics"]["per_assay"]["assay_02"]["undefined"]
    # The mean is taken over the one assay that could be scored, not over a zero.
    scored = report["metrics"]["per_assay"]["assay_01"]["metrics"]["auc"]
    assert reward["mean_auc"] == pytest.approx(scored)
    assert 0.0 < reward["mean_auc"] < 1.0
    assert summary["spearman"]["assays_scored"] == 2


def test_validate_predictions_rejects_non_numeric_and_missing_rows():
    with pytest.raises(InvalidSubmission, match="real numbers"):
        validate_predictions([1, 2], ["a", "b"], [1, 2])
    with pytest.raises(InvalidSubmission, match="finite"):
        validate_predictions([1, 2], [0.5, math.inf], [1, 2])
    with pytest.raises(InvalidSubmission, match="integers"):
        validate_predictions(["x", "y"], [0.5, 1.5], [1, 2])
    assert validate_predictions([1, 2], [0.5, 1.5], [1, 2]) == {1: 0.5, 2: 1.5}


def test_validate_output_tree_requires_a_regular_directory(tmp_path):
    with pytest.raises(InvalidSubmission, match="self-contained"):
        validate_output_tree(tmp_path / "absent")
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(InvalidSubmission, match="self-contained"):
        validate_output_tree(link)


def test_spearman_handles_ties_and_rejects_constant_vectors():
    assert metric_module.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert metric_module.spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    assert metric_module.average_ranks([5, 5, 9]) == [1.5, 1.5, 3.0]
    assert metric_module.spearman([1, 1, 2, 2], [1, 2, 3, 4]) == pytest.approx(0.8944272, abs=1e-6)
    with pytest.raises(metric_module.MetricError):
        metric_module.spearman([1, 1, 1], [1, 2, 3])
    with pytest.raises(metric_module.MetricError):
        metric_module.spearman([1, 2, 3], [2, 2, 2])


def test_auc_matches_the_mann_whitney_statistic():
    assert metric_module.auc([0.1, 0.2, 0.3, 0.4], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert metric_module.auc([0.4, 0.3, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert metric_module.auc([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 1]) == pytest.approx(0.75)
    # Tied predictions across classes contribute half credit, as rank-based AUC requires.
    assert metric_module.auc([1.0, 1.0], [0, 1]) == pytest.approx(0.5)
    with pytest.raises(metric_module.MetricError):
        metric_module.auc([0.1, 0.2], [1, 1])
    with pytest.raises(metric_module.MetricError):
        metric_module.auc([0.1, 0.2], [0, 2])


def test_ndcg_and_top10_recall_are_bounded_and_order_sensitive():
    targets = list(range(20))
    best = list(range(20))
    worst = list(reversed(range(20)))
    assert metric_module.ndcg_10(best, targets) == pytest.approx(1.0)
    assert 0 <= metric_module.ndcg_10(worst, targets) < 1
    assert metric_module.top10_recall(best, targets) == pytest.approx(1.0)
    assert metric_module.top10_recall(worst, targets) == pytest.approx(0.0)
    with pytest.raises(metric_module.MetricError, match="at least 10"):
        metric_module.top10_recall([1, 2], [1, 2])
    with pytest.raises(metric_module.MetricError):
        metric_module.ndcg_10([1, 2, 3], [5, 5, 5])


def test_aggregate_reports_the_denominator_of_every_metric():
    per_assay = {
        "assay_01": {"metrics": {"spearman": 0.5, "auc": 0.8}, "undefined": {}},
        "assay_02": {"metrics": {"spearman": 0.1}, "undefined": {"auc": "one class"}},
    }
    summary = metric_module.aggregate(per_assay)
    assert summary["spearman"] == {
        "mean": pytest.approx(0.3),
        "assays_scored": 2,
        "assays_total": 2,
    }
    assert summary["auc"] == {"mean": pytest.approx(0.8), "assays_scored": 1, "assays_total": 2}
    assert summary["ndcg_10"]["mean"] is None
    assert summary["ndcg_10"]["assays_scored"] == 0


# --- Spearman denominator is fixed by the hidden labels -------------------------------------


def test_constant_prediction_on_scorable_labels_counts_as_zero_and_stays_in_the_denominator():
    report = metric_module.assay_metrics([0.5] * 12, list(range(12)), [0, 1] * 6)
    assert report["metrics"]["spearman"] == 0.0
    assert "spearman" not in report["undefined"]
    assert "spearman" in report["notes"]


def test_unscorable_labels_remove_the_assay_from_the_spearman_denominator():
    report = metric_module.assay_metrics(list(range(12)), [3.0] * 12, [0, 1] * 6)
    assert "spearman" not in report["metrics"]
    assert "spearman" in report["undefined"]


def test_partially_constant_submission_is_scored_with_the_full_denominator(tmp_path):
    body = PERFECT.replace(
        'values.append(float(position) * (1.0 if assay == "assay_01" else -1.0))',
        'values.append(float(position) if assay == "assay_01" else 7.0)',
    )
    code, status, reward, report = run_grade(tmp_path, body)
    assert code == 0
    assert status["evaluation_status"] == "completed"
    summary = report["metrics"]["summary"]["spearman"]
    assert summary["assays_scored"] == summary["assays_total"] == 2
    assert report["metrics"]["per_assay"]["assay_02"]["metrics"]["spearman"] == 0.0
    assert reward["mean_spearman"] == pytest.approx(0.5)


def test_fully_constant_submission_remains_invalid(tmp_path):
    body = PERFECT.replace(
        'values.append(float(position) * (1.0 if assay == "assay_01" else -1.0))',
        "values.append(7.0)",
    )
    code, status, reward, _ = run_grade(tmp_path, body)
    assert code == 0
    assert status["evaluation_status"] == "invalid_submission"
    assert reward == dict.fromkeys(REWARD_KEYS, 0.0)


def test_assay_with_unscorable_hidden_labels_is_excluded_end_to_end(tmp_path):
    hidden = tmp_path / "hidden"
    build_assets(hidden)
    labels = parquet.read_table(hidden / "hidden_labels.parquet").to_pydict()
    labels["DMS_score"] = [
        3.0 if assay == "assay_02" else score
        for assay, score in zip(labels["assay_id"], labels["DMS_score"], strict=True)
    ]
    write_parquet(hidden / "hidden_labels.parquet", labels)
    code, status, reward, report = run_grade(tmp_path, assets=hidden)
    assert code == 0
    summary = report["metrics"]["summary"]["spearman"]
    assert summary["assays_scored"] == 1
    assert summary["assays_total"] == 2
    assert reward["mean_spearman"] == pytest.approx(1.0)


# --- Prediction table contract versus trusted-input failures ---------------------------------

SCHEMA_CASES = {
    "extra_column": (
        WRITE.replace('"prediction": values}', '"prediction": values, "extra": values}'),
        "exactly the columns",
    ),
    "float_row_id": (
        WRITE.replace('"row_id": ids', '"row_id": [float(i) for i in ids]'),
        "row_id must be an integer column",
    ),
    "integer_prediction": (
        WRITE.replace('"prediction": values', '"prediction": [int(v * 1000) for v in values]'),
        "prediction must be a floating-point column",
    ),
    "string_prediction": (
        WRITE.replace('"prediction": values', '"prediction": [str(v) for v in values]'),
        "prediction must be a floating-point column",
    ),
    "null_prediction": (
        WRITE.replace('"prediction": values', '"prediction": [None] + values[1:]'),
        "must not contain nulls",
    ),
    "corrupt_parquet": (
        "open(args.output, 'wb').write(b'PAR1 this is not parquet')",
        "not a readable Parquet table",
    ),
    "csv_instead_of_parquet": (
        "open(args.output, 'w').write('row_id,prediction\\n1,0.5\\n')",
        "not a readable Parquet table",
    ),
    "output_is_a_directory": (
        "__import__('os').mkdir(args.output)",
        "did not write",
    ),
}


@pytest.mark.parametrize("case", sorted(SCHEMA_CASES))
def test_malformed_prediction_files_are_invalid_submissions(tmp_path, case):
    replacement, expected = SCHEMA_CASES[case]
    code, status, reward, report = run_grade(tmp_path, PERFECT.replace(WRITE, replacement))
    assert code == 0, status
    assert status["evaluation_status"] == "invalid_submission"
    assert expected in status["reason"], status["reason"]
    assert reward == dict.fromkeys(REWARD_KEYS, 0.0)


@pytest.mark.parametrize("damage", ["corrupt_inputs", "missing_label_column", "corrupt_labels"])
def test_trusted_input_faults_are_errors_without_reward(tmp_path, damage):
    hidden = tmp_path / "hidden"
    build_assets(hidden)
    if damage == "corrupt_inputs":
        (hidden / "hidden_inputs.parquet").write_bytes(b"not parquet")
    elif damage == "corrupt_labels":
        (hidden / "hidden_labels.parquet").write_bytes(b"not parquet")
    else:
        labels = parquet.read_table(hidden / "hidden_labels.parquet").to_pydict()
        labels.pop("DMS_score_bin")
        write_parquet(hidden / "hidden_labels.parquet", labels)
    code, status, reward, _ = run_grade(tmp_path, assets=hidden)
    assert code == 1
    assert status["evaluation_status"] == "error"
    assert reward is None


def test_a_retry_never_reuses_a_previous_reward(tmp_path):
    report_dir = tmp_path / "verifier"
    report_dir.mkdir()
    stale = {
        "mean_spearman": 0.99,
        "mean_ndcg_10": 0.99,
        "mean_top10_recall": 0.99,
        "mean_auc": 0.99,
    }
    (report_dir / "reward.json").write_text(json.dumps(stale))
    (report_dir / "predictions.parquet").write_bytes(b"stale")
    # First retry fails inside the verifier: the stale reward must be gone, not kept.
    code, status, reward, _ = run_grade(tmp_path, assets=tmp_path / "absent")
    assert code == 1 and status["evaluation_status"] == "error" and reward is None
    # Second retry hits a broken submission: it must write a fresh zero, not the stale score.
    (report_dir / "reward.json").write_text(json.dumps(stale))
    hidden = tmp_path / "hidden2"
    build_assets(hidden)
    (tmp_path / "output").mkdir(exist_ok=True)
    (tmp_path / "output" / "predict.py").write_text(
        textwrap.dedent(PERFECT.replace(WRITE, "open(args.output, 'wb').write(b'bad')"))
    )
    code = isolated_grade(tmp_path / "output", hidden, report_dir, 600)
    assert code == 0
    assert json.loads((report_dir / "reward.json").read_text()) == dict.fromkeys(REWARD_KEYS, 0.0)


# --- The grader accepts only the isolated inference run -------------------------------------


def _prepared(tmp_path):
    hidden = tmp_path / "hidden"
    build_assets(hidden)
    output = write_submission(tmp_path / "output", PERFECT)
    return hidden, output, tmp_path / "verifier", tmp_path / "inference"


def test_missing_inference_receipt_is_an_error_not_a_fallback(tmp_path):
    hidden, output, report_dir, inference_dir = _prepared(tmp_path)
    inference_dir.mkdir()
    assert grade(output, hidden, report_dir, 600, inference_dir) == 1
    status = json.loads((report_dir / "status.json").read_text())
    assert status["evaluation_status"] == "error"
    assert "receipt is missing" in status["reason"]
    assert not (report_dir / "reward.json").exists()
    # The grader must not have produced predictions by running the entry point itself.
    assert not (report_dir / "predictions.parquet").exists()


@pytest.mark.parametrize("problem", ["infrastructure_error", "different_submission", "unknown"])
def test_untrustworthy_inference_receipts_are_errors(tmp_path, problem):
    hidden, output, report_dir, inference_dir = _prepared(tmp_path)
    receipt = emulate_inference(output, hidden, inference_dir, 600)
    if problem == "infrastructure_error":
        receipt.update(status="infrastructure_error", error="daemon unavailable")
    elif problem == "different_submission":
        receipt["submission_sha256"] = {"predict.py": "0" * 64}
    else:
        receipt["status"] = "something-else"
    (inference_dir / "receipt.json").write_text(json.dumps(receipt))
    assert grade(output, hidden, report_dir, 600, inference_dir) == 1
    assert json.loads((report_dir / "status.json").read_text())["evaluation_status"] == "error"
    assert not (report_dir / "reward.json").exists()


def test_a_new_inference_run_never_inherits_old_predictions(tmp_path):
    from tasks.proteingym_common import inference as module

    hidden, output, report_dir, inference_dir = _prepared(tmp_path)
    emulate_inference(output, hidden, inference_dir, 600)
    assert (inference_dir / "out" / "predictions.parquet").is_file()
    marker = inference_dir.stat().st_ino
    module.prepare(inference_dir, hidden / module.INPUT_NAME)
    assert not (inference_dir / "out" / "predictions.parquet").exists()
    assert not (inference_dir / "receipt.json").exists()
    # The directory itself survives, because the verifier bind-mounts it.
    assert inference_dir.stat().st_ino == marker


def test_inference_input_is_the_label_free_feature_table(tmp_path):
    from tasks.proteingym_common import inference as module

    hidden, output, report_dir, inference_dir = _prepared(tmp_path)
    paths = module.prepare(inference_dir, hidden / module.INPUT_NAME)
    names = parquet.read_schema(paths["input"] / module.INPUT_NAME).names
    assert names == ["row_id", "assay_id", "mutant", "mutated_sequence", "wildtype_sequence"]
    assert sorted(p.name for p in inference_dir.iterdir()) == ["input", "out"]


@pytest.mark.parametrize(
    "body", [PERFECT, PERFECT.replace(WRITE, "open(args.output, 'wb').write(b'x')")]
)
def test_scored_submission_identity_is_recorded_for_the_shared_regrade_path(tmp_path, body):
    """Regression: `infra.evaluation` binds the scored files through verifier/submission.json."""
    from infra.task_sources import inventory

    code, status, reward, report = run_grade(tmp_path, body)
    identity = json.loads((tmp_path / "verifier/submission.json").read_text())
    expected = {
        name: item["sha256"] for name, item in inventory(tmp_path / "output")["files"].items()
    }
    assert identity["sha256"] == expected == report["submission_sha256"]
    assert status["evaluation_status"] in ("completed", "invalid_submission")
