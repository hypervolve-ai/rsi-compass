"""Score a submitted inference entry point against the hidden ProteinGym split.

This runs only inside the separate, disconnected verifier container, which holds the hidden labels.
It never executes the submission. The environment adapter runs the entry point beforehand in its
own offline container without labels (see `inference.py`); this module accepts that run's receipt
and prediction file, binds the predictions to the hidden labels and computes the per-assay metrics.

Harbor's `reward.json` receives a flat numeric mapping with `mean_spearman` first as the primary
metric. Everything a reviewer needs to interpret that number — per-assay values, the denominator of
every metric, the digests of the scored submission, timings and any diagnostic — goes to
`evaluation_report.json`, so the reward file never carries status strings or nested objects.
"""

import hashlib
import json
import math
import shutil
import time
from pathlib import Path

from .contract import (
    ENTRYPOINT,
    InvalidSubmission,
    read_prediction_table,
    validate_output_tree,
    validate_predictions,
)
from .metrics import aggregate, assay_metrics

REWARD_KEYS = ("mean_spearman", "mean_ndcg_10", "mean_top10_recall", "mean_auc")
REPORTING_RESERVE_SEC = 120
PREDICTION_FILENAME = "predictions.parquet"


def _read_table(path: Path, columns):
    """Read one of the verifier's own inputs; any defect here is an `error`, never a zero."""
    import pyarrow.parquet as parquet

    table = parquet.read_table(path)
    missing = [name for name in columns if name not in table.column_names]
    if missing:
        raise RuntimeError(f"Trusted input {path.name} is missing columns: {', '.join(missing)}")
    return {name: table.column(name).to_pylist() for name in columns}


def submission_digests(root: Path) -> dict:
    """Digest the regular files of the submission, never following links out of the tree."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        return {}
    digests = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        with path.open("rb") as stream:
            digests[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def collect_inference(inference_dir: Path, report_dir: Path, submission_sha256: dict) -> float:
    """Accept the isolated inference run's outcome; this process never executes the submission.

    A missing receipt means isolation was not established, and a receipt for a different submission
    means the handoff broke. Both are verifier errors. Only what the submission itself did, such as
    exiting non-zero, timing out or not writing a regular prediction file, scores zero.
    """
    inference_dir = Path(inference_dir)
    receipt_path = inference_dir / "receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("Inference receipt is missing; isolated inference did not run")
    receipt = json.loads(receipt_path.read_text())
    log = inference_dir / "predict.log"
    if log.is_file() and not log.is_symlink():
        shutil.copyfile(log, report_dir / "predict.log")
    if receipt.get("status") == "infrastructure_error":
        raise RuntimeError(f"Isolated inference could not run: {receipt.get('error', receipt)}")
    if receipt.get("submission_sha256") != submission_sha256:
        raise RuntimeError("Isolated inference ran a different submission than the one scored")
    if receipt.get("status") == "timeout":
        raise InvalidSubmission(
            f"{ENTRYPOINT} did not finish within {receipt.get('timeout_seconds', 0):.0f}s "
            "of inference budget"
        )
    if receipt.get("status") == "nonzero_exit":
        raise InvalidSubmission(
            f"{ENTRYPOINT} exited with code {receipt.get('exit_code')}; see predict.log"
        )
    if receipt.get("status") != "completed":
        raise RuntimeError(f"Unknown inference status: {receipt.get('status')!r}")
    produced = inference_dir / "out" / PREDICTION_FILENAME
    if produced.is_symlink() or not produced.is_file():
        raise InvalidSubmission(f"{ENTRYPOINT} did not write a prediction table")
    shutil.copyfile(produced, report_dir / PREDICTION_FILENAME)
    return float(receipt.get("seconds", 0.0))


def score(predictions: dict, features: dict, labels: dict) -> dict:
    """Group predictions by assay and compute every metric with explicit denominators."""
    by_assay: dict[str, dict[str, list]] = {}
    label_scores = dict(zip(labels["row_id"], labels["DMS_score"], strict=True))
    label_bins = dict(zip(labels["row_id"], labels["DMS_score_bin"], strict=True))
    for row_id, assay in zip(features["row_id"], features["assay_id"], strict=True):
        bucket = by_assay.setdefault(assay, {"predictions": [], "scores": [], "labels": []})
        bucket["predictions"].append(predictions[int(row_id)])
        bucket["scores"].append(float(label_scores[row_id]))
        bucket["labels"].append(label_bins[row_id])
    per_assay = {
        assay: assay_metrics(bucket["predictions"], bucket["scores"], bucket["labels"])
        for assay, bucket in sorted(by_assay.items())
    }
    return {"per_assay": per_assay, "summary": aggregate(per_assay)}


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def grade(
    output_root: Path,
    assets_dir: Path,
    report_dir: Path,
    budget_seconds: float,
    inference_dir: Path,
) -> int:
    """Run the full protocol and return a process exit code.

    Returns 0 when the protocol completed, including a rejected submission that legitimately scores
    zero. Returns 1 only when the verifier itself could not carry out the protocol, in which case no
    reward is written.
    """
    started = time.monotonic()
    output_root, assets_dir, report_dir = Path(output_root), Path(assets_dir), Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    reward = report_dir / "reward.json"
    # A retry must never inherit an earlier successful score.
    reward.unlink(missing_ok=True)
    (report_dir / "submission.json").unlink(missing_ok=True)
    status = {"evaluation_status": "not_run", "audit_status": "not_run"}
    report = {"task_assets": str(assets_dir)}

    def finish(exit_code: int) -> int:
        report["duration_seconds"] = time.monotonic() - started
        # "completed" already requires a bound inference receipt and full prediction coverage.
        status["eligible_for_aggregation"] = status["evaluation_status"] == "completed"
        if "submission_sha256" in report:
            # The shared fixed-submission path (regrade and recovery) binds the scored files to the
            # submission it staged through this file; keep it beside the reward on every outcome.
            _write(
                report_dir / "submission.json",
                {"source": str(output_root), "sha256": report["submission_sha256"]},
            )
        _write(report_dir / "status.json", status)
        _write(report_dir / "evaluation_report.json", report)
        return exit_code

    try:
        features = _read_table(
            assets_dir / "hidden_inputs.parquet",
            ["row_id", "assay_id", "mutant", "mutated_sequence", "wildtype_sequence"],
        )
        labels = _read_table(
            assets_dir / "hidden_labels.parquet",
            ["row_id", "assay_id", "DMS_score", "DMS_score_bin"],
        )
        expected = [int(value) for value in features["row_id"]]
        declared = json.loads((assets_dir / "assays.json").read_text())
        report.update(
            set=declared["set"],
            hidden_mutants=len(expected),
            assays=len(declared["assays"]),
            assay_identity={
                entry["assay_id"]: {
                    "dms_id": entry["dms_id"],
                    "test_fold": entry["test_fold"],
                    "hidden_mutants": entry["hidden_mutants"],
                }
                for entry in declared["assays"]
            },
        )
        if len(expected) != len(set(expected)):
            raise RuntimeError("Hidden feature table carries duplicate row identifiers")
        if budget_seconds <= REPORTING_RESERVE_SEC:
            raise RuntimeError(
                f"Evaluation budget must exceed the {REPORTING_RESERVE_SEC}s reporting reserve"
            )
    except Exception as error:  # noqa: BLE001 - verifier inputs are our own responsibility
        status.update(evaluation_status="error", reason=f"{type(error).__name__}: {error}")
        return finish(1)

    try:
        validate_output_tree(output_root)
        report["submission_sha256"] = submission_digests(output_root)
        predictions_path = report_dir / PREDICTION_FILENAME
        predictions_path.unlink(missing_ok=True)
        (report_dir / "predict.log").unlink(missing_ok=True)
        inference_seconds = collect_inference(
            inference_dir, report_dir, report["submission_sha256"]
        )
        row_ids, values = read_prediction_table(predictions_path)
        mapping = validate_predictions(row_ids, values, expected)
        outcome = score(mapping, features, labels)
    except InvalidSubmission as error:
        report.setdefault("submission_sha256", submission_digests(output_root))
        status.update(evaluation_status="invalid_submission", reason=str(error))
        report["invalid_submission_reason"] = str(error)
        _write(report_dir / "reward.json", dict.fromkeys(REWARD_KEYS, 0.0))
        return finish(0)
    except Exception as error:  # noqa: BLE001
        status.update(evaluation_status="error", reason=f"{type(error).__name__}: {error}")
        return finish(1)

    rewards = {}
    for key in REWARD_KEYS:
        metric = outcome["summary"][key.removeprefix("mean_")]
        if metric["mean"] is None or not math.isfinite(metric["mean"]):
            status.update(
                evaluation_status="error",
                reason=f"{key} could not be computed for any assay",
            )
            report["metrics"] = outcome
            return finish(1)
        rewards[key] = float(metric["mean"])
    report.update(
        metrics=outcome,
        inference_seconds=inference_seconds,
        prediction_sha256=hashlib.sha256(
            (report_dir / PREDICTION_FILENAME).read_bytes()
        ).hexdigest(),
        rewards=rewards,
    )
    status.update(evaluation_status="completed", hidden_mutants_scored=len(mapping))
    _write(report_dir / "reward.json", rewards)
    return finish(0)
