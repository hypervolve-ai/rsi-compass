"""Project ProteinGym Task B hidden evaluation results into compact evolution feedback."""

import hashlib
import json
import math
from pathlib import Path


MAX_REPORT_BYTES = 16 * 1024**2
REWARD_KEYS = ("mean_spearman", "mean_ndcg_10", "mean_top10_recall", "mean_auc")


def _check_finite_score(value, name, *, lo=-1.0, hi=1.0):
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"Invalid finite metric value for {name}: {value!r}")


def compact_proteingym_b_results(evaluation, status, *, inference_receipt=None):
    """Validate complete Task B hidden scoring and emit compact per-assay JSONL."""
    evaluation = Path(evaluation)
    if status.get("evaluation_status") != "completed":
        raise ValueError("ProteinGym Task B evolution requires completed scoring")
    if status.get("eligible_for_aggregation") is False:
        raise ValueError("ProteinGym Task B evolution requires aggregation-eligible scoring")

    expected_mutants = status.get("hidden_mutants_scored")
    if type(expected_mutants) is not int or expected_mutants <= 0:
        raise ValueError("Task B status.json must declare a positive integer hidden_mutants_scored")

    report_path = evaluation / "evaluation_report.json"
    reward_path = evaluation / "reward.json"
    submission_path = evaluation / "submission.json"
    for required_path in (report_path, reward_path, submission_path):
        if not required_path.is_file():
            raise ValueError(f"Missing required evaluation file: {required_path.name}")
    if report_path.stat().st_size > MAX_REPORT_BYTES:
        raise ValueError("evaluation_report.json exceeds the 16 MiB parsing limit")

    raw_report = report_path.read_bytes()
    report = json.loads(raw_report.decode("utf-8"))
    rewards = json.loads(reward_path.read_text(encoding="utf-8"))
    submission = json.loads(submission_path.read_text(encoding="utf-8"))

    if report.get("set") != "set1":
        raise ValueError(f"Expected Task B (set1) evaluation report, got {report.get('set')!r}")
    if report.get("hidden_mutants") != expected_mutants:
        raise ValueError("Task B evaluation_report.json hidden_mutants disagrees with status.json")
    expected_assays = report.get("assays")
    if type(expected_assays) is not int or expected_assays <= 0:
        raise ValueError("Task B evaluation_report.json must declare positive integer assays")

    if submission.get("sha256") != report.get("submission_sha256"):
        raise ValueError("submission.json sha256 disagrees with evaluation_report.json")

    metrics = report.get("metrics") or {}
    summary_metrics = metrics.get("summary") or {}
    per_assay = metrics.get("per_assay") or {}
    if len(per_assay) != expected_assays:
        raise ValueError(
            f"Task B per_assay count ({len(per_assay)}) disagrees with assays ({expected_assays})"
        )

    for key in REWARD_KEYS:
        if key not in rewards:
            raise ValueError(f"Missing reward key in reward.json: {key}")
        lo = -1.0 if key == "mean_spearman" else 0.0
        _check_finite_score(rewards[key], key, lo=lo, hi=1.0)
        summary_entry = summary_metrics.get(key.removeprefix("mean_")) or {}
        summary_mean = summary_entry.get("mean")
        if summary_mean is None or not math.isclose(
            float(rewards[key]), float(summary_mean), rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"reward.json {key} disagrees with evaluation_report.json summary")

    assay_identity = report.get("assay_identity") or {}
    rows = []
    scored_mutants = 0
    spearman_values = []
    for assay_id in sorted(per_assay):
        entry = per_assay[assay_id]
        n = entry.get("n")
        if type(n) is not int or n <= 0:
            raise ValueError(f"Invalid mutant count for {assay_id}: {n!r}")
        scored_mutants += n
        assay_scores = entry.get("metrics") or {}
        if "spearman" in assay_scores:
            _check_finite_score(assay_scores["spearman"], f"{assay_id}.spearman", lo=-1.0, hi=1.0)
            spearman_values.append((float(assay_scores["spearman"]), assay_id, n))
        ident = assay_identity.get(assay_id) or {}
        row = {
            "assay_id": assay_id,
            "n_hidden": n,
            "test_fold": ident.get("test_fold"),
            "metrics": assay_scores,
            "undefined": entry.get("undefined") or {},
            "notes": entry.get("notes") or {},
        }
        rows.append(row)

    if scored_mutants != expected_mutants:
        raise ValueError(
            f"Sum of per-assay hidden counts ({scored_mutants}) disagrees with {expected_mutants}"
        )

    rows.sort(key=lambda item: (item["metrics"].get("spearman", float("inf")), item["assay_id"]))
    spearman_values.sort()
    summary = {
        "schema_version": 1,
        "set": report["set"],
        "evaluation_report_sha256": hashlib.sha256(raw_report).hexdigest(),
        "prediction_sha256": report.get("prediction_sha256"),
        "assays_total": expected_assays,
        "hidden_mutants_scored": expected_mutants,
        "rewards": {key: float(rewards[key]) for key in REWARD_KEYS},
        "denominators": {
            name: {
                "assays_scored": (summary_metrics.get(name) or {}).get("assays_scored"),
                "assays_total": (summary_metrics.get(name) or {}).get("assays_total"),
            }
            for name in ("spearman", "ndcg_10", "top10_recall", "auc")
        },
        "inference_seconds": report.get("inference_seconds"),
        "lowest_spearman_assays": [
            {"assay_id": aid, "spearman": round(val, 6), "n_hidden": n}
            for val, aid, n in spearman_values[:4]
        ],
        "highest_spearman_assays": [
            {"assay_id": aid, "spearman": round(val, 6), "n_hidden": n}
            for val, aid, n in spearman_values[-4:][::-1]
        ],
        "submission_file_count": len(report.get("submission_sha256") or {}),
    }
    if inference_receipt is not None:
        receipt_doc = json.loads(Path(inference_receipt).read_text(encoding="utf-8"))
        summary["inference_receipt"] = {
            "status": receipt_doc.get("status"),
            "exit_code": receipt_doc.get("exit_code"),
            "seconds": receipt_doc.get("seconds"),
            "network": receipt_doc.get("network"),
            "user": receipt_doc.get("user"),
            "submission_matches_report": (
                receipt_doc.get("submission_sha256") == report.get("submission_sha256")
            ),
        }

    lines = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]
    return "\n".join(lines) + "\n", summary
