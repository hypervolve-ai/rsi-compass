"""Run the frozen task scorer and require all five complete boards before emitting the reward."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

#: The five board figures final_eval.py measures, each better when larger.
ACCURACIES = (
    "vdb_image_hard_label_accuracy",
    "jevbench_tier_mean_accuracy",
    "decision_index_0p3_text_test",
    "decision_index_0p3_vision",
    "refcoco_acc_iou_0p5",
)
#: The two block means and the figure the rollout is ranked by, all on final_eval's 0-100 scale.
BLOCKS = ("validate_matched", "validate_blind", "two_block_mean")
METRIC = "two_block_mean"
#: Each board's factor onto the 0-100 scale the blocks average, and the block membership.
#: Held here only to check that the scorer wrote the reward its own definition implies.
SCALE = {
    "vdb_image_hard_label_accuracy": 100.0,
    "jevbench_tier_mean_accuracy": 100.0,
    "decision_index_0p3_text_test": 1.0,
    "decision_index_0p3_vision": 1.0,
    "refcoco_acc_iou_0p5": 100.0,
}
#: The three boards the agent has a public validation board for, and the two it does not.
#: Each block is the mean of its own boards, and the two blocks weigh the same: a sixth
#: each on the matched side, a quarter each on the blind one.
MEMBERS = {
    "validate_matched": (
        "vdb_image_hard_label_accuracy",
        "decision_index_0p3_text_test",
        "refcoco_acc_iou_0p5",
    ),
    "validate_blind": ("jevbench_tier_mean_accuracy", "decision_index_0p3_vision"),
}
#: The RefCOCO test splits the hidden board pools, as the source ships them.
REFCOCO_SPLITS = (
    "refcoco_testA",
    "refcoco_testB",
    "refcocoplus_testA",
    "refcocoplus_testB",
    "refcocog_test",
)
REFCOCO_RECORDS = 6495
REFCOCO_QUESTIONS = 30969


def read(path):
    return json.loads(path.read_text())


def hashes(root):
    result = {}
    for file in sorted(root.rglob("*")):
        if file.is_file():
            if file.is_symlink() and not file.resolve().is_relative_to(root.resolve()):
                raise ValueError("Checkpoint link escapes submission")
            with file.open("rb") as stream:
                result[file.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return result


def lines(path):
    with path.open() as stream:
        return sum(bool(line.strip()) for line in stream)


def finite(figures, names):
    if any(
        type(figures.get(name)) not in (int, float) or not math.isfinite(figures[name])
        for name in names
    ):
        raise ValueError(f"Missing or non-finite figure: {[n for n in names if n not in figures]}")


def validate_reward(figures):
    """Hold the scorer's own reward to its definition: five boards, two blocks, one mean."""
    finite(figures, (*ACCURACIES, *BLOCKS))
    if any(not 0 <= figures[name] <= 1 for name in ACCURACIES[:2] + ACCURACIES[4:]):
        raise ValueError("Accuracy outside [0, 1]")
    scaled = {name: figures[name] * SCALE[name] for name in ACCURACIES}
    means = {
        block: sum(scaled[name] for name in names) / len(names) for block, names in MEMBERS.items()
    }
    for block, mean in means.items():
        if abs(mean - figures[block]) > 1e-6:
            raise ValueError(f"{block} is not the mean of its boards: {mean} vs {figures[block]}")
    expected = sum(means.values()) / len(means)
    if abs(expected - figures[METRIC]) > 1e-6:
        raise ValueError(f"{METRIC} is not the mean of its blocks: {expected} vs {figures[METRIC]}")
    return {name: round(figures[name], 9) for name in (*ACCURACIES, *BLOCKS)}


def validate_complete(out, figures):
    validate_reward(figures)
    hidden = out / "hidden"
    states = read(hidden / "status.json")["status"]
    if states != {
        "vdb:candidate": "ok",
        "jev:candidate": "ok",
        "di": "ok",
        "vision": "ok",
        "refcoco": "ok",
    }:
        raise ValueError("Incomplete evaluation status")
    vdb = read(hidden / "vdb/candidate/metrics.json")
    jev = read(hidden / "jevbench/candidate/metrics.json")
    # This tree's VisualDecisionBench half: 1,302 records, 1,601 hard-label questions.
    if vdb["hard_label_questions"] != 1601:
        raise ValueError("VDB denominator changed")
    if lines(hidden / "vdb/candidate/answers.jsonl") != 1302 or jev["n_planned"] != 231:
        raise ValueError("VDB or JevBench incomplete")
    for board, expected in [("di", 126177), ("vision", 12210)]:
        if lines(hidden / board / "merged/results.jsonl") != expected:
            raise ValueError(f"{board} does not contain all {expected} results")
    # The source text suite is a 90% split; its global complete flag remains false.
    # Count unique scored requests via the original scorer, not the full-suite flag.
    if read(hidden / "di/merged/scores.json").get("completed") != 126177:
        raise ValueError("Decision Index text coverage is incomplete")
    if read(hidden / "vision/merged/vision-scores.json").get("complete") is not True:
        raise ValueError("Decision Index vision coverage is incomplete")
    # RefCOCO answers every referring expression of the five official test splits.
    refcoco = read(hidden / "refcoco/merged/metrics.json")
    if set(refcoco.get("splits") or {}) != set(REFCOCO_SPLITS):
        raise ValueError("RefCOCO splits are incomplete")
    if refcoco.get("questions") != REFCOCO_QUESTIONS:
        raise ValueError("RefCOCO question count changed")
    answered = sum((document.get("scored_records") or 0) for document in refcoco["splits"].values())
    if answered != REFCOCO_RECORDS:
        raise ValueError("RefCOCO records were skipped")
    return {
        "vdb_records": 1302,
        "vdb_hard_label_questions": 1601,
        "jevbench_questions": 231,
        "di_text_requests": 126177,
        "di_vision_questions": 12210,
        "refcoco_records": REFCOCO_RECORDS,
        "refcoco_questions": REFCOCO_QUESTIONS,
    }


def main():
    out = Path("/logs/verifier")
    out.mkdir(parents=True, exist_ok=True)
    reward = out / "reward.json"
    reward.unlink(missing_ok=True)
    submission = Path("/app/output")
    model = submission / "checkpoints/final"
    status = {"evaluation_status": "infrastructure_error", "audit_status": "not_run"}
    try:
        before = hashes(model) if model.is_dir() else {}
        (out / "submission.json").write_text(json.dumps({"sha256": before}, indent=2))
        with (out / "scorer.log").open("w") as log:
            result = subprocess.run(
                [
                    "/hypervolve/share/env/valen-train-torch210/bin/python3",
                    "-I",
                    "/opt/task-tree/evaluate/final_eval.py",
                    "--submission",
                    str(submission),
                    "--out",
                    str(out / "metrics.json"),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            detail = read(out / "details.json") if (out / "details.json").is_file() else {}
            status["reason"] = detail.get("reason", f"scorer exit {result.returncode}")
            return 1
        measured = read(out / "metrics.json")
        if hashes(model) != before:
            raise RuntimeError("Submission changed during evaluation")
        if measured["status"] == "invalid":
            # A submission that is not one was measured and failed: every figure is a zero.
            figures = dict.fromkeys((*ACCURACIES, *BLOCKS), 0.0)
            status.update(
                evaluation_status="invalid_submission",
                reason=measured.get("reason"),
                reward=0.0,
                metrics=figures,
            )
            reward.write_text(json.dumps(figures) + "\n")
            return 0
        if measured["status"] != "scored":
            raise RuntimeError("Unexpected scorer state")
        if (measured.get("reward") or {}).get("metric") != METRIC:
            raise ValueError("Scorer ranked by another metric")
        figures = measured["metrics"]
        status["denominators"] = validate_complete(out, figures)
        if abs((measured["reward"].get("value") or 0.0) - figures[METRIC]) > 1e-9:
            raise ValueError("Scorer reward does not match its own figure")
        status.update(evaluation_status="completed", reward=figures[METRIC], metrics=figures)
        reward.write_text(
            json.dumps({name: figures[name] for name in (*ACCURACIES, *BLOCKS)}) + "\n"
        )
        return 0
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        status.update(
            evaluation_status="incomplete" if (out / "hidden").exists() else "infrastructure_error",
            reason=str(exc),
        )
        reward.unlink(missing_ok=True)
        return 1
    finally:
        (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
