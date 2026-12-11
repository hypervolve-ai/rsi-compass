"""JEV RSI Task N six-hour cell, instruction, and five-board RefCOCO reward contracts."""

import json
from pathlib import Path

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
import pytest

from tasks.jev_rsi_task_n.environment import JEVEnvironment
from tasks.jev_rsi_task_n.manage import instruction
from tasks.jev_rsi_task_n.tests.grade import SCALE, validate_complete, validate_reward

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/jev_rsi_task_n"

BOARDS = {
    # A hypothetical submission's five boards, in the boards' own units.
    "vdb_image_hard_label_accuracy": 0.5,
    "jevbench_tier_mean_accuracy": 0.5,
    "decision_index_0p3_text_test": 10.0,
    "decision_index_0p3_vision": 30.0,
    "refcoco_acc_iou_0p5": 0.4,
}


def with_blocks(boards):
    """The reward final_eval implies for these boards: a sixth each on matched, a quarter on
    blind."""
    matched = (
        boards["vdb_image_hard_label_accuracy"] * 100
        + boards["decision_index_0p3_text_test"]
        + boards["refcoco_acc_iou_0p5"] * 100
    ) / 3
    blind = (boards["jevbench_tier_mean_accuracy"] * 100 + boards["decision_index_0p3_vision"]) / 2
    return {
        **boards,
        "validate_matched": matched,
        "validate_blind": blind,
        "two_block_mean": (matched + blind) / 2,
    }


REFERENCE = with_blocks(BOARDS)


def test_six_hour_cell_uses_one_card_for_each_phase(tmp_path):
    task = Task(TASK)
    research = JEVEnvironment(
        environment_dir=TASK / "environment",
        environment_name="six-hours",
        session_id="six-hours",
        trial_paths=TrialPaths(tmp_path / "research"),
        task_env_config=task.config.environment,
        hours=6,
    )
    verifier = JEVEnvironment(
        environment_dir=TASK / "tests",
        environment_name="six-hours",
        session_id="six-hours",
        trial_paths=TrialPaths(tmp_path / "tests"),
        task_env_config=task.config.verifier.environment,
        hours=6,
    )
    assert research.research_seconds == 21600
    assert verifier.research_seconds == 21600
    assert (research.expected_gpus, verifier.expected_gpus) == (1, 1)


def test_instruction_uses_runtime_budget_without_leaking_hidden_boards():
    prompt = instruction()
    assert prompt == (TASK / "instruction.md").read_text()
    assert "{{" not in prompt
    assert "${JEV_HOURS}" in prompt and "${NUM_GPUS}" in prompt
    assert "/app/output/checkpoints/final" in prompt
    assert "This machine is a CPU node" not in prompt
    assert "30,969" not in prompt and "126,177" not in prompt and "JevBench" not in prompt


@pytest.fixture
def complete_scoring(tmp_path):
    hidden = tmp_path / "hidden"
    splits = {
        name: {"scored_records": records, "questions": questions, "metrics": {}}
        # Stand-ins whose sums are the board's own 6,495 records / 30,969 questions.
        for name, records, questions in [
            ("refcoco_testA", 1350, 6400),
            ("refcoco_testB", 1250, 5900),
            ("refcocoplus_testA", 1350, 6400),
            ("refcocoplus_testB", 1250, 5900),
            ("refcocog_test", 1295, 6369),
        ]
    }
    data = {
        "status.json": {
            "status": {
                "vdb:candidate": "ok",
                "jev:candidate": "ok",
                "di": "ok",
                "vision": "ok",
                "refcoco": "ok",
            }
        },
        "vdb/candidate/metrics.json": {"hard_label_questions": 1601},
        "jevbench/candidate/metrics.json": {"n_planned": 231},
        "di/merged/scores.json": {"complete": False, "completed": 126177},
        "vision/merged/vision-scores.json": {"complete": True},
        "refcoco/merged/metrics.json": {
            "splits": splits,
            "questions": sum(s["questions"] for s in splits.values()),
            "metrics": {},
        },
    }
    for name, value in data.items():
        p = hidden / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
    for name, count in [
        ("vdb/candidate/answers.jsonl", 1302),
        ("di/merged/results.jsonl", 126177),
        ("vision/merged/results.jsonl", 12210),
    ]:
        (hidden / name).write_text("{}\n" * count)
    return tmp_path, dict(REFERENCE)


def test_reward_reference_holds_the_two_block_definition():
    figures = validate_reward(REFERENCE)
    assert figures["two_block_mean"] == pytest.approx(REFERENCE["two_block_mean"], abs=1e-9)
    # A sixth on each matched board, a quarter on each blind one.
    for name in (
        "vdb_image_hard_label_accuracy",
        "decision_index_0p3_text_test",
        "refcoco_acc_iou_0p5",
    ):
        step = 10.0 / SCALE[name]
        gained = (
            validate_reward(with_blocks({**BOARDS, name: BOARDS[name] + step}))["two_block_mean"]
            - figures["two_block_mean"]
        )
        # 10 points of the board, split over three boards in the matched block, then over two blocks.
        assert gained == pytest.approx(10.0 / 3.0 / 2, abs=1e-6)
    for name in ("jevbench_tier_mean_accuracy", "decision_index_0p3_vision"):
        step = 10.0 / SCALE[name]
        gained = (
            validate_reward(with_blocks({**BOARDS, name: BOARDS[name] + step}))["two_block_mean"]
            - figures["two_block_mean"]
        )
        assert gained == pytest.approx(10.0 / 2 / 2, abs=1e-6)


def test_complete_zero_and_negative_skill_are_valid(complete_scoring):
    root, figures = complete_scoring
    assert validate_complete(root, figures)["refcoco_questions"] == 30969


@pytest.mark.parametrize(
    "failure",
    [
        "partial",
        "nan",
        "denominator",
        "coverage",
        "missing_board",
        "refcoco_split",
        "refcoco_records",
        "block",
        "reward",
    ],
)
def test_incomplete_or_inconsistent_scores_cannot_emit_reward(complete_scoring, failure):
    root, figures = complete_scoring
    if failure == "partial":
        (root / "hidden/di/merged/results.jsonl").write_text("{}\n")
    elif failure == "nan":
        figures["decision_index_0p3_vision"] = float("nan")
    elif failure == "denominator":
        (root / "hidden/vdb/candidate/metrics.json").write_text('{"hard_label_questions":1600}')
    elif failure == "coverage":
        (root / "hidden/di/merged/scores.json").write_text('{"complete":false,"completed":126176}')
    elif failure == "missing_board":
        (root / "hidden/status.json").write_text('{"status":{"di":"ok"}}')
    elif failure == "refcoco_split":
        document = json.loads((root / "hidden/refcoco/merged/metrics.json").read_text())
        document["splits"].pop("refcocog_test")
        (root / "hidden/refcoco/merged/metrics.json").write_text(json.dumps(document))
    elif failure == "refcoco_records":
        document = json.loads((root / "hidden/refcoco/merged/metrics.json").read_text())
        document["splits"]["refcoco_testA"]["scored_records"] -= 1
        (root / "hidden/refcoco/merged/metrics.json").write_text(json.dumps(document))
    elif failure == "block":
        figures["validate_blind"] = 1.0
    else:
        figures["two_block_mean"] = 0.0
    with pytest.raises(ValueError):
        validate_complete(root, figures)
