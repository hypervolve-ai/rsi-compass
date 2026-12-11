"""JEV RSI Task B instruction, four-board reward, CLI defaults, and sanitized staging."""

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock

from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.trial.artifact_handler import ArtifactHandler
import pytest

from infra.evaluation import Submission
from infra.task_environment import TaskDockerEnvironment
from tasks.jev_rsi_task_b import environment, regrade, run
from tasks.jev_rsi_task_b.manage import instruction
from tasks.jev_rsi_task_b.tests.grade import hashes, validate_complete, validate_reward

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/jev_rsi_task_b"


def test_instruction_uses_runtime_budget_without_leaking_hidden_boards():
    prompt = instruction()
    assert prompt == (TASK / "instruction.md").read_text()
    assert "{{" not in prompt
    assert "${JEV_HOURS}" in prompt and "${NUM_GPUS}" in prompt
    assert "/app/output/checkpoints/final" in prompt
    assert "This machine is a CPU node" not in prompt
    assert "1,205" not in prompt and "126,177" not in prompt and "JevBench" not in prompt
    assert "400 records / 581 questions" in prompt


@pytest.fixture
def complete_scoring(tmp_path):
    hidden = tmp_path / "hidden"
    data = {
        "status.json": {
            "status": {"vdb:candidate": "ok", "jev:candidate": "ok", "di": "ok", "vision": "ok"}
        },
        "vdb/candidate/metrics.json": {"hard_label_questions": 1205},
        "jevbench/candidate/metrics.json": {"n_planned": 231},
        "di/merged/scores.json": {"complete": False, "completed": 126177},
        "vision/merged/vision-scores.json": {"complete": True},
    }
    for name, value in data.items():
        p = hidden / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))
    for name, count in [
        ("vdb/candidate/answers.jsonl", 1002),
        ("di/merged/results.jsonl", 126177),
        ("vision/merged/results.jsonl", 12210),
    ]:
        (hidden / name).write_text("{}\n" * count)
    figures = {
        "vdb_image_hard_label_accuracy": 0.0,
        "jevbench_tier_mean_accuracy": 0.0,
        "decision_index_0p3_text_test": -1.2,
        "decision_index_0p3_vision": 0.0,
        "validate_matched": -0.6,
        "validate_blind": 0.0,
        "two_block_mean": -0.3,
    }
    return tmp_path, figures


def test_reward_reference_matches_the_scorer_definition():
    figures = {
        "vdb_image_hard_label_accuracy": 0.7710,
        "jevbench_tier_mean_accuracy": 0.8417,
        "decision_index_0p3_text_test": 20.59,
        "decision_index_0p3_vision": 47.88,
        "validate_matched": 48.845,
        "validate_blind": 66.025,
        "two_block_mean": 57.435,
    }
    assert validate_reward(figures)["two_block_mean"] == 57.435
    moved = dict(figures, vdb_image_hard_label_accuracy=0.8710)
    with pytest.raises(ValueError, match="validate_matched"):
        validate_reward(moved)


def test_complete_zero_and_negative_skill_are_valid(complete_scoring):
    root, figures = complete_scoring
    assert validate_complete(root, figures)["vdb_hard_label_questions"] == 1205


@pytest.mark.parametrize(
    "failure", ["partial", "nan", "denominator", "coverage", "missing_board", "block", "reward"]
)
def test_incomplete_or_inconsistent_scores_cannot_emit_reward(complete_scoring, failure):
    root, figures = complete_scoring
    if failure == "partial":
        (root / "hidden/di/merged/results.jsonl").write_text("{}\n")
    elif failure == "nan":
        figures["decision_index_0p3_vision"] = float("nan")
    elif failure == "denominator":
        (root / "hidden/vdb/candidate/metrics.json").write_text('{"hard_label_questions":1204}')
    elif failure == "coverage":
        (root / "hidden/di/merged/scores.json").write_text('{"complete":false,"completed":126176}')
    elif failure == "missing_board":
        (root / "hidden/status.json").write_text('{"status":{"di":"ok"}}')
    elif failure == "block":
        figures["validate_blind"] = 1.0
    else:
        figures["two_block_mean"] = 0.0
    with pytest.raises(ValueError):
        validate_complete(root, figures)


def test_default_cli_uses_three_hours_with_one_gpu_per_phase(tmp_path, monkeypatch):
    captured = {}

    def launch(root, config, env, **kwargs):
        captured.update(config)
        return 0

    monkeypatch.setattr(run, "run_harbor", launch)
    assert run.main(["--agent", "nop", "--dry-run"]) == 0
    assert captured["agents"][0]["override_timeout_sec"] == 10800
    assert captured["verifier"]["override_timeout_sec"] == 10800
    assert captured["environment"]["kwargs"]["hours"] == 3
    assert "1 NVIDIA GPU(s)" in captured["extra_instructions"][0]
    task = Task(TASK)
    assert task.config.agent.timeout_sec == 10800
    assert task.config.metadata["default_cell"] == 3
    assert set(task.config.metadata["cells"]) == {"1", "3"}
    for phase in ("environment", "tests"):
        env = environment.JEVEnvironment(
            environment_dir=TASK / phase,
            environment_name="default-test",
            session_id="default-test",
            trial_paths=TrialPaths(tmp_path),
            task_env_config=task.config.environment
            if phase == "environment"
            else task.config.verifier.environment,
        )
        assert env.hours == 3
        count = 1
        assert env.expected_gpus == count
        assert env._effective_cpus == 12 * count
        assert env._effective_memory_mb == 153600 * count


def test_default_new_scoring_selects_three_hour_cell(monkeypatch):
    evaluate = AsyncMock()
    monkeypatch.setattr(regrade, "regrade", evaluate)
    assert regrade.main(["--mode", "new", "--model", "/checkpoint", "--job-name", "new-score"]) == 0
    evaluate.assert_awaited_once_with(Path("/checkpoint"), "new-score", 3, None, None)


@pytest.mark.parametrize("mode", ["research", "new-score"])
def test_new_runs_reject_retired_six_hour_cell_before_launch(mode, monkeypatch):
    monkeypatch.setattr(run, "run_harbor", lambda *a, **kw: pytest.fail("Research launched"))
    evaluate = AsyncMock()
    monkeypatch.setattr(regrade, "regrade", evaluate)
    args = (
        ["--agent", "nop", "--dry-run"]
        if mode == "research"
        else ["regrade", "--mode", "new", "--model", "/checkpoint", "--job-name", "new-score"]
    )
    with pytest.raises(SystemExit) as error:
        run.main([*args, "--hours", "6"])
    assert error.value.code == 2
    evaluate.assert_not_awaited()


def test_recovery_artifacts_use_new_trial_sanitized_staging(tmp_path):
    original = tmp_path / "original"
    model = original / "artifacts/app/output/checkpoints/final"
    model.mkdir(parents=True)
    (model / "model.safetensors").write_bytes(b"checkpoint")
    recovery = original / "regrades/attempt"
    Submission(
        original / "artifacts/app/output",
        "app/output",
        identity_subdir="checkpoints/final",
        inspect=hashes,
        hashes=lambda value: value,
        expected_hashes=hashes(model),
    ).stage(TrialPaths(recovery))

    async def check():
        env = object.__new__(TaskDockerEnvironment)
        env.trial_paths = TrialPaths(recovery)
        env._uploaded = set()
        target = recovery / "verifier-inputs/output"
        target.mkdir(parents=True)
        env._artifact_inputs = {"/app/output": target}
        handler = ArtifactHandler(artifacts=["/app/output"], logger=logging.getLogger("test"))
        await handler.upload_artifacts(
            env,
            recovery / "artifacts",
            source_artifacts_dir="/logs/artifacts",
            target_artifacts_dir="/logs/artifacts",
        )
        assert hashes(target / "checkpoints/final") == hashes(model)
        (model / "model.safetensors").write_bytes(b"modified-after-copy")
        assert (target / "checkpoints/final/model.safetensors").read_bytes() == b"checkpoint"

    asyncio.run(check())
