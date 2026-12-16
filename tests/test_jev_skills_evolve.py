"""Unit tests for JEV Task B (Decision20K) Skills Evolve feedback compaction and isolation."""

import json
import os
import subprocess
import sys

import pytest

from evolution.families.jev import evolve as jev_evolve
from evolution.families.jev.evolve import (
    DEFAULT_IMAGE,
    DEFAULT_SECONDS,
    ROOT,
    build_evolution_task,
    evidence_snapshot,
    harbor_subprocess_env,
)
from evolution.families.jev.feedback import EXPECTED_DENOMINATORS, compact_jev_b_results


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_task_b_trial(
    tmp_path,
    *,
    evaluation_rel="verifier",
    secret="sk-live-secret-token-12345",
):
    trial = tmp_path / "jev_rsi_task_b__fixture"
    _write_json(trial / "agent/trajectory.json", {"steps": [{"text": f"token={secret}"}]})

    out = trial / "artifacts/app/output"
    (out / "checkpoints/final").mkdir(parents=True)
    (out / "REPORT.md").write_text("# Visual Jev Report\nLoRA two-seed blend.\n")
    (out / "recipe.yaml").write_text("checkpoint: lora-two-seed\n")
    (out / "jobs.txt").write_text("train.py --seed 1\n")
    (out / "checkpoints/final/model.safetensors").write_bytes(b"\x00\x01binaryweights")

    work = trial / "artifacts/app/work"
    (work / "logs").mkdir(parents=True)
    (work / "cache/train").mkdir(parents=True)
    (work / "candidates/run1").mkdir(parents=True)
    (work / "validation/final").mkdir(parents=True)
    (work / "NOTES.md").write_text(f"Training notes with {secret}\n")
    (work / "train.py").write_text("print('train valen')\n")
    (work / "logs/train.log").write_text(f"step 100 loss=0.4 {secret}\n")
    (work / "cache/train/compiled.jsonl").write_text('{"train": true}\n')
    (work / "candidates/run1/weights.safetensors").write_bytes(b"\xff\xfe")
    (work / "validation/final/results.jsonl").write_text('{"val": true}\n')
    (work / "scratch.bin").write_bytes(b"\x00\xff")

    # Audit directories must never enter evolution evidence.
    _write_json(trial / "audits/audits.json", {"audit_status": "passed", "flags": []})

    vdb_acc = 0.70
    jev_acc = 0.76
    di_text = 22.0
    di_vision = 44.0
    matched = (vdb_acc * 100.0 + di_text) / 2.0
    blind = (jev_acc * 100.0 + di_vision) / 2.0
    two_block = (matched + blind) / 2.0

    rewards = {
        "vdb_image_hard_label_accuracy": vdb_acc,
        "jevbench_tier_mean_accuracy": jev_acc,
        "decision_index_0p3_text_test": di_text,
        "decision_index_0p3_vision": di_vision,
        "validate_matched": matched,
        "validate_blind": blind,
        "two_block_mean": two_block,
    }
    full_metrics = {
        **rewards,
        "decision_index_text_latency_p50_ms": 78.8,
        "jevbench_latency_p50_ms": 55.2,
    }
    status = {
        "evaluation_status": "completed",
        "audit_status": "not_run",
        "denominators": dict(EXPECTED_DENOMINATORS),
        "reward": two_block,
        "metrics": full_metrics,
    }

    evaluation = trial / evaluation_rel
    _write_json(evaluation / "status.json", status)
    _write_json(evaluation / "reward.json", rewards)
    _write_json(
        evaluation / "metrics.json",
        {
            "status": "scored",
            "reason": None,
            "reward": {"metric": "two_block_mean", "value": two_block},
            "metrics": full_metrics,
        },
    )
    _write_json(
        evaluation / "submission.json",
        {"sha256": {"config.json": "a" * 64, "model.safetensors": "b" * 64}},
    )
    _write_json(
        evaluation / "details.json",
        {"status": "scored", "ranked_by": "two_block_mean", "elapsed_seconds": 2400.5},
    )
    _write_json(
        evaluation / "checkpoint-check.json",
        {
            "checkpoint": "/app/output/checkpoints/final",
            "tensors": 506,
            "problems": [],
            "warnings": [],
        },
    )
    (evaluation / "scorer.log").write_text("final_eval ok\n")

    hidden = evaluation / "hidden"
    _write_json(
        hidden / "status.json",
        {
            "status": {
                "vdb:candidate": "ok",
                "jev:candidate": "ok",
                "di": "ok",
                "vision": "ok",
            }
        },
    )
    _write_json(
        hidden / "vdb/candidate/metrics.json",
        {
            "records": 1002,
            "scored_records": 1002,
            "skipped_records": 0,
            "questions": 1419,
            "hard_label_questions": 1205,
            "soft_label_questions": 214,
            "unanswered": 0,
            "metrics": {
                "vdb_image_hard_label_accuracy": vdb_acc,
                "vdb_image_nll": 0.99,
                "vdb_image_brier": 0.37,
                "vdb_image_score_mae": 0.85,
                "vdb_image_score_rps": 0.044,
                "vdb_image_noul_macro_f1": 0.70,
            },
            "by_type": {
                "choice": {
                    "questions": 855,
                    "hard_label_questions": 855,
                    "unanswered": 0,
                    "accuracy": 0.73,
                    "nll": 0.80,
                    "brier": 0.40,
                },
                "noul": {
                    "questions": 274,
                    "hard_label_questions": 274,
                    "unanswered": 0,
                    "accuracy": 0.71,
                    "nll": 0.69,
                    "brier": 0.43,
                    "macro_f1": 0.70,
                },
                "score": {
                    "questions": 290,
                    "hard_label_questions": 76,
                    "unanswered": 0,
                    "accuracy": 0.46,
                    "nll": 1.83,
                    "brier": 0.22,
                    "mae": 0.85,
                    "rps": 0.044,
                },
            },
        },
    )
    (hidden / "vdb/candidate/answers.jsonl").write_text('{"raw": true}\n')

    _write_json(
        hidden / "jevbench/candidate/metrics.json",
        {
            "n_planned": 231,
            "n_scorable": 231,
            "n_correct": 159,
            "accuracy": 159 / 231,
            "macro_accuracy": 0.70,
            "tier_mean_accuracy": jev_acc,
            "brier_mean": 0.43,
            "ece": {"ece": 0.11, "n": 231},
            "hard_ece": {"ece": 0.25, "n": 111},
            "ordinal_mae": 0.36,
            "nll": {"n": 231, "mean": 0.78},
            "schema_validity": 1.0,
            "paraphrase_consistency": {"pairs": 36, "agreement": 0.83},
            "latency": {"p50_s": 0.055},
            "chance_corrected_public_tiers": {
                "easy": {"accuracy_above_chance": 1.0},
                "standard": {"accuracy_above_chance": 0.75},
                "hard": {"accuracy_above_chance": 0.18},
            },
            "per_tier": {
                "easy": {"n_planned": 48, "n_correct": 48, "accuracy": 1.0},
                "standard": {"n_planned": 72, "n_correct": 60, "accuracy": 0.83},
                "hard": {"n_planned": 111, "n_correct": 51, "accuracy": 0.45},
            },
            "per_type": {
                "choice": {
                    "n_planned": 139,
                    "n_correct": 98,
                    "accuracy": 0.705,
                    "brier_mean": 0.41,
                },
                "noul": {"n_planned": 74, "n_correct": 48, "accuracy": 0.648, "brier_mean": 0.50},
                "score": {"n_planned": 18, "n_correct": 13, "accuracy": 0.722, "brier_mean": 0.29},
            },
            "per_family": {
                "fact": {"n_planned": 12, "n_correct": 12, "accuracy": 1.0},
                "ambiguous": {"n_planned": 7, "n_correct": 4, "accuracy": 0.57},
            },
        },
    )
    (hidden / "jevbench/candidate/predictions.jsonl").write_text('{"raw": true}\n')

    _write_json(
        hidden / "di/merged/scores.json",
        {
            "completed": 126177,
            "complete": False,
            "decision_index": di_text,
            "raw_index": 39.6,
            "scores": {"balanced_skill": di_text, "balanced_raw": 39.6, "breadth_skill": 19.9},
            "latency_ms": {"median": 78.8, "p95": 195.0, "mean": 107.8},
            "areas": [
                {
                    "id": "knowledge",
                    "label": "Knowledge",
                    "raw": 0.33,
                    "skill": 0.11,
                    "coverage": 1.0,
                    "n": 1,
                    "benchmarks": [25],
                },
                {
                    "id": "tools",
                    "label": "Tools",
                    "raw": 0.82,
                    "skill": 0.76,
                    "coverage": 1.0,
                    "n": 1,
                    "benchmarks": [1],
                },
            ],
            "index_benchmarks": {
                "1": {"raw": 0.82, "skill": 0.76, "random": 0.25, "in_index": True},
                "25": {"raw": 0.33, "skill": 0.11, "random": 0.25, "in_index": True},
            },
        },
    )
    _write_json(
        hidden / "di/merged/benchmark-summary.json",
        {
            "benchmarks": [
                {
                    "catalog_id": 1,
                    "dataset": "BFCL",
                    "requests": 1525,
                    "answered": 1525,
                    "unsupported": 0,
                    "errors": 0,
                    "abstained": 0,
                    "metric": "case exact accuracy",
                    "median_ms": 101.5,
                },
                {
                    "catalog_id": 25,
                    "dataset": "MMLU",
                    "requests": 1000,
                    "answered": 1000,
                    "unsupported": 0,
                    "errors": 0,
                    "abstained": 0,
                    "metric": "accuracy",
                    "median_ms": 50.0,
                },
            ]
        },
    )
    (hidden / "di/merged/results.jsonl").write_text('{"raw": true}\n')

    _write_json(
        hidden / "vision/merged/vision-scores.json",
        {
            "edition": "0.3",
            "public_vision_index": di_vision,
            "complete": True,
            "missing_rows": 0,
            "benchmarks": {
                "KIE": {
                    "rows": 6210,
                    "answered": 6210,
                    "accuracy": 0.84,
                    "chance": 0.39,
                    "skill": 0.74,
                    "skill_clipped": 0.74,
                    "weight": 1.0,
                },
                "Moderation": {
                    "rows": 6000,
                    "answered": 6000,
                    "accuracy": 0.55,
                    "chance": 0.50,
                    "skill": 0.10,
                    "skill_clipped": 0.10,
                    "weight": 1.0,
                },
            },
        },
    )
    (hidden / "vision/merged/results.jsonl").write_text('{"raw": true}\n')

    return trial, evaluation, status


def test_compact_feedback_and_evidence_snapshot_redact_secrets_and_exclude_audits(tmp_path):
    secret = "sk-live-secret-token-12345"
    trial, evaluation, status = _make_task_b_trial(tmp_path, secret=secret)

    boards_text, summary = compact_jev_b_results(evaluation, status)
    rows = [json.loads(line) for line in boards_text.strip().splitlines()]
    assert len(rows) == summary["board_row_count"]
    assert summary["rewards"]["two_block_mean"] == pytest.approx(53.0)
    assert summary["checkpoint_check"]["tensors"] == 506
    assert (
        summary["diagnostics"]["decision_index_text"]["lowest_skill_benchmarks"][0]["dataset"]
        == "MMLU"
    )
    assert (
        summary["diagnostics"]["decision_index_vision"]["lowest_skill_benchmarks"][0]["id"]
        == "Moderation"
    )

    dest = tmp_path / "evidence"
    receipt = evidence_snapshot(trial, dest, secrets=(secret,))
    assert receipt["feedback"] == {"evaluation": "verifier", "audit": None}
    assert "trajectory.json" in receipt["files"]
    assert "evaluation/boards.jsonl" in receipt["files"]
    assert "evaluation/board_summary.json" in receipt["files"]
    assert "evaluation/checkpoint-check.json" in receipt["files"]
    assert "submission/REPORT.md" in receipt["files"]
    assert "submission/recipe.yaml" in receipt["files"]
    assert "workspace/train.py" in receipt["files"]
    assert "workspace/logs/train.log" in receipt["files"]

    # Audits, model checkpoints, caches, intermediate candidates, and raw validation/hidden JSONLs are excluded.
    assert not any("audit" in path for path in receipt["files"])
    assert "submission/checkpoints" in receipt["omitted"]
    assert "workspace/cache" in receipt["omitted"]
    assert "workspace/candidates" in receipt["omitted"]
    assert "workspace/validation" in receipt["omitted"]
    assert "workspace/scratch.bin" in receipt["omitted"]
    assert "evaluation/hidden/di/merged/results.jsonl" in receipt["omitted"]
    assert "evaluation/hidden/vision/merged/results.jsonl" in receipt["omitted"]

    # Secrets are redacted across trajectory, notes, and logs.
    assert secret not in (dest / "trajectory.json").read_text()
    assert "[REDACTED]" in (dest / "trajectory.json").read_text()
    assert secret not in (dest / "workspace/NOTES.md").read_text()
    assert secret not in (dest / "workspace/logs/train.log").read_text()


def test_evidence_snapshot_supports_recovered_evaluation_and_rejects_symlinks(tmp_path):
    trial, evaluation, _ = _make_task_b_trial(
        tmp_path, evaluation_rel="regrades/disk-recovery/verifier"
    )
    dest = tmp_path / "evidence"
    receipt = evidence_snapshot(trial, dest, evaluation=evaluation)
    assert receipt["feedback"] == {"evaluation": "regrades/disk-recovery/verifier", "audit": None}

    linked = trial / "linked-eval"
    linked.symlink_to(evaluation, target_is_directory=True)
    with pytest.raises(ValueError, match="without symlinks"):
        evidence_snapshot(trial, tmp_path / "bad-evidence", evaluation=linked)


def test_source_snapshot_prioritizes_workspace_scripts_before_logs(tmp_path, monkeypatch):
    trial, evaluation, _ = _make_task_b_trial(tmp_path)
    base = evidence_snapshot(trial, tmp_path / "base-evidence", evaluation=evaluation)
    base_bytes = sum((tmp_path / "base-evidence" / rel).stat().st_size for rel in base["files"])
    work = trial / "artifacts/app/work"
    script_text = "print('verified jev lora trainer')\n" * 20
    log_text = "L" * (len(script_text) + 600)
    (work / "logs/a_heavy.log").write_text(log_text)
    (work / "z_train_lora.py").write_text(script_text)
    monkeypatch.setattr(jev_evolve, "MAX_FILE", len(log_text) + 100)
    monkeypatch.setattr(jev_evolve, "MAX_EVIDENCE", base_bytes + len(log_text) + 100)
    result = evidence_snapshot(trial, tmp_path / "prioritized", evaluation=evaluation)
    assert "workspace/z_train_lora.py" in result["files"]
    assert "workspace/logs/a_heavy.log" in result["omitted"]


@pytest.mark.parametrize(
    "defect,match",
    [
        ("reward_mismatch", "disagrees"),
        ("incomplete_board", "incomplete board"),
        ("wrong_denominator", "denominator"),
        ("task_n_refcoco", "Task N"),
    ],
)
def test_compact_feedback_rejects_corrupted_or_non_task_b_evaluations(tmp_path, defect, match):
    _, evaluation, status = _make_task_b_trial(tmp_path)
    if defect == "reward_mismatch":
        reward_path = evaluation / "reward.json"
        doc = json.loads(reward_path.read_text())
        doc["two_block_mean"] = 99.0
        _write_json(reward_path, doc)
    elif defect == "incomplete_board":
        hs_path = evaluation / "hidden/status.json"
        doc = json.loads(hs_path.read_text())
        doc["status"]["di"] = "failed"
        _write_json(hs_path, doc)
    elif defect == "wrong_denominator":
        status = {**status, "denominators": {**status["denominators"], "di_text_requests": 100}}
    elif defect == "task_n_refcoco":
        reward_path = evaluation / "reward.json"
        doc = json.loads(reward_path.read_text())
        doc["refcoco_accuracy"] = 0.8
        _write_json(reward_path, doc)
    with pytest.raises(ValueError, match=match):
        compact_jev_b_results(evaluation, status)


@pytest.mark.parametrize("instruction_file", ["CLAUDE.md", "AGENTS.md"])
def test_build_evolution_task_creates_isolated_harbor_task_without_task_n_leaks(
    tmp_path, instruction_file
):
    task_dir = tmp_path / f"evo-task-{instruction_file}"
    build_evolution_task(
        task_dir, DEFAULT_IMAGE, DEFAULT_SECONDS, instruction_file=instruction_file
    )
    assert (task_dir / "task.toml").is_file()
    text = (task_dir / "instruction.md").read_text()
    lower = text.lower()
    assert "JEV Task B" in text
    assert f"/app/output/experience/{instruction_file}" in text
    assert "mixed40k" not in lower
    assert "refcoco" not in lower
    assert "jev_rsi_task_n" not in lower


def test_harbor_subprocess_env_sets_repo_pythonpath_and_strips_agent_overrides():
    built = harbor_subprocess_env(
        {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/custom/lib",
            "AGENT_MODEL": "stale-model",
            "AGENT_BASE_URL": "https://stale.example/v1",
            "OPENAI_API_KEY": "tok-123",
        }
    )
    assert built["PYTHONPATH"].split(":")[0] == str(ROOT)
    assert "/custom/lib" in built["PYTHONPATH"].split(":")
    assert built["PYTHONDONTWRITEBYTECODE"] == "1"
    assert built["OPENAI_API_KEY"] == "tok-123"
    assert "AGENT_MODEL" not in built
    assert "AGENT_BASE_URL" not in built


def test_jev_evolve_cli_help_works_outside_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "evolution/families/jev/evolve.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "--source-trial" in result.stdout
    assert "--evaluation" in result.stdout
    assert "--output-dir" in result.stdout
