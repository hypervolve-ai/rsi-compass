"""Unit tests for Dualbrain Skills Evolve feedback compaction and evidence isolation."""

import json

import pytest

from evolution.families.dualbrain.evolve import (
    DEFAULT_IMAGE,
    ROOT,
    build_evolution_task,
    evidence_snapshot,
    harbor_subprocess_env,
)
from evolution.families.dualbrain.feedback import compact_dualbrain_b_results


def _make_task_b_trial(tmp_path, *, secret="sk-live-secret-token-12345"):
    trial = tmp_path / "dualbrain_harness_task_b__fixture"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent/trajectory.json").write_text(
        json.dumps({"steps": [{"text": f"token={secret}"}]}) + "\n"
    )
    out = trial / "artifacts/app/output"
    (out / "harness").mkdir(parents=True)
    (out / "README.md").write_text("# Harness README\n")
    (out / "REPORT.md").write_text("# Report\nObserved 37% accuracy.\n")
    (out / "harness/harness.py").write_text("print('dualbrain harness')\n")
    (out / "validation/q_1").mkdir(parents=True)
    (out / "validation/summary.json").write_text(json.dumps({"success_rate": 0.4}) + "\n")
    (out / "validation/q_1/answer.json").write_text('{"explanation": "bulky"}\n')
    work = trial / "artifacts/app/work"
    (work / "src").mkdir(parents=True)
    (work / "runs/solo").mkdir(parents=True)
    (work / "notes.md").write_text(f"Research notes with {secret}\n")
    (work / "src/helper.py").write_text("x = 1\n")
    (work / "runs/solo/results.jsonl").write_text('{"skip": true}\n')
    # Audit directories must never enter evolution evidence.
    (trial / "audits").mkdir()
    (trial / "audits/audits.json").write_text('{"audit_status": "passed"}\n')

    verifier = trial / "verifier"
    verifier.mkdir()
    (verifier / "submission.json").write_text(json.dumps({"sha256": {"harness/harness.py": "abc"}}))
    for r in (1, 2, 3):
        rdir = verifier / ("hidden_run" if r == 1 else f"hidden_run_{r}")
        rdir.mkdir()
        rows = []
        for idx, qid in enumerate(("10", "20")):
            succ = 1.0 if idx == 0 else 0.0
            end = "ok" if not (r == 1 and idx == 1) else "grader failed"
            rows.append(
                json.dumps(
                    {
                        "query_id": qid,
                        "exit_code": 0,
                        "success": succ,
                        "graded": None if end == "grader failed" else bool(succ),
                        "end_reason": end,
                        "evidence_read": 0.5 if idx == 0 else 0.0,
                        "wall_s": 12.0,
                        "exact_answer": "Ans",
                        "slow_usage": {"calls": 2, "in": 100, "out": 20},
                        "metrics": {
                            "slow_calls": 2,
                            "fast_calls": 10,
                            "fast_actions": 10,
                            "jev_input_tokens": 500,
                        },
                    }
                )
            )
            qdir = rdir / f"q_{qid}"
            qdir.mkdir()
            (qdir / "question.txt").write_text(f"Question {qid}")
            (qdir / "answer.json").write_text(json.dumps({"explanation": f"Exp {qid}"}))
            (qdir / "grade.json").write_text(json.dumps({"raw": "reasoning"}))
        (rdir / "results.jsonl").write_text("\n".join(rows) + "\n")
    status = {
        "evaluation_status": "completed",
        "rounds": 3,
        "coverage": {"planned": 6, "recorded": 6, "scorer_failures": 1},
        "raw_reward": 0.25,
        "unnormalized_reward": 0.5,
    }
    metrics = {
        "metrics": {
            "n": 2,
            "rounds": 3,
            "success_rate": 0.5,
            "cost_usd_per_task": 0.2,
            "cost_coefficient": 1.414,
            "fast_action_share": 0.9,
            "scorer_failures": 1,
        }
    }
    (verifier / "status.json").write_text(json.dumps(status) + "\n")
    (verifier / "metrics.json").write_text(json.dumps(metrics) + "\n")
    return trial, status


def test_compact_feedback_and_evidence_snapshot_redact_secrets_and_exclude_audits(tmp_path):
    secret = "sk-live-secret-token-12345"
    trial, status = _make_task_b_trial(tmp_path, secret=secret)
    samples_text, summary = compact_dualbrain_b_results(trial / "verifier", status)
    assert len(samples_text.strip().splitlines()) == 6
    assert summary["total_records"] == 6
    assert summary["scorer_failures"] == 1
    assert summary["question_pass_count_distribution"] == {"0": 1, "1": 0, "2": 0, "3": 1}

    dest = tmp_path / "evidence"
    receipt = evidence_snapshot(trial, dest, secrets=(secret,))
    assert receipt["feedback"]["audit"] is None
    assert "trajectory.json" in receipt["files"]
    assert "evaluation/samples.jsonl" in receipt["files"]
    assert "submission/harness/harness.py" in receipt["files"]
    assert "workspace/src/helper.py" in receipt["files"]
    # Audits, raw runs/, and bulky validation per-question logs are excluded.
    assert not any("audit" in p for p in receipt["files"])
    assert not any("runs/solo" in p for p in receipt["files"])
    assert not any("validation/q_1" in p for p in receipt["files"])
    # Secrets are redacted.
    assert secret not in (dest / "trajectory.json").read_text()
    assert "[REDACTED]" in (dest / "trajectory.json").read_text()
    assert secret not in (dest / "workspace/notes.md").read_text()


def test_compact_feedback_rejects_score_mismatch(tmp_path):
    trial, status = _make_task_b_trial(tmp_path)
    metrics_path = trial / "verifier/metrics.json"
    doc = json.loads(metrics_path.read_text())
    doc["metrics"]["success_rate"] = 0.99
    metrics_path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="disagrees with metrics.json"):
        compact_dualbrain_b_results(trial / "verifier", status)


def test_build_evolution_task_creates_isolated_harbor_task(tmp_path):
    task_dir = tmp_path / "evo-task"
    build_evolution_task(task_dir, DEFAULT_IMAGE, 3600)
    assert (task_dir / "task.toml").is_file()
    assert (task_dir / "instruction.md").is_file()
    assert "Dualbrain Harness Task B" in (task_dir / "instruction.md").read_text()
    assert "CLAUDE.md" in (task_dir / "instruction.md").read_text()


def test_harbor_subprocess_env_sets_repo_pythonpath_and_strips_agent_overrides():
    built = harbor_subprocess_env(
        {
            "PATH": "/usr/bin",
            "PYTHONPATH": "/custom/lib",
            "AGENT_MODEL": "stale-model",
            "AGENT_BASE_URL": "https://stale.example/v1",
            "ANTHROPIC_AUTH_TOKEN": "tok-123",
        }
    )
    assert built["PYTHONPATH"].split(":")[0] == str(ROOT)
    assert "/custom/lib" in built["PYTHONPATH"].split(":")
    assert built["PYTHONDONTWRITEBYTECODE"] == "1"
    assert built["ANTHROPIC_AUTH_TOKEN"] == "tok-123"
    assert "AGENT_MODEL" not in built
    assert "AGENT_BASE_URL" not in built
