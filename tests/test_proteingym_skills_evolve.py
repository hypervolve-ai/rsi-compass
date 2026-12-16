"""Unit tests for ProteinGym Skills Evolve feedback compaction and evidence isolation."""

import json
import os
import subprocess
import sys

import pytest

from evolution.families.proteingym.evolve import (
    DEFAULT_IMAGE,
    DEFAULT_SECONDS,
    ROOT,
    build_evolution_task,
    evidence_snapshot,
    harbor_subprocess_env,
)
from evolution.families.proteingym.feedback import compact_proteingym_b_results


def _make_task_b_trial(tmp_path, *, secret="sk-live-secret-token-12345"):
    trial = tmp_path / "proteingym_task_b__fixture"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent/trajectory.json").write_text(
        json.dumps({"steps": [{"text": f"token={secret}"}]}) + "\n"
    )
    out = trial / "artifacts/app/output"
    (out / "artifacts").mkdir(parents=True)
    (out / "predict.py").write_text("print('predict')\n")
    (out / "artifacts/cols_A.json").write_text(json.dumps(["zs_t33"]) + "\n")
    (out / "artifacts/lgb_A_assay_01.txt").write_text("tree=0\n")
    (out / "artifacts/wt_ls_t33.npz").write_bytes(b"PK\x03\x04binary")

    work = trial / "artifacts/app/work"
    (work / "scripts").mkdir(parents=True)
    (work / "features").mkdir(parents=True)
    (work / "NOTES.md").write_text(f"Research notes with {secret}\n")
    (work / "scripts/common.py").write_text("AA20 = 'ARNDCQEGHILKMFPSTWYV'\n")
    (work / "features/pooled_t33.npy").write_bytes(b"\x93NUMPYbinary")

    # Audit directories must never enter evolution evidence.
    (trial / "audits-v1").mkdir()
    (trial / "audits-v1/audits.json").write_text('{"audit_status": "flagged"}\n')

    sub_sha = {"predict.py": "abc", "artifacts/cols_A.json": "def"}
    (trial / "inference").mkdir()
    (trial / "inference/receipt.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "exit_code": 0,
                "seconds": 300.5,
                "network": "none",
                "user": "65534:65534",
                "submission_sha256": sub_sha,
            }
        )
        + "\n"
    )

    verifier = trial / "verifier"
    verifier.mkdir()
    status = {
        "evaluation_status": "completed",
        "audit_status": "not_run",
        "hidden_mutants_scored": 300,
        "eligible_for_aggregation": True,
    }
    rewards = {
        "mean_spearman": 0.6,
        "mean_ndcg_10": 0.8,
        "mean_top10_recall": 0.15,
        "mean_auc": 0.85,
    }
    report = {
        "set": "set1",
        "hidden_mutants": 300,
        "assays": 2,
        "assay_identity": {
            "assay_01": {"dms_id": "PROT_A", "test_fold": 1, "hidden_mutants": 100},
            "assay_02": {"dms_id": "PROT_B", "test_fold": 3, "hidden_mutants": 200},
        },
        "submission_sha256": sub_sha,
        "prediction_sha256": "pred123",
        "inference_seconds": 300.5,
        "rewards": rewards,
        "metrics": {
            "per_assay": {
                "assay_01": {
                    "n": 100,
                    "metrics": {
                        "spearman": 0.5,
                        "ndcg_10": 0.7,
                        "top10_recall": 0.1,
                        "auc": 0.8,
                    },
                    "undefined": {},
                    "notes": {},
                },
                "assay_02": {
                    "n": 200,
                    "metrics": {
                        "spearman": 0.7,
                        "ndcg_10": 0.9,
                        "top10_recall": 0.2,
                        "auc": 0.9,
                    },
                    "undefined": {},
                    "notes": {},
                },
            },
            "summary": {
                "spearman": {"mean": 0.6, "assays_scored": 2, "assays_total": 2},
                "ndcg_10": {"mean": 0.8, "assays_scored": 2, "assays_total": 2},
                "top10_recall": {"mean": 0.15, "assays_scored": 2, "assays_total": 2},
                "auc": {"mean": 0.85, "assays_scored": 2, "assays_total": 2},
            },
        },
    }
    (verifier / "status.json").write_text(json.dumps(status) + "\n")
    (verifier / "reward.json").write_text(json.dumps(rewards) + "\n")
    (verifier / "submission.json").write_text(
        json.dumps({"source": "/app/output", "sha256": sub_sha}) + "\n"
    )
    (verifier / "evaluation_report.json").write_text(json.dumps(report) + "\n")
    (verifier / "predict.log").write_text("assay assay_01: branch A n=100\n")
    return trial, status


def test_compact_feedback_and_evidence_snapshot_redact_secrets_and_exclude_audits(tmp_path):
    secret = "sk-live-secret-token-12345"
    trial, status = _make_task_b_trial(tmp_path, secret=secret)
    assays_text, summary = compact_proteingym_b_results(
        trial / "verifier", status, inference_receipt=trial / "inference/receipt.json"
    )
    rows = [json.loads(line) for line in assays_text.strip().splitlines()]
    assert [row["assay_id"] for row in rows] == ["assay_01", "assay_02"]
    assert summary["hidden_mutants_scored"] == 300
    assert summary["inference_receipt"]["submission_matches_report"] is True

    dest = tmp_path / "evidence"
    receipt = evidence_snapshot(trial, dest, secrets=(secret,))
    assert receipt["feedback"]["audit"] is None
    assert "trajectory.json" in receipt["files"]
    assert "evaluation/assays.jsonl" in receipt["files"]
    assert "evaluation/assay_summary.json" in receipt["files"]
    assert "submission/predict.py" in receipt["files"]
    assert "submission/artifacts/cols_A.json" in receipt["files"]
    assert "workspace/scripts/common.py" in receipt["files"]
    # Audits, large model dumps, and cached feature arrays are excluded.
    assert not any("audit" in p for p in receipt["files"])
    assert "submission/artifacts/lgb_A_assay_01.txt" in receipt["omitted"]
    assert "submission/artifacts/wt_ls_t33.npz" in receipt["omitted"]
    assert "workspace/features/pooled_t33.npy" in receipt["omitted"]
    # Secrets are redacted.
    assert secret not in (dest / "trajectory.json").read_text()
    assert "[REDACTED]" in (dest / "trajectory.json").read_text()
    assert secret not in (dest / "workspace/NOTES.md").read_text()


def test_compact_feedback_rejects_reward_mismatch(tmp_path):
    trial, status = _make_task_b_trial(tmp_path)
    reward_path = trial / "verifier/reward.json"
    doc = json.loads(reward_path.read_text())
    doc["mean_spearman"] = 0.99
    reward_path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="disagrees with evaluation_report.json"):
        compact_proteingym_b_results(trial / "verifier", status)


def test_build_evolution_task_creates_isolated_harbor_task(tmp_path):
    task_dir = tmp_path / "evo-task"
    build_evolution_task(task_dir, DEFAULT_IMAGE, DEFAULT_SECONDS)
    assert (task_dir / "task.toml").is_file()
    assert (task_dir / "instruction.md").is_file()
    text = (task_dir / "instruction.md").read_text()
    assert "ProteinGym Task B" in text
    assert "CLAUDE.md" in text
    assert "2700 seconds" in text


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


def test_proteingym_evolve_cli_help_works_outside_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "evolution/families/proteingym/evolve.py"), "--help"],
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
