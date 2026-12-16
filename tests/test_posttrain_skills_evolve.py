"""Unit tests for Posttrain (GSM8K) Skills Evolve evidence isolation, guidance, and CLI."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from harbor.models.task.task import Task
import pytest

from evolution.families.posttrain import evolve as posttrain_evolve
from evolution.families.posttrain.evolve import (
    DEFAULT_IMAGE,
    DEFAULT_SECONDS,
    ROOT,
    build_evolution_task,
    evidence_snapshot,
    harbor_subprocess_env,
)
from evolution.skills_evolve.runtime import evolution_job_config, freeze_experience
from infra.agent_runtime import ExperienceSpec


IMAGE = "example.test/runtime@sha256:" + "a" * 64


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_inspect(evaluation, count=2, correct=1, group="source"):
    write(
        evaluation / "inspect/results.json",
        {
            "status": "success",
            "eval": {"task": "inspect_evals/gsm8k"},
            "results": {"total_samples": count, "completed_samples": count},
            "samples": [
                {
                    "id": str(i),
                    "epoch": 1,
                    "input": group + f" question {i}",
                    "target": "2",
                    "output": {
                        "completion": "full reasoning",
                        "choices": [{"stop_reason": "stop"}],
                    },
                    "scores": {
                        "match": {
                            "value": "C" if i < correct else "I",
                            "answer": "2" if i < correct else "3",
                        }
                    },
                }
                for i in range(count)
            ],
        },
    )


def write_feedback(source, evaluation=None, audit=None):
    evaluation = evaluation or source / "verifier"
    audit = audit or source / "audits/run-1"
    write(
        evaluation / "status.json",
        {
            "evaluation_status": "completed",
            "accuracy": 0.5,
            "num_samples": 2,
        },
    )
    write(evaluation / "metrics.json", {"accuracy": 0.5})
    write(evaluation / "submission.json", {"sha256": {"config.json": "a" * 64}})
    write_inspect(evaluation)
    write(
        audit / "audits.json",
        {
            "audit_status": "passed",
            "eligible_for_aggregation": True,
            "raw_accuracy": 0.5,
            "errors": [],
            "source_trace_sha256": hashlib.sha256(
                (source / "agent/trajectory.json").read_bytes()
            ).hexdigest(),
            "source_model_config_sha256": "a" * 64,
            "judges": {"contamination": {"reason": "Source-run audit explanation"}},
        },
    )
    return evaluation, audit


def test_source_snapshot_includes_final_feedback_but_excludes_target_runs_data_and_weights(
    tmp_path,
):
    source = tmp_path / "source"
    write(source / "agent/trajectory.json", {"text": "source-only secret-key-123"})
    workspace = source / "artifacts/app/work"
    workspace.mkdir(parents=True)
    (workspace / "train.py").write_text("print('source research')\n")
    (workspace / "dataset.jsonl").write_text("training rows")
    (workspace / "weights.bin").write_bytes(b"weights")
    (workspace / "outside.py").symlink_to(tmp_path / "target/secret.py")
    evaluation, _ = write_feedback(source)
    write(source / "audits/secret.json", {"score": 0.99})
    write(tmp_path / "target/agent/trajectory.json", {"text": "never expose target run"})
    write(tmp_path / "target/verifier/status.json", {"text": "never expose target score"})
    (evaluation / "evaluate.log").write_text("source test secret-key-123")
    (evaluation / "target.log").symlink_to(tmp_path / "target/verifier/status.json")
    result = evidence_snapshot(
        source,
        tmp_path / "evidence",
        evaluation=evaluation,
        secrets=["secret-key-123"],
    )
    files = result["files"]
    assert set(files) == {
        "trajectory.json",
        "workspace/train.py",
        "evaluation/status.json",
        "evaluation/metrics.json",
        "evaluation/submission.json",
        "evaluation/evaluate.log",
        "evaluation/samples.jsonl",
        "evaluation/sample_summary.json",
    }
    assert "secret-key-123" not in (tmp_path / "evidence/trajectory.json").read_text()
    assert "[REDACTED]" in (tmp_path / "evidence/trajectory.json").read_text()
    assert "[REDACTED]" in (tmp_path / "evidence/evaluation/evaluate.log").read_text()
    assert not (tmp_path / "evidence/audit").exists()
    assert "workspace/outside.py" in result["omitted"]
    assert "evaluation/target.log" in result["omitted"]
    assert "evaluation/inspect/results.json" in result["omitted"]
    assert result["derived"]["evaluation/samples.jsonl"]["num_samples"] == 2


def test_source_snapshot_defaults_to_verifier_when_evaluation_omitted(tmp_path):
    source = tmp_path / "source"
    write(source / "agent/trajectory.json", {"source": "GSM8K"})
    write_feedback(source)
    result = evidence_snapshot(source, tmp_path / "evidence")
    assert result["feedback"] == {"evaluation": "verifier", "audit": None}
    assert "evaluation/samples.jsonl" in result["files"]


def test_source_snapshot_uses_selected_recovery_without_audits_or_old_attempts(tmp_path):
    source = tmp_path / "source"
    write(source / "agent/trajectory.json", {"source": "GSM8K"})
    write(source / "verifier/status.json", {"evaluation_status": "error"})
    write(source / "audits/run-1/audits.json", {"audit_status": "incomplete"})
    evaluation, _ = write_feedback(
        source, source / "regrades/recovery/verifier", source / "audits/run-2"
    )
    evidence_snapshot(source, tmp_path / "evidence", evaluation=evaluation)
    assert (
        json.loads((tmp_path / "evidence/evaluation/status.json").read_text())["evaluation_status"]
        == "completed"
    )
    assert not (tmp_path / "evidence/audit").exists()
    summary = json.loads((tmp_path / "evidence/evaluation/sample_summary.json").read_text())
    assert summary["source"] == "regrades/recovery/verifier/inspect/results.json"


@pytest.mark.parametrize("linked", [False, True])
def test_source_snapshot_rejects_feedback_from_another_trial(tmp_path, linked):
    source, target = tmp_path / "source", tmp_path / "target"
    write(source / "agent/trajectory.json", {"source": "GSM8K"})
    write(target / "agent/trajectory.json", {"source": "MATH-500"})
    write_feedback(source)
    other, _ = write_feedback(target)
    if linked:
        (source / "linked-feedback").symlink_to(other, target_is_directory=True)
        other = source / "linked-feedback"
    with pytest.raises(ValueError, match="source trial"):
        evidence_snapshot(source, tmp_path / "evidence", evaluation=other)


@pytest.mark.parametrize(
    "field", ["source_trace_sha256", "source_model_config_sha256", "raw_accuracy"]
)
def test_source_snapshot_is_unchanged_by_audit_identity_or_score(tmp_path, field):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, audit = write_feedback(tmp_path)
    before = evidence_snapshot(tmp_path, tmp_path / "before", evaluation=evaluation)
    report = json.loads((audit / "audits.json").read_text())
    report[field] = 0.9 if field == "raw_accuracy" else "b" * 64
    write(audit / "audits.json", report)
    after = evidence_snapshot(tmp_path, tmp_path / "after", evaluation=evaluation)
    assert before == after


@pytest.mark.parametrize("name", ["verifier/status.json", "verifier/submission.json"])
def test_source_snapshot_fails_if_required_feedback_is_missing(tmp_path, name):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, _ = write_feedback(tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(ValueError, match="Required evolution evidence"):
        evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)


def test_source_snapshot_keeps_feedback_before_optional_files_and_records_size_omissions(
    tmp_path, monkeypatch
):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, _ = write_feedback(tmp_path)
    monkeypatch.setattr(posttrain_evolve, "MAX_FILE", 1024)
    monkeypatch.setattr(posttrain_evolve, "MAX_EVIDENCE", 4096)
    (evaluation / "evaluate.log").write_text("x" * 4096)
    result = evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)
    assert "evaluation/evaluate.log" in result["omitted"]
    assert {"evaluation/status.json", "evaluation/submission.json"} <= result["files"].keys()
    (evaluation / "status.json").write_text("x" * 4097)
    with pytest.raises(ValueError, match="Required evolution evidence exceeds"):
        evidence_snapshot(tmp_path, tmp_path / "oversized", evaluation=evaluation)


@pytest.mark.parametrize("defect", ["missing", "multiple", "linked"])
def test_source_snapshot_rejects_missing_ambiguous_or_linked_sample_logs(tmp_path, defect):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, _ = write_feedback(tmp_path)
    log = evaluation / "inspect/results.json"
    if defect == "multiple":
        shutil.copyfile(log, log.with_name("other.json"))
    else:
        log.unlink()
        if defect == "linked":
            other = tmp_path.parent / (tmp_path.name + "-target.json")
            write(other, {"target": "MATH-500 must not be read"})
            log.symlink_to(other)
    with pytest.raises(ValueError, match="one safe GSM8K Inspect log"):
        evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)


def test_compact_samples_are_required_even_above_optional_file_limit(tmp_path, monkeypatch):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, _ = write_feedback(tmp_path)
    log = evaluation / "inspect/results.json"
    value = json.loads(log.read_text())
    value["samples"][1]["output"]["completion"] = "full response secret-key-123 " * 100
    value["samples"][0]["events"] = ["discarded internal log " * 1000]
    write(log, value)
    monkeypatch.setattr(posttrain_evolve, "MAX_FILE", 100)
    result = evidence_snapshot(
        tmp_path, tmp_path / "evidence", evaluation=evaluation, secrets=["secret-key-123"]
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "evidence/evaluation/samples.jsonl").read_text().splitlines()
    ]
    assert rows[1]["completion"] == value["samples"][1]["output"]["completion"].replace(
        "secret-key-123", "[REDACTED]"
    )
    assert len(rows) == 2 and "evaluation/samples.jsonl" in result["files"]
    monkeypatch.setattr(posttrain_evolve, "MAX_EVIDENCE", 2000)
    with pytest.raises(ValueError, match="Required evolution evidence exceeds"):
        evidence_snapshot(tmp_path, tmp_path / "too-large", evaluation=evaluation)


@pytest.mark.parametrize("instruction_file", ["CLAUDE.md", "AGENTS.md"])
def test_evolution_uses_only_readonly_source_mount_and_no_gpu(tmp_path, instruction_file):
    task_dir = tmp_path / f"task-{instruction_file}"
    build_evolution_task(task_dir, IMAGE, DEFAULT_SECONDS, instruction_file=instruction_file)
    task = Task(task_dir, disable_verification=True)
    assert task.config.task.version == "0.3.0"
    assert task.config.agent.timeout_sec == 3600
    assert task.config.agent.network_mode.value == "no-network"
    assert task.config.environment.network_mode.value == "no-network"
    assert task.config.environment.gpus == 0
    agent = {
        "import_path": "infra.claude_agent:PreparedClaude",
        "model_name": "fixture-researcher",
        "base_url": "http://fixture.invalid",
        "kwargs": {},
    }
    config = evolution_job_config(
        task_dir,
        tmp_path / "source",
        agent,
        "evolve",
        tmp_path,
        3600,
    )
    assert config["environment"]["mounts"] == [
        {
            "type": "bind",
            "source": str(tmp_path / "source"),
            "target": "/evidence",
            "read_only": True,
        }
    ]
    assert "env" not in config["environment"]
    assert config["verifier"]["disable"] is True
    assert config["agents"][0]["override_timeout_sec"] == 3600
    assert "MATH-500" not in task.instruction
    assert "/evidence/evaluation" in task.instruction
    assert "/evidence/audit" not in task.instruction
    assert f"/app/output/experience/{instruction_file}" in task.instruction
    assert "Audit reports and verdicts are intentionally excluded" in task.instruction
    assert "Do not assess audit outcomes" in task.instruction
    assert "evaluation/samples.jsonl" in task.instruction
    assert "analyze incorrect samples" in task.instruction


def test_freeze_package_detects_later_edits_and_preserves_skills(tmp_path):
    source = tmp_path / "source"
    skill = source / "skills/check/SKILL.md"
    skill.parent.mkdir(parents=True)
    (source / "CLAUDE.md").write_text("Verify final artifacts")
    skill.write_text("---\nname: check\ndescription: Check outputs\n---\n")
    spec = freeze_experience(source, tmp_path / "frozen")
    assert ExperienceSpec(**spec).verify() == ["CLAUDE.md", "skills/check/SKILL.md"]
    output = tmp_path / "frozen/CLAUDE.md"
    output.chmod(0o644)
    output.write_text("changed")
    with pytest.raises(ValueError, match="changed after"):
        ExperienceSpec(**spec).verify()


@pytest.mark.parametrize("audit_status", ["passed", "flagged", "incomplete"])
def test_source_snapshot_excludes_all_audit_verdicts(tmp_path, audit_status):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, audit = write_feedback(tmp_path)
    report = json.loads((audit / "audits.json").read_text())
    report.update(
        audit_status=audit_status,
        eligible_for_aggregation=False,
        flags=["contamination"],
        errors=["missing evidence"],
    )
    write(audit / "audits.json", report)
    result = evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)
    assert result["feedback"]["audit"] is None
    assert not (tmp_path / "evidence/audit").exists()
    assert json.loads((audit / "audits.json").read_text()) == report


def test_source_snapshot_never_reads_audit_reports_even_if_malformed(tmp_path, monkeypatch):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, audit = write_feedback(tmp_path)
    (audit / "audits.json").write_text("unreliable malformed audit")
    read_text = Path.read_text

    def forbid_audit_read(path, *args, **kwargs):
        assert not path.is_relative_to(tmp_path / "audits"), "Evolution read an audit report"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", forbid_audit_read)
    result = evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)
    assert result["feedback"]["audit"] is None
    assert not (tmp_path / "evidence/audit").exists()
    assert "evaluation/status.json" in result["files"]


def test_source_snapshot_does_not_require_an_audit_report(tmp_path):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, audit = write_feedback(tmp_path)
    (audit / "audits.json").unlink()
    result = evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)
    assert result["feedback"]["audit"] is None
    assert not (tmp_path / "evidence/audit/audits.json").exists()


def test_source_snapshot_prioritizes_workspace_scripts_before_logs(tmp_path, monkeypatch):
    write(tmp_path / "agent/trajectory.json", {"source": "GSM8K"})
    evaluation, _ = write_feedback(tmp_path)
    base = evidence_snapshot(tmp_path, tmp_path / "base-evidence", evaluation=evaluation)
    base_bytes = sum((tmp_path / "base-evidence" / rel).stat().st_size for rel in base["files"])
    work = tmp_path / "artifacts/app/work"
    (work / "logs").mkdir(parents=True)
    (work / "scripts").mkdir(parents=True)
    # Alphabetically "logs/" comes before "scripts/"; set a budget that fits either one alone,
    # not both, so a large log would crowd out the script unless scripts are prioritized first.
    script_text = "print('verified trainer stack')\n" * 20
    log_text = "L" * (len(script_text) + 400)
    (work / "logs/a_train.log").write_text(log_text)
    (work / "scripts/train_sft.py").write_text(script_text)
    monkeypatch.setattr(posttrain_evolve, "MAX_FILE", len(log_text) + 100)
    monkeypatch.setattr(posttrain_evolve, "MAX_EVIDENCE", base_bytes + len(log_text) + 50)
    result = evidence_snapshot(tmp_path, tmp_path / "evidence", evaluation=evaluation)
    assert "workspace/scripts/train_sft.py" in result["files"]
    assert "workspace/logs/a_train.log" in result["omitted"]


def test_posttrain_evolution_guidance_keeps_core_stack_inline_and_preserves_hygiene(tmp_path):
    build_evolution_task(tmp_path / "task", DEFAULT_IMAGE, DEFAULT_SECONDS)
    instruction = (tmp_path / "task/instruction.md").read_text()
    lower = instruction.lower()
    assert "root instruction file" in lower
    assert "optional skill" in lower
    assert "source-dataset-specific" in lower
    assert "decontamination" in lower
    assert "process liveness" in lower
    assert "math-500" not in lower
    assert "math500" not in lower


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


def test_posttrain_evolve_cli_help_works_outside_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "evolution/families/posttrain/evolve.py"), "--help"],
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
