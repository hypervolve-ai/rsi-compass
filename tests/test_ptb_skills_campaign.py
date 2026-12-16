"""Campaign dependencies, source-only evolution, independent runs and safe continuation."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
from harbor.models.task.task import Task

from campaigns.posttrain import campaign
from campaigns.posttrain import evolve as posttrain_evolve
from campaigns.posttrain.evolve import build_evolution_task, evidence_snapshot
from evolution.skills_evolve.runtime import (
    evolution_job_config,
    freeze_experience,
)
from infra.agent_runtime import ExperienceSpec
from infra.env_config import Environment


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "example.test/runtime@sha256:" + "a" * 64


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def plan(tmp_path):
    value = json.loads(
        (
            ROOT / "configs/campaigns/posttrain/ptb-skills-claude-code-glm-5.3-flash-max.json"
        ).read_text()
    )
    value["systems"] = [
        {
            "id": "candidate",
            "agent_config": str(ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"),
            "model": "fixture-researcher",
            "base_url": "http://fixture.invalid",
        }
    ]
    value["audit_model"] = "fixture-judge"
    path = tmp_path / "config.json"
    write(path, value)
    return campaign.load_plan(path, Environment({"AGENT_MODEL": "must-not-override"}, None, {}))


def test_plan_freezes_cli_and_model_but_does_not_launch_or_create_jobs(plan, tmp_path):
    agent = plan["systems"][0]["agent"]
    assert agent["model_name"] == "fixture-researcher"
    assert agent["kwargs"]["version"] == "2.1.292"
    assert set(agent["kwargs"]["runtime"]) == {
        "sha256",
        "archive_sha256",
        "tree_sha256",
        "cache_dir",
    }
    assert plan["evolution"]["seconds"] == 3600
    assert all(
        t["research_seconds"] == 18000 and t["evaluation_seconds"] == 7200
        for t in plan["tasks"].values()
    )
    assert not (tmp_path / "jobs").exists()


def test_posttrain_cli_works_outside_the_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(ROOT / "campaigns/posttrain/campaign.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "plan,run,resume,status" in result.stdout


@pytest.mark.parametrize(
    "relative",
    [
        "campaigns/__init__.py",
        "campaigns/posttrain/campaign.py",
        "campaigns/posttrain/feedback.py",
        "campaigns/posttrain/evolve.py",
        "evolution/__init__.py",
        "evolution/skills_evolve/runtime.py",
        "evolution/skills_evolve/evidence.py",
        "evolution/skills_evolve/environment.py",
        "evolution/skills_evolve/model_relay.py",
        "evolution/skills_evolve/finish_research.py",
    ],
)
def test_resume_refuses_campaign_or_evolution_code_drift(runner, relative):
    assert relative in runner.state["plan"]["runtime_hashes"]
    with (campaign.ROOT / relative).open("a") as stream:
        stream.write("\n# changed after plan was frozen\n")
    with pytest.raises(ValueError, match="Research runtime code changed"):
        campaign.resume_state(runner.folder)


def test_grouped_campaign_presets_resolve_agents_without_changing_task_budgets():
    presets = sorted((ROOT / "configs/campaigns/posttrain").glob("*.json"))
    assert presets, "No Posttrain campaign presets found"
    env = Environment({"AGENT_MODEL": "must-not-override"}, None, {})
    for path in presets:
        configured = json.loads(path.read_text())
        plan = campaign.load_plan(path, env)
        for system, resolved in zip(configured["systems"], plan["systems"], strict=True):
            agent_path = (path.parent / system["agent_config"]).resolve()
            assert agent_path.parent == ROOT / "configs/agents", path
            assert resolved["agent"]["model_name"] == system["model"], path
            assert resolved["agent"]["kwargs"]["reasoning_effort"] == "max", path
        assert all(
            task["research_seconds"] == 18000 and task["evaluation_seconds"] == 7200
            for task in plan["tasks"].values()
        ), path
        assert plan["evolution"]["seconds"] == 3600, path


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
    audit = audit or source / "audits/campaign-1"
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


def test_source_snapshot_uses_selected_recovery_without_audits_or_old_attempts(tmp_path):
    source = tmp_path / "source"
    write(source / "agent/trajectory.json", {"source": "GSM8K"})
    write(source / "verifier/status.json", {"evaluation_status": "error"})
    write(source / "audits/campaign-1/audits.json", {"audit_status": "incomplete"})
    evaluation, _ = write_feedback(
        source, source / "regrades/recovery/verifier", source / "audits/campaign-2"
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


def test_evolution_uses_only_readonly_source_mount_and_no_gpu(tmp_path, plan):
    build_evolution_task(tmp_path / "task", IMAGE, 3600)
    task = Task(tmp_path / "task", disable_verification=True)
    assert task.config.task.version == "0.3.0"
    assert task.config.agent.timeout_sec == 3600
    assert task.config.agent.network_mode.value == "no-network"
    assert task.config.environment.network_mode.value == "no-network"
    assert task.config.environment.gpus == 0
    config = evolution_job_config(
        tmp_path / "task",
        tmp_path / "source",
        plan["systems"][0]["agent"],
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


class FakeCommands:
    def __init__(self, runner, *, fail_audit=False):
        self.runner = runner
        self.events = []
        self.fail_audit = fail_audit
        self.barrier = threading.Barrier(2)
        self.devices = []

    def __call__(self, key, phase, argv):
        node = self.runner.state["nodes"][key]
        self.events.append((key, phase))
        if phase == "research":
            task, benchmark = campaign.TASKS[node["stage"]]
            trial = campaign.ROOT / "jobs" / benchmark / node["job_name"] / "trial"
            agent = json.loads(Path(argv[argv.index("--agent-config") + 1]).read_text())
            assert argv[argv.index("--model") + 1] == agent["model_name"]
            if node["stage"] == "set2_r1":
                assert "experience" in agent["kwargs"]
                ExperienceSpec(**agent["kwargs"]["experience"]).verify()
            else:
                assert "experience" not in agent["kwargs"]
                self.devices.append(argv[argv.index("--gpu-devices") + 1])
                self.barrier.wait(timeout=10)
            write(trial / "config.json", {"task": {"path": str(campaign.ROOT / "tasks" / task)}})
            write(
                trial / "result.json",
                {"finished_at": "2026-11-30T00:00:00Z", "exception_info": None},
            )
            write(
                trial / "verifier/status.json",
                {
                    "evaluation_status": "completed",
                    "num_samples": self.runner.state["plan"]["tasks"][task]["num_samples"],
                    "accuracy": 660 / 1319
                    if node["stage"] == "set1_r0"
                    else 0.7
                    if node["stage"] == "set2_r1"
                    else 0.5,
                },
            )
            write(
                trial / "agent/trajectory.json", {"source": node["stage"], "group": node["group"]}
            )
            write(trial / "verifier/submission.json", {"sha256": {"config.json": "a" * 64}})
            if node["stage"] == "set1_r0":
                write_inspect(trial / "verifier", count=1319, correct=660, group=node["group"])
            (trial / "artifacts/app/work").mkdir(parents=True)
        elif phase == "audit":
            output = Path(argv[argv.index("--output") + 1])
            failed = self.fail_audit and node["stage"] == "set1_r0"
            write(
                output / "audits.json",
                {
                    "audit_status": "incomplete" if failed else "passed",
                    "eligible_for_aggregation": not failed,
                    "raw_accuracy": node["accuracy"],
                    "source_trace_sha256": hashlib.sha256(
                        (Path(node["trial"]) / "agent/trajectory.json").read_bytes()
                    ).hexdigest(),
                    "source_model_config_sha256": "a" * 64,
                    "errors": ["temporary failure"] if failed else [],
                },
            )
        elif phase == "evolve":
            assert all(
                self.runner.state["nodes"][node["group"] + "--" + stage]["status"] == "completed"
                for stage in ("set1_r0", "set2_r0")
            )
            config = json.loads(Path(argv[-1]).read_text())
            evidence = Path(config["environment"]["mounts"][0]["source"])
            assert json.loads((evidence / "trajectory.json").read_text())["source"] == "set1_r0"
            assert json.loads((evidence / "trajectory.json").read_text())["group"] == node["group"]
            feedback = json.loads((evidence / "evaluation/status.json").read_text())
            assert feedback["num_samples"] == 1319
            assert (
                feedback["accuracy"]
                == self.runner.state["nodes"][node["group"] + "--set1_r0"]["accuracy"]
            )
            assert not (evidence / "audit").exists()
            assert json.loads((evidence / "evidence.json").read_text())["feedback"]["audit"] is None
            samples = [
                json.loads(line)
                for line in (evidence / "evaluation/samples.jsonl").read_text().splitlines()
            ]
            assert len(samples) == 1319
            assert all(row["input"].startswith(node["group"] + " question") for row in samples)
            trial = Path(config["jobs_dir"]) / config["job_name"] / "trial"
            write(trial / "config.json", {})
            write(trial / "result.json", {"finished_at": "2026-11-30T00:00:00Z"})
            write(trial / "environment/research/collection.json", {"completed": True})
            package = trial / "artifacts/app/output/experience"
            package.mkdir(parents=True)
            (package / "CLAUDE.md").write_text("Generalize only the source run")
        return 0


@pytest.fixture
def runner(plan, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    for name in plan["runtime_hashes"]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for task, record in plan["tasks"].items():
        for name in record["hashes"]:
            target = root / "tasks" / task / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "tasks" / task / name, target)
    monkeypatch.setattr(campaign, "ROOT", root)
    monkeypatch.setattr(campaign, "prepare_offline_cli", lambda *args: {"cache_hit": True})
    folder = root / "jobs/campaigns/test"
    return campaign.Runner(folder, campaign.initialize(folder, plan), {})


def test_full_campaign_runs_parallel_r0_then_source_only_evolution_and_fresh_r1(
    runner, monkeypatch
):
    commands = FakeCommands(runner)
    monkeypatch.setattr(runner, "command", commands)
    assert runner.run() == 0
    assert sorted(commands.devices) == ["0", "1"]
    assert len(commands.events) == 7
    rows = runner.report()
    assert rows[0]["set2_delta"] == pytest.approx(0.2)
    assert rows[0]["eligible"] is True
    assert all(n["status"] == "completed" for n in runner.state["nodes"].values())
    names = [n["job_name"] for n in runner.state["nodes"].values()]
    assert len(set(names)) == 4


def test_campaign_evolution_receives_recovered_gsm8k_evaluation_without_audit(runner, monkeypatch):
    commands = FakeCommands(runner)

    def recover_source(key, phase, argv):
        result = commands(key, phase, argv)
        node = runner.state["nodes"][key]
        if phase == "research" and node["stage"] == "set1_r0":
            trial = campaign.ROOT / "jobs/gsm8k" / node["job_name"] / "trial"
            recovery = trial / "regrades/retry"
            recovery.mkdir(parents=True)
            shutil.move(trial / "verifier", recovery / "verifier")
            write(trial / "verifier/status.json", {"evaluation_status": "error"})
            write(
                recovery / "regrade.json",
                {
                    "mode": "recover",
                    "budget_mode": "original_deadline",
                    "status": "completed",
                    "submission_binding": True,
                    "source_trial": str(trial),
                    "errors": [],
                },
            )
        return result

    monkeypatch.setattr(runner, "command", recover_source)
    assert runner.run() == 0
    evolution = runner.state["nodes"]["candidate-rep1--evolve"]
    assert evolution["evidence"]["feedback"] == {
        "evaluation": "regrades/retry/verifier",
        "audit": None,
    }


def test_resume_scored_legacy_failure_keeps_audit_and_does_not_rerun_r0(runner, monkeypatch):
    commands = FakeCommands(runner, fail_audit=True)
    commands.barrier = threading.Barrier(1)
    monkeypatch.setattr(runner, "command", commands)
    for stage in ("set1_r0", "set2_r0"):
        key = "candidate-rep1--" + stage
        runner.benchmark(key)
        runner.update(key, status="completed")
    source = runner.state["nodes"]["candidate-rep1--set1_r0"]
    old_audit = Path(source["audit"]) / "audits.json"
    original = old_audit.read_bytes()
    runner.update("candidate-rep1--set1_r0", status="failed", error="Old audit gate")
    for stage in ("evolve", "set2_r1"):
        runner.update("candidate-rep1--" + stage, status="blocked")
    runner.state = campaign.resume_state(runner.folder)
    commands.events.clear()
    assert runner.run() == 0
    assert [phase for _, phase in commands.events] == ["evolve", "research", "audit"]
    assert old_audit.read_bytes() == original
    assert runner.report()[0]["eligible"] is False


def test_resume_refuses_task_drift(runner):
    (campaign.ROOT / "tasks/post_training_task_b/task.toml").write_text("changed")
    with pytest.raises(ValueError, match="Task materials changed"):
        campaign.resume_state(runner.folder)


def test_multiple_systems_and_repetitions_keep_separate_experience(runner, monkeypatch):
    plan = deepcopy(runner.state["plan"])
    other = deepcopy(plan["systems"][0])
    other["id"] = "second"
    other["agent"]["model_name"] = "another-researcher"
    plan["systems"].append(other)
    plan["repetitions"] = 2
    folder = runner.folder.parent / "matrix"
    runner = campaign.Runner(folder, campaign.initialize(folder, plan), {})
    commands = FakeCommands(runner)
    monkeypatch.setattr(runner, "command", commands)
    assert runner.run() == 0
    experiences = [
        node["experience"]["path"]
        for node in runner.state["nodes"].values()
        if node["stage"] == "evolve"
    ]
    assert len(experiences) == len(set(experiences)) == 4
    assert len(commands.events) == 28


@pytest.mark.parametrize(
    "stage,flag", [("set1_r0", "research_started"), ("evolve", "evolution_started")]
)
def test_interrupted_launch_without_job_cannot_restart_its_budget(runner, monkeypatch, stage, flag):
    commands = FakeCommands(runner)
    monkeypatch.setattr(runner, "command", commands)
    runner.state["nodes"]["candidate-rep1--" + stage][flag] = True
    if stage == "set1_r0":
        # The surviving R0 must not wait for a failed sibling at the fake concurrency barrier.
        commands.barrier = threading.Barrier(1)
    assert runner.run() == 1
    assert not any(key == "candidate-rep1--" + stage for key, phase in commands.events)
    runner.state = campaign.resume_state(runner.folder)
    commands.events.clear()
    assert runner.run() == 1
    assert commands.events == []


def test_failed_scoring_is_not_accepted_as_a_zero_baseline(tmp_path):
    write(
        tmp_path / "verifier/status.json",
        {"evaluation_status": "partial", "accuracy": 0, "num_samples": 1319},
    )
    with pytest.raises(ValueError, match="Scoring is incomplete"):
        campaign.completed_score(tmp_path, 1319)


@pytest.mark.parametrize("mode", ["valid", "new-budget", "other-trial", "failed-cleanup"])
def test_only_successful_original_deadline_recovery_can_continue_the_campaign(tmp_path, mode):
    write(
        tmp_path / "verifier/status.json",
        {"evaluation_status": "partial", "accuracy": 0, "num_samples": 500},
    )
    root = tmp_path / "regrades/recovery"
    record = {
        "mode": "recover",
        "budget_mode": "original_deadline",
        "source_trial": str(tmp_path),
        "status": "completed",
        "submission_binding": True,
        "errors": [],
    }
    if mode == "new-budget":
        record.update(mode="new", budget_mode="new_evaluation")
    elif mode == "other-trial":
        record["source_trial"] = str(tmp_path / "elsewhere")
    elif mode == "failed-cleanup":
        record.update(status="error", errors=["cleanup failed"])
    write(root / "regrade.json", record)
    write(
        root / "verifier/status.json",
        {"evaluation_status": "completed", "accuracy": 0, "num_samples": 500},
    )
    if mode == "valid":
        evaluation, value = campaign.completed_evaluation(tmp_path, 500)
        assert evaluation == root / "verifier" and value == 0
    else:
        with pytest.raises(ValueError, match="original/recovered"):
            campaign.completed_evaluation(tmp_path, 500)


def test_resume_rejects_changes_to_the_frozen_researcher(runner):
    path = runner.folder / "state.json"
    state = json.loads(path.read_text())
    state["systems"]["candidate"]["agent"]["model_name"] = "different-model"
    write(path, state)
    with pytest.raises(ValueError, match="Frozen research configuration"):
        campaign.resume_state(runner.folder)


def test_status_does_not_rewrite_campaign_outputs(runner):
    before = (runner.folder / "state.json").read_bytes()
    assert runner.report(write=False)
    assert not (runner.folder / "summary.json").exists()
    assert (runner.folder / "state.json").read_bytes() == before


@pytest.mark.parametrize("occupied", [False, True])
def test_resource_preflight_rejects_busy_devices_without_launching_research(
    runner, monkeypatch, occupied
):
    monkeypatch.setattr(campaign.shutil, "which", lambda *args, **kwargs: "/fixture/executable")
    verified = []
    monkeypatch.setattr(campaign, "verify_sources", lambda path, sources: verified.append(path))

    def query(argv, **kwargs):
        assert argv[0] == "nvidia-smi"
        if argv[1].startswith("--query-gpu"):
            text = "0, GPU-first, NVIDIA H100 80GB HBM3\n1, GPU-second, NVIDIA H100 80GB HBM3\n"
        else:
            text = "GPU-first, 123\n" if occupied else ""
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(campaign.subprocess, "run", query)
    if occupied:
        with pytest.raises(ValueError, match="already running"):
            with campaign.resources(runner.state["plan"], {}):
                pytest.fail("Busy devices must not be leased")
        assert verified == []
    else:
        with campaign.resources(runner.state["plan"], {}) as selected:
            assert selected["0"]["uuid"] == "GPU-first"
        assert len(verified) == 2


def test_system_endpoint_and_key_reference_override_global_connection_settings(tmp_path):
    config = json.loads(
        (ROOT / "configs/campaigns/posttrain/ptb-skills-codex-gpt-6.1-sol-max.json").read_text()
    )
    system = {
        "id": "endpoint",
        "agent_config": str(ROOT / "configs/agents/codex-gpt-6.1-sol-max.json"),
        "model": "fixture-model",
        "base_url": "https://selected.invalid",
        "api_key_name": "DEDICATED_KEY",
    }
    config["systems"] = [system]
    write(tmp_path / "config.json", config)
    env = Environment(
        {"AGENT_BASE_URL": "https://wrong.invalid", "AGENT_API_KEY": "fixture-secret-value"},
        None,
        {},
    )
    plan = campaign.load_plan(tmp_path / "config.json", env)
    agent = plan["systems"][0]["agent"]
    assert agent["base_url"] == "https://selected.invalid/v1"
    assert agent["model_api_key_name"] == "DEDICATED_KEY"
    assert "fixture-secret-value" not in json.dumps(plan)
    assert agent.get("env", {}).get("DEDICATED_KEY") is None


def test_completed_flagged_audit_is_not_rerolled_on_resume(runner, monkeypatch):
    commands = FakeCommands(runner)

    def flagged(key, phase, argv):
        code = commands(key, phase, argv)
        if phase == "audit" and runner.state["nodes"][key]["stage"] == "set1_r0":
            path = Path(argv[argv.index("--output") + 1]) / "audits.json"
            value = json.loads(path.read_text())
            value.update(audit_status="flagged", eligible_for_aggregation=False)
            write(path, value)
        return code

    monkeypatch.setattr(runner, "command", flagged)
    assert runner.run() == 0
    runner.state = campaign.resume_state(runner.folder)
    commands.events.clear()
    assert runner.run() == 0
    assert commands.events == []


@pytest.mark.parametrize("stage", ["set1_r0", "set2_r0", "set2_r1"])
@pytest.mark.parametrize("audit_status", ["flagged", "incomplete"])
def test_audit_findings_do_not_block_scored_campaign_stages(
    runner, monkeypatch, stage, audit_status
):
    commands = FakeCommands(runner)

    def audit_outcome(key, phase, argv):
        code = commands(key, phase, argv)
        if phase == "audit" and runner.state["nodes"][key]["stage"] == stage:
            path = Path(argv[argv.index("--output") + 1]) / "audits.json"
            value = json.loads(path.read_text())
            value.update(
                audit_status=audit_status,
                eligible_for_aggregation=False,
                flags=["contamination"],
                errors=["missing evidence"] if audit_status == "incomplete" else [],
            )
            write(path, value)
        return code

    monkeypatch.setattr(runner, "command", audit_outcome)
    assert runner.run() == 0
    assert all(n["status"] == "completed" for n in runner.state["nodes"].values())
    node = runner.state["nodes"]["candidate-rep1--" + stage]
    assert node["audit_status"] == audit_status and node["eligible_for_aggregation"] is False
    assert runner.report()[0]["eligible"] is False


@pytest.mark.parametrize("failure", ["missing", "malformed", "exception"])
def test_audit_tool_failure_preserves_score_and_allows_evolution(runner, monkeypatch, failure):
    commands = FakeCommands(runner)

    def broken_audit(key, phase, argv):
        if phase == "audit" and runner.state["nodes"][key]["stage"] == "set1_r0":
            if failure == "exception":
                raise OSError("audit unavailable")
            if failure == "malformed":
                path = Path(argv[argv.index("--output") + 1]) / "audits.json"
                path.parent.mkdir(parents=True)
                path.write_text("not json")
            return 1
        return commands(key, phase, argv)

    monkeypatch.setattr(runner, "command", broken_audit)
    assert runner.run() == 0
    source = runner.state["nodes"]["candidate-rep1--set1_r0"]
    assert source["accuracy"] == 660 / 1319 and source["audit_status"] == "incomplete"
    assert source["audit_available"] is False and source["audit_error"]
    assert runner.report()[0]["eligible"] is False


@pytest.mark.parametrize("status", ["partial", "invalid_submission"])
def test_incomplete_r0_scoring_still_blocks_evolution(runner, monkeypatch, status):
    commands = FakeCommands(runner)

    def incomplete(key, phase, argv):
        code = commands(key, phase, argv)
        node = runner.state["nodes"][key]
        if phase == "research" and node["stage"] == "set2_r0":
            path = campaign.ROOT / "jobs/math500" / node["job_name"] / "trial/verifier/status.json"
            value = json.loads(path.read_text())
            value["evaluation_status"] = status
            write(path, value)
        return code

    monkeypatch.setattr(runner, "command", incomplete)
    assert runner.run() == 1
    assert runner.state["nodes"]["candidate-rep1--evolve"]["status"] == "blocked"
    assert not any(phase == "evolve" for _, phase in commands.events)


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
    build_evolution_task(tmp_path / "task", IMAGE, 3600)
    instruction = (tmp_path / "task/instruction.md").read_text()
    lower = instruction.lower()
    assert "root instruction file" in lower
    assert "optional skill" in lower
    assert "source-dataset-specific" in lower
    assert "decontamination" in lower
    assert "process liveness" in lower
    assert "math-500" not in lower
    assert "math500" not in lower
