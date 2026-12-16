"""Shared Skills Evolve accepts task-owned evidence and guidance without Posttrain assets."""

import ast
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from harbor.models.task.task import Task
import pytest

from evolution.skills_evolve import runner
from evolution.skills_evolve.evidence import EvidenceSnapshot
from evolution.skills_evolve.runtime import build_evolution_task, freeze_experience, trial_in
from infra.agent_runtime import ExperienceSpec
from infra.env_config import Environment


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "example.test/runtime@sha256:" + "a" * 64


def test_non_posttrain_evidence_is_selected_by_caller_and_frozen_readonly(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "measurements.csv").write_text("assay,fitness\na,0.8\n")
    (source / "notes.txt").write_text("source-only secret-123")
    other = tmp_path / "target.txt"
    other.write_text("target results must stay outside")
    snapshot = EvidenceSnapshot(source, tmp_path / "evidence", secrets=["secret-123"])
    snapshot.copy(source / "measurements.csv", "science/measurements.csv", required=True)
    snapshot.copy(source / "notes.txt", "notes.txt")
    snapshot.copy(other, "excluded.txt")
    snapshot.add_text("summary.json", json.dumps({"metric": "correlation"}), required=True)
    record = snapshot.freeze(feedback={"source": "science"})
    assert set(record["files"]) == {"science/measurements.csv", "notes.txt", "summary.json"}
    assert record["omitted"] == ["excluded.txt"]
    assert (tmp_path / "evidence/notes.txt").read_text() == "source-only [REDACTED]"
    for name, digest in record["files"].items():
        path = tmp_path / "evidence" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        assert path.stat().st_mode & 0o222 == 0
    with pytest.raises(ValueError, match="already frozen"):
        snapshot.add_text("later.txt", "cannot change frozen evidence")


@pytest.mark.parametrize(
    "target", ["../escape.txt", "/absolute.txt", "evidence.json", "evidence.json/child"]
)
def test_evidence_rejects_escaping_or_reserved_output_paths(tmp_path, target):
    snapshot = EvidenceSnapshot(tmp_path, tmp_path / "evidence")
    with pytest.raises(ValueError):
        snapshot.add_text(target, "unexpected overwrite", required=True)


def test_evidence_rejects_duplicate_paths_and_required_external_sources(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    outside = tmp_path / "other.txt"
    outside.write_text("other run")
    (source / "link.txt").symlink_to(outside)
    snapshot = EvidenceSnapshot(source, tmp_path / "evidence")
    with pytest.raises(ValueError, match="missing or unsafe"):
        snapshot.copy(source / "link.txt", "link.txt", required=True)
    snapshot.add_text("notes.txt", "first")
    with pytest.raises(ValueError, match="Duplicate"):
        snapshot.add_text("notes.txt", "second")


@pytest.mark.parametrize("instruction_file", ["CLAUDE.md", "AGENTS.md"])
def test_generic_task_and_package_support_both_harness_instructions(tmp_path, instruction_file):
    task_dir = tmp_path / "task"
    build_evolution_task(
        task_dir,
        IMAGE,
        60,
        guidance="Compare assay measurements in /evidence/science.",
        instruction_file=instruction_file,
    )
    task = Task(task_dir, disable_verification=True)
    assert "Compare assay measurements" in task.instruction
    assert f"/app/output/experience/{instruction_file}" in task.instruction
    assert "GSM8K" not in task.instruction and "samples.jsonl" not in task.instruction
    assert "audit" not in task.instruction.lower()
    collector = (task_dir / "environment/finish_research.py").read_text()
    assert "final_model" not in collector and "gsm8k" not in collector.lower()
    source = tmp_path / "package"
    source.mkdir()
    (source / instruction_file).write_text("Check measurement coverage before drawing conclusions.")
    record = freeze_experience(source, tmp_path / "frozen")
    assert record["tree_sha256"]
    assert (tmp_path / "frozen" / instruction_file).is_file()


def test_evolution_method_does_not_import_families_or_task_policies():
    root = ROOT / "evolution/skills_evolve"
    assert root.is_dir()
    for path in root.glob("*.py"):
        text = path.read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            else:
                continue
            for name in names:
                parts = name.split(".")
                assert parts[0] not in {"campaigns", "tasks"}, (path, name)
                assert parts[:2] != ["evolution", "families"], (path, name)
        assert "tasks/gsm8k" not in text


def test_freeze_experience_ignores_python_bytecode_and_still_rejects_binaries_and_links(tmp_path):
    source = tmp_path / "experience"
    skill = source / "skills/probe"
    pycache = skill / "__pycache__"
    pycache.mkdir(parents=True)
    (source / "CLAUDE.md").write_text("Always probe the scorer first.\n")
    (skill / "SKILL.md").write_text("---\nname: probe\ndescription: Probe scorer.\n---\n")
    (skill / "probe.py").write_text("print('ok')\n")
    # Simulate python3 -m py_compile bytecode created when the evolution agent verifies scripts.
    (pycache / "probe.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a\x00\x00\x00\x00")

    frozen = tmp_path / "frozen"
    record = freeze_experience(source, frozen)
    assert record["tree_sha256"]
    assert (frozen / "skills/probe/probe.py").is_file()
    assert not (frozen / "skills/probe/__pycache__").exists()

    # Non-bytecode binary files must still be rejected cleanly without leaving partial output.
    bad_bin = tmp_path / "bad_bin"
    (bad_bin / "skills/probe").mkdir(parents=True)
    (bad_bin / "CLAUDE.md").write_text("Guidance\n")
    (bad_bin / "skills/probe/weights.bin").write_bytes(b"\xff\xfe\x00\x01")
    bad_bin_dest = tmp_path / "frozen_bad_bin"
    with pytest.raises(UnicodeDecodeError):
        freeze_experience(bad_bin, bad_bin_dest)
    assert not bad_bin_dest.exists()

    # Symlinks named __pycache__ must never bypass link rejection.
    bad_link = tmp_path / "bad_link"
    (bad_link / "skills/probe").mkdir(parents=True)
    (bad_link / "CLAUDE.md").write_text("Guidance\n")
    (bad_link / "skills/probe/__pycache__").symlink_to(tmp_path)
    bad_link_dest = tmp_path / "frozen_bad_link"
    with pytest.raises(ValueError, match="link"):
        freeze_experience(bad_link, bad_link_dest)
    assert not bad_link_dest.exists()


def test_evolution_container_disables_bytecode_and_collector_prunes_pycache(tmp_path):
    from evolution.skills_evolve import finish_research

    task_dir = tmp_path / "task"
    build_evolution_task(task_dir, IMAGE, 60, guidance="Analyze /evidence.")
    dockerfile = (task_dir / "environment/Dockerfile").read_text()
    assert "PYTHONDONTWRITEBYTECODE=1" in dockerfile

    exp = tmp_path / "experience"
    (exp / "skills/demo/__pycache__").mkdir(parents=True)
    (exp / "CLAUDE.md").write_text("Guidance\n")
    (exp / "skills/demo/tool.py").write_text("print(1)\n")
    (exp / "skills/demo/__pycache__/tool.cpython-312.pyc").write_bytes(b"\xcb\x0d\x0d\x0a")
    pruned = finish_research.prune_bytecode(exp)
    assert pruned["removed_dirs"] == ["skills/demo/__pycache__"]
    assert not (exp / "skills/demo/__pycache__").exists()
    assert (exp / "skills/demo/tool.py").is_file()


def test_evolution_instruction_requires_self_contained_root_guidance_and_concise_skill_descriptions(
    tmp_path,
):
    for instruction_file in ("CLAUDE.md", "AGENTS.md"):
        task_dir = tmp_path / f"task-{instruction_file}"
        build_evolution_task(
            task_dir, IMAGE, 60, guidance="Analyze /evidence.", instruction_file=instruction_file
        )
        instruction = (task_dir / "instruction.md").read_text()
        lower = instruction.lower()
        assert "self-contained" in lower
        assert f"directly in {instruction_file.lower()}" in lower
        assert "concise" in lower and "description" in lower
        assert "120" in lower


def test_trial_in_validates_finished_single_trial_and_expected_task(tmp_path):
    job = tmp_path / "job"
    trial = job / "trial-1"
    trial.mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": {"path": "/repo/tasks/demo_task"}}))
    (trial / "result.json").write_text(json.dumps({"finished_at": None}))
    with pytest.raises(ValueError, match="still running"):
        trial_in(job)

    (trial / "result.json").write_text(json.dumps({"finished_at": "2026-12-16T00:00:00Z"}))
    found, result = trial_in(job, expected_task="demo_task")
    assert found == trial
    assert result["finished_at"] == "2026-12-16T00:00:00Z"

    with pytest.raises(ValueError, match="different task"):
        trial_in(job, expected_task="other_task")


@pytest.mark.parametrize(
    "preset,expected_instruction,expected_url",
    [
        (
            "configs/agents/claude-code-glm-5.3-flash-max.json",
            "CLAUDE.md",
            "https://gateway.invalid/api",
        ),
        (
            "configs/agents/codex-gpt-6.2-sol-max.json",
            "AGENTS.md",
            "https://gateway.invalid/api/v1",
        ),
    ],
)
def test_resolve_evolution_agent_pins_runtime_and_selects_instruction_file(
    preset, expected_instruction, expected_url
):
    env = Environment(
        {"AGENT_BASE_URL": "https://gateway.invalid/api", "AGENT_API_KEY": "secret-token-1234"},
        None,
        {},
    )
    agent, instruction_file = runner.resolve_evolution_agent(
        ROOT / preset,
        env,
        model="override-model",
    )
    assert instruction_file == expected_instruction
    assert agent["model_name"] == "override-model"
    assert agent["base_url"] == expected_url
    assert set(agent["kwargs"]["runtime"]) == {
        "sha256",
        "archive_sha256",
        "tree_sha256",
        "cache_dir",
    }


@pytest.mark.parametrize(
    "preset,expected_instruction",
    [
        ("configs/agents/claude-code-glm-5.3-flash-max.json", "CLAUDE.md"),
        ("configs/agents/codex-gpt-6.2-sol-max.json", "AGENTS.md"),
    ],
)
def test_run_evolution_executes_isolated_flow_and_writes_r1_config_and_receipt(
    tmp_path, monkeypatch, preset, expected_instruction
):
    source_trial = tmp_path / "source-trial"
    recovered_eval = source_trial / "regrades/retry/verifier"
    recovered_eval.mkdir(parents=True)
    (source_trial / "notes.txt").write_text("source note sk-live-secret-9999\n")

    captured = {}

    def fake_evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
        captured["trial"] = trial
        captured["evaluation"] = evaluation
        captured["secrets"] = list(secrets)
        snap = EvidenceSnapshot(trial, destination, secrets=secrets)
        snap.copy(trial / "notes.txt", "notes.txt", required=True)
        return snap.freeze(
            feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None}
        )

    @contextmanager
    def fake_gateway(agent, env):
        captured["gateway_agent"] = agent
        yield (
            {**agent, "base_url": "http://127.0.0.1:8765"},
            {
                "type": "bind",
                "source": "/tmp/fake-relay",
                "target": "/run/model-api",
                "read_only": True,
            },
        )

    def fake_subprocess_run(argv, *, cwd, env, check):
        assert check is True
        assert "AGENT_MODEL" not in env and "AGENT_BASE_URL" not in env
        job_config = json.loads(Path(argv[argv.index("-c") + 1]).read_text())
        task_dir = Path(job_config["tasks"][0]["path"])
        captured["instruction"] = (task_dir / "instruction.md").read_text()
        trial_dir = Path(job_config["jobs_dir"]) / job_config["job_name"] / "trial-1"
        (trial_dir / "environment/research").mkdir(parents=True)
        (trial_dir / "config.json").write_text(json.dumps({"task": {"path": str(task_dir)}}))
        (trial_dir / "result.json").write_text(
            json.dumps({"finished_at": "2026-12-16T00:00:00Z", "exception_info": None})
        )
        (trial_dir / "environment/research/collection.json").write_text(
            json.dumps({"completed": True})
        )
        exp_dir = trial_dir / "artifacts/app/output/experience"
        exp_dir.mkdir(parents=True)
        (exp_dir / expected_instruction).write_text("Transferable lesson.\n")
        return SimpleNamespace(returncode=0)

    env_file = tmp_path / "run.env"
    env_file.write_text(
        "AGENT_BASE_URL=https://gateway.invalid\nAGENT_API_KEY=sk-live-secret-9999\n"
    )
    monkeypatch.setattr(runner, "prepare_offline_cli", lambda agent, env: {"cache_hit": True})
    monkeypatch.setattr(runner, "model_gateway", fake_gateway)
    monkeypatch.setattr(runner.subprocess, "run", fake_subprocess_run)

    output_dir = tmp_path / "evolve-out"
    receipt = runner.run_evolution(
        source_trial=source_trial,
        evaluation=recovered_eval,
        agent_config_path=ROOT / preset,
        model="custom-model",
        job_name="evo-test-01",
        output_dir=output_dir,
        evidence_snapshot_fn=fake_evidence_snapshot,
        guidance="Analyze /evidence/notes.txt.",
        seconds=120,
        image=IMAGE,
        env_file=env_file,
        root=tmp_path,
    )

    assert captured["evaluation"] == recovered_eval
    assert "sk-live-secret-9999" in captured["secrets"]
    assert f"/app/output/experience/{expected_instruction}" in captured["instruction"]
    assert receipt["instruction_file"] == expected_instruction
    assert receipt["evaluation"] == "regrades/retry/verifier"
    assert ExperienceSpec(**receipt["experience"]).verify() == [expected_instruction]

    r1_config = json.loads((output_dir / "r1-agent-config.json").read_text())
    assert r1_config["model_name"] == "custom-model"
    assert r1_config["kwargs"]["experience"] == receipt["experience"]
    assert "sk-live-secret-9999" not in (output_dir / "r1-agent-config.json").read_text()
    if expected_instruction == "CLAUDE.md":
        assert r1_config["env"]["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "custom-model"
        assert r1_config["env"]["CLAUDE_CODE_SUBAGENT_MODEL"] == "custom-model"


def test_run_evolution_rejects_unsafe_job_name_and_nonpositive_seconds(tmp_path):
    with pytest.raises(ValueError, match="safe directory name"):
        runner.run_evolution(
            source_trial=tmp_path,
            agent_config_path=ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json",
            job_name="../escape",
            output_dir=tmp_path / "out",
            evidence_snapshot_fn=lambda *a, **kw: {},
            guidance="Analyze.",
        )
    with pytest.raises(ValueError, match="positive integer"):
        runner.run_evolution(
            source_trial=tmp_path,
            agent_config_path=ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json",
            job_name="safe-name",
            output_dir=tmp_path / "out",
            evidence_snapshot_fn=lambda *a, **kw: {},
            guidance="Analyze.",
            seconds=0,
        )


@pytest.mark.parametrize(
    "collection_completed,exception_info,expected_error",
    [
        (False, None, "did not stop cleanly"),
        (True, {"exception_type": "RuntimeError", "message": "boom"}, "Evolution failed"),
        (True, {"exception_type": "AgentTimeoutError"}, None),
    ],
)
def test_run_evolution_enforces_collection_and_exception_policy(
    tmp_path, monkeypatch, collection_completed, exception_info, expected_error
):
    source_trial = tmp_path / "source-trial"
    source_trial.mkdir()
    (source_trial / "notes.txt").write_text("source note\n")

    def fake_snapshot(trial, destination, *, evaluation=None, secrets=()):
        snap = EvidenceSnapshot(trial, destination, secrets=secrets)
        snap.copy(trial / "notes.txt", "notes.txt", required=True)
        return snap.freeze(feedback={"evaluation": "verifier", "audit": None})

    @contextmanager
    def fake_gateway(agent, env):
        yield (
            {**agent, "base_url": "http://127.0.0.1:8765"},
            {
                "type": "bind",
                "source": "/tmp/fake-relay",
                "target": "/run/model-api",
                "read_only": True,
            },
        )

    def fake_subprocess_run(argv, *, cwd, env, check):
        job_config = json.loads(Path(argv[argv.index("-c") + 1]).read_text())
        trial_dir = Path(job_config["jobs_dir"]) / job_config["job_name"] / "trial-1"
        (trial_dir / "environment/research").mkdir(parents=True)
        (trial_dir / "config.json").write_text(json.dumps({"task": {"path": "/tmp/task"}}))
        (trial_dir / "result.json").write_text(
            json.dumps({"finished_at": "2026-12-16T00:00:00Z", "exception_info": exception_info})
        )
        (trial_dir / "environment/research/collection.json").write_text(
            json.dumps({"completed": collection_completed})
        )
        exp_dir = trial_dir / "artifacts/app/output/experience"
        exp_dir.mkdir(parents=True)
        (exp_dir / "CLAUDE.md").write_text("Guidance.\n")
        return SimpleNamespace(returncode=0)

    env_file = tmp_path / "run.env"
    env_file.write_text("AGENT_BASE_URL=https://gateway.invalid\n")
    monkeypatch.setattr(runner, "prepare_offline_cli", lambda agent, env: {"cache_hit": True})
    monkeypatch.setattr(runner, "model_gateway", fake_gateway)
    monkeypatch.setattr(runner.subprocess, "run", fake_subprocess_run)

    kwargs = {
        "source_trial": source_trial,
        "agent_config_path": ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json",
        "job_name": "evo-policy-check",
        "output_dir": tmp_path / "out",
        "evidence_snapshot_fn": fake_snapshot,
        "guidance": "Analyze /evidence/notes.txt.",
        "seconds": 60,
        "image": IMAGE,
        "env_file": env_file,
        "root": tmp_path,
    }
    if expected_error is not None:
        with pytest.raises(ValueError, match=expected_error):
            runner.run_evolution(**kwargs)
    else:
        receipt = runner.run_evolution(**kwargs)
        assert receipt["research_exception"] == exception_info
        assert ExperienceSpec(**receipt["experience"]).verify() == ["CLAUDE.md"]
