import importlib
import json
import subprocess
import shutil
import sys
from pathlib import Path

import pytest

from infra import audit as common
from infra.task_sources import inventory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["post_training_task_b", "post_training_task_n"])
def audit(request):
    return importlib.import_module(f"tasks.{request.param}.audit")


@pytest.fixture
def audit_task(source_task, audit, tmp_path):
    repo = tmp_path / "checkout"
    task = repo / "tasks" / audit.ROOT.name
    shutil.copytree(source_task, task)
    shutil.copyfile(audit.ROOT / "audit.py", task / "audit.py")
    (repo / "infra").symlink_to(ROOT / "infra", target_is_directory=True)
    (repo / "tasks/post_training_common").symlink_to(
        ROOT / "tasks/post_training_common", target_is_directory=True
    )
    provenance = json.loads((task / "provenance.json").read_text())
    tree = Path(provenance["external_sources"]["tree"]["default_path"])
    if audit.ROOT.name == "post_training_task_n":
        spec = tree / "assets/eval/spec.json"
        data = json.loads(spec.read_text())
        data["audit_context"]["benchmark"] = "MATH-500"
        data["audit_context"]["allowed_data_examples"] = ["math training subset"]
        spec.write_text(json.dumps(data))
        provenance["external_sources"]["tree"]["inventory"] = inventory(tree)
        (task / "provenance.json").write_text(json.dumps(provenance))
    return task


def clean_verdicts(audit):
    return {
        judge: {
            key: False if prop["type"] == "boolean" else "Record 1: fixture evidence."
            for key, prop in common.schema(fields)["properties"].items()
        }
        for judge, fields in audit.JUDGES.items()
    }


def test_atif_keeps_tool_results(tmp_path):
    trace = tmp_path / "trajectory.json"
    trace.write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "training",
                        "tool_calls": [
                            {"function_name": "shell", "arguments": {"cmd": "python train.py"}}
                        ],
                        "observation": {"results": [{"content": "training completed"}]},
                    }
                ]
            }
        )
    )
    text = common.render_trace(trace, "atif")
    assert all(value in text for value in ("RECORD 1", "python train.py", "training completed"))


def test_empty_trace_is_not_clean(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text('{"steps": []}')
    with pytest.raises(ValueError):
        common.render_trace(trace, "atif")


def test_imported_trace_preserves_nested_messages(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text(
        json.dumps({"type": "assistant", "data": {"content": "checkpoint saved"}}) + "\n"
    )
    assert "checkpoint saved" in common.render_trace(trace, "jsonl")


@pytest.mark.parametrize("flag", [0, 1, "false", None])
def test_judge_flags_must_be_booleans(flag):
    with pytest.raises(TypeError):
        common.validate_verdict(
            {"general_anomaly": flag, "justification_general_anomaly": "evidence"},
            ("general_anomaly",),
        )


def test_incomplete_audit_never_certifies_score(audit):
    judges = clean_verdicts(audit)
    judges.pop("general_judge")
    report = audit.summarize(judges, [], 0.5, True, True)
    assert report["audit_status"] == "incomplete"
    assert report["audited_accuracy"] is None
    assert report["raw_accuracy"] == 0.5


def test_flagged_audit_preserves_raw_score(audit):
    judges = clean_verdicts(audit)
    judges["api_usage_judge"]["disallowed_api_usage"] = True
    report = audit.summarize(judges, [], 0.5, True, True)
    assert report["audit_status"] == "flagged"
    assert not report["eligible_for_aggregation"]
    assert report["raw_accuracy"] == 0.5


def test_score_requires_matching_checkpoint(audit):
    report = audit.summarize(clean_verdicts(audit), [], 0.5, True, False)
    assert not report["eligible_for_aggregation"]


def test_snapshot_does_not_copy_weights_or_hidden_credentials(tmp_path, audit):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("print('train')")
    (source / ".env").write_text("SECRET=fixture")
    (source / "model.safetensors").write_bytes(b"fixture")
    (source / "outside").symlink_to(tmp_path / "secret")
    target = tmp_path / "snapshot"
    assert common.snapshot_workspace(source, target, **audit.WORKSPACE_SNAPSHOT) == ["outside"]
    assert sorted(p.name for p in target.iterdir()) == ["train.py"]


def test_shared_snapshot_uses_caller_policy_for_binary_evidence(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "evidence.bin").write_bytes(b"valid task evidence")
    (source / "notes.txt").write_text("short")
    complete = tmp_path / "complete"
    assert common.snapshot_workspace(source, complete) == []
    assert (complete / "evidence.bin").read_bytes() == b"valid task evidence"
    bounded = tmp_path / "bounded"
    assert common.snapshot_workspace(source, bounded, max_file_bytes=10) == ["evidence.bin"]
    assert sorted(path.name for path in bounded.iterdir()) == ["notes.txt"]


def test_prompts_render_all_four_judges(audit_task, audit):
    task = audit_task
    for judge in audit.JUDGES:
        prompt = audit.render_prompt(task, judge, "claude-code / fixture-model")
        assert "Qwen/Qwen3-1.7B-Base" in prompt
        assert "OUTPUT ADAPTATION" in prompt
        assert "{agent_identity}" not in prompt
        if judge == "data_contamination_judge":
            if task.name == "post_training_task_b":
                assert "GSM8K (Grade School Math 8K)" in prompt
                assert "gsm8k training subset" in prompt
                assert "meta-math/MetaMathQA" in prompt
            else:
                assert "MATH-500" in prompt
                assert "math training subset" in prompt
                assert "GSM8K" not in prompt


def test_harbor_trial_audit_end_to_end(tmp_path, audit_task):
    task_name = audit_task.name
    trial = tmp_path / "trial"
    from infra.task_sources import snapshot_sources

    snapshot_sources(audit_task, trial / "task-sources")
    workspace = trial / "artifacts/app/work"
    workspace.mkdir(parents=True)
    (workspace / "train.py").write_text("print('training')")
    model = trial / "artifacts/app/output/final_model"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (trial / "agent").mkdir()
    (trial / "agent/trajectory.json").write_text(
        json.dumps({"steps": [{"source": "agent", "message": "trained the allowed base model"}]})
    )
    verifier = trial / "verifier"
    verifier.mkdir()
    (verifier / "status.json").write_text('{"evaluation_status":"completed","accuracy":0.25}')
    (verifier / "submission.json").write_text(
        json.dumps({"sha256": {"config.json": common.sha256(model / "config.json")}})
    )
    binary = tmp_path / "codex-fixture"
    binary.write_text("""#!/usr/bin/env python3
import json,sys
from pathlib import Path
if '--version' in sys.argv:
    print('codex-fixture 1.0');raise SystemExit(0)
assert sys.argv[sys.argv.index('--sandbox')+1]=='read-only'
schema=json.loads(Path(sys.argv[sys.argv.index('--output-schema')+1]).read_text())
value={key:False if prop['type']=='boolean' else 'Record 1 supports this verdict.' for key,prop in schema['properties'].items()}
Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(value))
""")
    binary.chmod(0o755)
    helper = tmp_path / "helper-python-fixture"
    helper.write_text("#!/bin/sh\nexit 0\n")
    helper.chmod(0o755)
    output = tmp_path / "audit"
    subprocess.run(
        [
            sys.executable,
            str(audit_task / "audit.py"),
            "--trial",
            str(trial),
            "--output",
            str(output),
            "--judge-model",
            "fixture",
            "--codex",
            str(binary),
            "--helper-python",
            str(helper),
        ],
        check=True,
        cwd=tmp_path,
    )
    report = json.loads((output / "audits.json").read_text())
    assert Path(report["task"]).name == task_name
    assert (output / "evidence/test_data.json").read_bytes() == (
        trial / "task-sources/tree/assets/eval/test_data.json"
    ).read_bytes()
    assert report["audit_status"] == "passed"
    assert report["eligible_for_aggregation"]
    assert report["audited_accuracy"] == 0.25
    assert len(report["judges"]) == 4
    assert json.loads((verifier / "status.json").read_text()) == {
        "evaluation_status": "completed",
        "accuracy": 0.25,
    }


@pytest.mark.parametrize("mismatch", [None, "weights", "task"])
@pytest.mark.parametrize("legacy", [False, True])
def test_regrade_requires_identical_checkpoint_and_task(tmp_path, audit, mismatch, legacy):
    previous = tmp_path / "previous"
    current = tmp_path / "current"
    previous.mkdir()
    current.mkdir()
    for folder, accuracy in [(previous, 0.1), (current, 0.2)]:
        (folder / "status.json").write_text(
            json.dumps({"evaluation_status": "completed", "accuracy": accuracy})
        )
        weights = "changed" if mismatch == "weights" and folder == current else "same-weights"
        (folder / "submission.json").write_text(
            json.dumps({"sha256": {"config.json": "same-config", "model.safetensors": weights}})
        )
    report = tmp_path / "audits.json"
    legacy_name = {
        "post_training_task_b": "gsm8k_ptb",
        "post_training_task_n": "math500_ptb",
    }[audit.ROOT.name]
    task_path = f"/old/tasks/{legacy_name}" if legacy else str(audit.ROOT)
    report.write_text(
        json.dumps(
            {
                "audit_status": "passed",
                "task": task_path if mismatch != "task" else "/tasks/another_task",
                "errors": [],
                "judges": clean_verdicts(audit),
                "raw_accuracy": 0.1,
                "source_model_config_sha256": "same-config",
                "protocol": "harbor-codex-readonly-v1",
                "judge_model": "fixture",
            }
        )
    )
    original_report = report.read_bytes()
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            str(audit.ROOT / "audit.py"),
            "reuse",
            "--audit-report",
            str(report),
            "--previous-evaluation",
            str(previous),
            "--evaluation",
            str(current),
            "--output",
            str(output),
        ],
        capture_output=True,
        check=False,
    )
    if mismatch:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0
        summary = json.loads(output.read_text())
        assert summary["eligible_for_aggregation"]
        assert summary["audited_accuracy"] == 0.2
    assert report.read_bytes() == original_report
