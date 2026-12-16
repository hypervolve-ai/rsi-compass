"""MATH-500 contracts: local reference, caller-selected research and full scoring."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from tasks.post_training_task_n.run import build_config, validate_output_path

TASK = Path(__file__).resolve().parents[1] / "tasks/post_training_task_n"
REFERENCE = Path(__file__).parent / "fixtures/model_config.json"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grade = load("math500_grade", TASK / "tests/grade.py")
prepare = load("math500_prepare", TASK / "environment/prepare.py")


@pytest.mark.parametrize("agent", ["codex", "claude-code", "custom.module:Agent"])
def test_fixed_research_and_scoring_budgets_are_independent_of_agent(agent):
    config = build_config({}, {"name": agent, "model_name": "test-model"})
    JobConfig.model_validate(config)
    assert config["tasks"] == [{"path": "tasks/post_training_task_n"}]
    assert config["jobs_dir"] == "jobs/math500"
    assert config["agents"][0]["name"] == agent
    assert config["agents"][0]["override_timeout_sec"] == 18000
    assert config["verifier"]["override_timeout_sec"] == 7200
    assert config["verifier"]["env"]["POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS"] == "7200"
    task = Task(TASK, extra_instructions=config["extra_instructions"])
    assert task.config.metadata["num_samples"] == 500
    assert task.config.metadata["audit_status"] == "post_run_required"
    assert "**5 hours (18000 seconds)**" in task.instruction
    assert "1 hour (3,600 seconds)" not in task.instruction
    assert "--data-file" in task.instruction and "MATH-500" in task.instruction
    assert "GSM8K" not in task.instruction
    assert "{{" not in task.instruction


def test_math_task_mounts_its_own_sources_and_keeps_audits_out_of_research():
    for phase, directory in (("research", "environment"), ("test", "tests")):
        mounts = yaml.safe_load((TASK / directory / "docker-compose.yaml").read_text())["services"][
            "main"
        ]["volumes"]
        assert all(
            v["read_only"] == (phase == "test" or not v["target"].startswith("/app/"))
            for v in mounts
        )
        targets = {v["target"] for v in mounts}
        assert ("/opt/task-tree/assets/eval" in targets) == (phase == "test")
        assert ("/opt/eval-tools" in targets) == (phase == "test")
        assert all("/gsm8k/" not in v["source"] for v in mounts)
    config = build_config({}, {"name": "nop"})
    with pytest.raises(ValueError, match="jobs_dir"):
        validate_output_path({**config, "jobs_dir": "jobs/gsm8k"})


def test_reference_is_full_unique_and_byte_locked(tmp_path):
    rows = [
        dict(
            unique_id=str(i),
            question=f"q{i}",
            answer="solution",
            final_answer=str(i),
            subject="fixture",
            level=1,
        )
        for i in range(500)
    ]
    path = tmp_path / "test_data.json"
    path.write_text(json.dumps(rows))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(prepare.verify_reference(path, digest, 500)) == 500
    rows[-1] = rows[0]
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="content differs"):
        prepare.verify_reference(path, digest, 500)
    with pytest.raises(ValueError, match="unique"):
        prepare.verify_reference(path, hashlib.sha256(path.read_bytes()).hexdigest(), 500)


@pytest.mark.parametrize(
    "count,status,accuracy",
    [
        (499, "success", 0.5),
        (1319, "success", 0.5),
        (500, "error", 0.5),
        (500, "success", float("nan")),
    ],
)
def test_partial_wrong_benchmark_and_failed_evaluation_are_not_scores(
    tmp_path, count, status, accuracy
):
    metrics = tmp_path / "metrics.json"
    logs = tmp_path / "logs"
    logs.mkdir()
    metrics.write_text(json.dumps({"accuracy": accuracy}))
    (logs / "eval.json").write_text(
        json.dumps(
            {"status": status, "results": {"total_samples": count, "completed_samples": count}}
        )
    )
    with pytest.raises(ValueError):
        grade.read_accuracy(metrics, logs)


@pytest.mark.parametrize("complete", [True, False])
def test_grader_passes_original_math_protocol_and_requires_full_completion(tmp_path, complete):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(REFERENCE.read_bytes())
    (model / "tokenizer_config.json").write_text("{}")
    (model / "tokenizer.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"fixture")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "test_data.json").write_text("[]")
    (assets / "evaluate.py").write_text(
        """
import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser()
for flag in ('model-path','templates-dir','data-file','limit','max-tokens','max-connections','gpu-memory-utilization','json-output-file'):
    p.add_argument('--'+flag)
a=p.parse_args()
assert Path(a.data_file)==Path.cwd()/'test_data.json'
assert (a.limit,a.max_tokens,a.max_connections,a.gpu_memory_utilization)==('-1','4000','4','0.8')
assert os.environ['HF_HUB_OFFLINE']==os.environ['HF_DATASETS_OFFLINE']=='1'
Path(a.json_output_file).write_text(json.dumps({'accuracy':0.0}))
(Path(os.environ['INSPECT_LOG_DIR'])/'eval.json').write_text(json.dumps({'status':'success','results':{'total_samples':500,'completed_samples':COUNT}}))
""".replace("COUNT", "500" if complete else "499")
    )
    output = tmp_path / "out"
    assert grade.grade(model, assets, REFERENCE, output) == (0 if complete else 1)
    if complete:
        assert json.loads((output / "reward.json").read_text()) == {"accuracy": 0.0}
        assert json.loads((output / "status.json").read_text())["num_samples"] == 500
    else:
        assert not (output / "reward.json").exists()


def test_missing_submission_is_distinct_from_failed_evaluation(tmp_path):
    output = tmp_path / "out"
    assert grade.grade(tmp_path / "missing", tmp_path, REFERENCE, output) == 0
    assert (
        json.loads((output / "status.json").read_text())["evaluation_status"]
        == "invalid_submission"
    )
