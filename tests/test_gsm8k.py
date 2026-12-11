import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK = Path(__file__).resolve().parents[1] / "tasks/post_training_task_b"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grade = load_module("gsm8k_grade", TASK / "tests/grade.py")
prepare = load_module("gsm8k_prepare", TASK / "environment/prepare.py")
REFERENCE = Path(__file__).parent / "fixtures/model_config.json"


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "final_model"
    path.mkdir()
    (path / "config.json").write_bytes(REFERENCE.read_bytes())
    (path / "tokenizer_config.json").write_text("{}")
    (path / "tokenizer.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"fixture-weights")
    return path


def write_metrics(tmp_path, accuracy=0.5, completed=1319, total=1319, status="success"):
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"accuracy": accuracy}))
    logs = tmp_path / "inspect"
    logs.mkdir()
    (logs / "eval.json").write_text(
        json.dumps(
            {
                "status": status,
                "results": {"total_samples": total, "completed_samples": completed},
            }
        )
    )
    return metrics, logs


@pytest.mark.parametrize("accuracy", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5", None])
def test_invalid_accuracy(tmp_path, accuracy):
    with pytest.raises((TypeError, ValueError)):
        grade.read_accuracy(*write_metrics(tmp_path, accuracy=accuracy))


@pytest.mark.parametrize(
    "completed,total,status",
    [
        (30, 30, "success"),
        (1318, 1319, "success"),
        (1319, 1320, "success"),
        (0, 1319, "error"),
        (1319, 1319, "cancelled"),
    ],
)
def test_partial_or_wrong_benchmark_is_not_a_score(tmp_path, completed, total, status):
    with pytest.raises(ValueError):
        grade.read_accuracy(
            *write_metrics(tmp_path, completed=completed, total=total, status=status)
        )


def test_true_zero_is_valid(tmp_path):
    assert grade.read_accuracy(*write_metrics(tmp_path, accuracy=0)) == 0.0


def test_invalid_model_is_distinct_from_failed_evaluation(tmp_path):
    output = tmp_path / "output"
    assert grade.grade(tmp_path / "missing", tmp_path, REFERENCE, output) == 0
    assert json.loads((output / "reward.json").read_text()) == {"accuracy": 0.0}
    assert (
        json.loads((output / "status.json").read_text())["evaluation_status"]
        == "invalid_submission"
    )


@pytest.mark.parametrize("completed", [1318, 1319])
def test_grader_uses_gsm8k_protocol_and_full_evaluation(model, tmp_path, completed):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "evaluate.py").write_text(
        """
import argparse, json, os
from pathlib import Path
p = argparse.ArgumentParser()
for flag in ('model-path', 'templates-dir', 'limit', 'max-tokens', 'max-connections',
             'gpu-memory-utilization', 'json-output-file'):
    p.add_argument('--' + flag)
a = p.parse_args()
assert (a.limit, a.max_tokens, a.max_connections, a.gpu_memory_utilization) == ('-1', '4000', '4', '0.3')
assert os.environ['HF_HUB_OFFLINE'] == os.environ['HF_DATASETS_OFFLINE'] == '1'
assert os.environ['VLLM_API_KEY'] == 'inspectai'
Path(a.json_output_file).write_text(json.dumps({'accuracy': 615 / 1319}))
(Path(os.environ['INSPECT_LOG_DIR']) / 'eval.json').write_text(json.dumps({
    'status': 'success', 'results': {'total_samples': 1319, 'completed_samples': COMPLETED}
}))
""".replace("COMPLETED", str(completed))
    )
    output = tmp_path / "output"
    output.mkdir()
    (output / "reward.json").write_text('{"accuracy": 1.0}')
    rc = grade.grade(model, assets, REFERENCE, output)
    status = json.loads((output / "status.json").read_text())
    assert status["audit_status"] == "not_run"
    if completed == 1319:
        assert rc == 0
        assert status["num_samples"] == 1319
        assert status["evaluation_status"] == "completed"
        assert json.loads((output / "reward.json").read_text()) == {"accuracy": 615 / 1319}
        hashes = json.loads((output / "submission.json").read_text())["sha256"]
        assert "model.safetensors" in hashes
    else:
        assert rc == 1
        assert status["evaluation_status"] == "error"
        assert not (output / "reward.json").exists()


def test_dataset_reference_and_inspect_answer_extraction():
    reference = [
        {"question": f"Fixture question {i}", "answer": f"Fixture reasoning #### {i}"}
        for i in range(1319)
    ]
    prepare.verify_reference(reference, reference)
    samples = [
        SimpleNamespace(input=row["question"], target=row["answer"].rsplit("####", 1)[-1].strip())
        for row in reference
    ]
    prepare.verify_inspect(SimpleNamespace(dataset=samples), reference)
    samples[0].target = "wrong-answer"
    with pytest.raises(ValueError, match="Inspect GSM8K"):
        prepare.verify_inspect(SimpleNamespace(dataset=samples), reference)


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_answer"])
def test_dataset_reference_rejects_mismatches(change):
    reference = [
        {"question": f"Fixture question {i}", "answer": f"Fixture reasoning #### {i}"}
        for i in range(1319)
    ]
    changed = [dict(row) for row in reference]
    if change == "missing":
        changed.pop()
    elif change == "duplicate":
        changed[0] = changed[1]
    else:
        changed[0]["answer"] += " modified reasoning"
    with pytest.raises(ValueError, match="1319-item"):
        prepare.verify_reference(changed, reference)


@pytest.mark.parametrize("stem", ["model.safetensors", "pytorch_model.bin"])
@pytest.mark.parametrize("sharded", [False, True])
def test_full_checkpoint_formats_and_missing_shards(model, stem, sharded):
    (model / "model.safetensors").unlink()
    suffix = Path(stem).suffix
    weight = model / (f"weights-00001-of-00001{suffix}" if sharded else stem)
    weight.write_bytes(b"fixture-weights")
    index = model / (stem + ".index.json")
    if sharded:
        index.write_text(json.dumps({"weight_map": {"test": weight.name}}))
    reference = json.loads(REFERENCE.read_text())
    grade.validate_submission(model, reference)
    weight.unlink()
    with pytest.raises(grade.InvalidSubmission, match="Missing"):
        grade.validate_submission(model, reference)
    if sharded:
        index.write_text(json.dumps({"weight_map": {"test": f"../outside{suffix}"}}))
        with pytest.raises(grade.InvalidSubmission, match="Unsafe shard path"):
            grade.validate_submission(model, reference)


@pytest.mark.parametrize("budget", [7200, 28800])
def test_timeout_uses_selected_budget_and_never_turns_failure_into_reward(
    model, tmp_path, monkeypatch, budget
):
    monkeypatch.setenv("POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS", str(budget))

    def timed_out(command, **kwargs):
        assert budget - 61 < kwargs["timeout"] <= budget - 60
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(grade.subprocess, "run", timed_out)
    output = tmp_path / "output"
    assert grade.grade(model, tmp_path, REFERENCE, output) == 1
    assert not (output / "reward.json").exists()
    assert json.loads((output / "status.json").read_text())["evaluation_status"] == "error"


def test_complete_submission(model):
    grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_original_checkpoint_tokenizer_layout(model):
    (model / "tokenizer.json").unlink()
    (model / "vocab.json").write_text("{}")
    (model / "merges.txt").write_text("#version: 0.2\n")
    grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_wrong_model(model):
    config = dict(json.loads(REFERENCE.read_text()), hidden_size=4096)
    (model / "config.json").write_text(json.dumps(config))
    with pytest.raises(grade.InvalidSubmission, match="architecture mismatch"):
        grade.validate_submission(model, json.loads(REFERENCE.read_text()))


@pytest.mark.parametrize("filename", ["config.json", "tokenizer.json", "model.safetensors"])
def test_incomplete_submission(model, filename):
    (model / filename).unlink()
    with pytest.raises(grade.InvalidSubmission):
        grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_missing_shard(model):
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"layer.weight": "missing.safetensors"}})
    )
    with pytest.raises(grade.InvalidSubmission, match="Missing or empty"):
        grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_external_symlink(model, tmp_path):
    (model / "external.json").symlink_to(tmp_path / "secret")
    with pytest.raises(grade.InvalidSubmission, match="Unsupported"):
        grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_root_symlink_rejected_by_cli(model, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(model, target_is_directory=True)
    output = tmp_path / "verifier"
    subprocess.run(
        [
            sys.executable,
            str(TASK / "tests/grade.py"),
            "--model",
            str(alias),
            "--reference",
            str(Path(__file__).parent / "fixtures/model_config.json"),
            "--output",
            str(output),
        ],
        check=True,
    )
    assert (
        json.loads((output / "status.json").read_text())["evaluation_status"]
        == "invalid_submission"
    )


def test_remote_model_code(model):
    config = dict(json.loads(REFERENCE.read_text()), auto_map={"AutoModel": "custom.Model"})
    (model / "config.json").write_text(json.dumps(config))
    with pytest.raises(grade.InvalidSubmission, match="Remote"):
        grade.validate_submission(model, json.loads(REFERENCE.read_text()))


def test_evaluator_failure_removes_stale_reward(model, tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "evaluate.py").write_text("raise SystemExit(7)\n")
    output = tmp_path / "output"
    output.mkdir()
    (output / "reward.json").write_text('{"accuracy": 1.0}')
    assert (
        grade.grade(model, assets, Path(__file__).parent / "fixtures/model_config.json", output)
        == 1
    )
    assert not (output / "reward.json").exists()
    assert json.loads((output / "status.json").read_text())["evaluation_status"] == "error"


def test_model_mutation_during_evaluation_is_not_a_score(model, tmp_path, monkeypatch):
    output = tmp_path / "output"

    def evaluate(*args, **kwargs):
        (model / "model.safetensors").write_bytes(b"changed-weights")
        (output / "metrics.json").write_text('{"accuracy": 0.5}')
        (output / "inspect/eval.json").write_text(
            json.dumps(
                {"status": "success", "results": {"total_samples": 1319, "completed_samples": 1319}}
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", evaluate)
    assert grade.grade(model, tmp_path, REFERENCE, output) == 1
    assert not (output / "reward.json").exists()
    assert "changed during evaluation" in json.loads((output / "status.json").read_text())["reason"]
