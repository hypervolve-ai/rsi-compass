"""Invalid PTB checkpoints retain identity without reading rejected filesystem entries."""

import importlib.util
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=["post_training_task_b", "post_training_task_n"])
def grader(request):
    spec = importlib.util.spec_from_file_location(
        request.param + "_receipt", ROOT / "tasks" / request.param / "tests/grade.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("kind", ["missing", "missing_config", "root_link", "file_link", "fifo"])
def test_invalid_submission_receipt_never_reads_rejected_entries(
    grader, kind, tmp_path, monkeypatch
):
    model = tmp_path / "model"
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "not-submitted"
    secret.write_text("must never be read")
    if kind == "root_link":
        model.symlink_to(outside, target_is_directory=True)
    elif kind != "missing":
        model.mkdir()
        (model / "weights.bin").write_bytes(b"incomplete checkpoint")
        if kind == "file_link":
            (model / "foreign").symlink_to(secret)
        elif kind == "fifo":
            os.mkfifo(model / "pipe")
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path == secret or path.name in ("foreign", "pipe", "not-submitted"):
            pytest.fail("Rejected entry was read")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    out = tmp_path / "verifier"
    assert grader.grade(model, tmp_path, ROOT / "tests/fixtures/model_config.json", out) == 0
    assert (
        json.loads((out / "status.json").read_text())["evaluation_status"] == "invalid_submission"
    )
    assert json.loads((out / "reward.json").read_text()) == {"accuracy": 0.0}
    identity = json.loads((out / "submission.json").read_text())["sha256"]
    assert set(identity) == (set() if kind in ("missing", "root_link") else {"weights.bin"})


def test_identity_read_failure_is_not_scored_as_invalid_zero(grader, tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    out = tmp_path / "verifier"
    out.mkdir()
    (out / "reward.json").write_text('{"accuracy": 1.0}')

    def unreadable(*args):
        raise PermissionError("Cannot read checkpoint")

    monkeypatch.setattr(grader, "model_hashes", unreadable)
    assert grader.grade(model, tmp_path, ROOT / "tests/fixtures/model_config.json", out) == 1
    assert json.loads((out / "status.json").read_text())["evaluation_status"] == "error"
    assert not (out / "reward.json").exists()
