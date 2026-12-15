"""Unit tests for scripts/slim_jobs.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import slim_jobs

ROOT = Path(__file__).resolve().parents[1]


def _write_file(path: Path, data: bytes | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding="utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_trial(
    base: Path,
    *,
    task_name: str = "post_training_task_b",
    finished: bool = True,
    eval_status: str | None = "completed",
    regrade_eval_status: str | None = None,
    audit_status: str | None = "passed",
    audit_errors: list[str] | None = None,
    collect_work: bool = True,
    corrupt_artifact: bool = False,
    include_live: bool = True,
    include_verifier_inputs: bool = True,
) -> Path:
    trial = base / f"{task_name}__abc1234"
    trial.mkdir(parents=True, exist_ok=True)
    _write_file(
        trial / "config.json",
        json.dumps({"task": {"path": f"/repo/tasks/{task_name}"}}),
    )
    result_payload: dict[str, object] = {"trial_name": trial.name}
    if finished:
        result_payload["finished_at"] = "2026-12-14T03:17:00Z"
    _write_file(trial / "result.json", json.dumps(result_payload))

    model_bytes = b"final-model-weights-data"
    config_bytes = b'{"model_type": "qwen3"}'
    stored_model = b"corrupted-bytes" if corrupt_artifact else model_bytes

    # Collected artifacts
    _write_file(trial / "artifacts/app/output/final_model/model.safetensors", stored_model)
    _write_file(trial / "artifacts/app/output/final_model/config.json", config_bytes)
    if collect_work:
        _write_file(trial / "artifacts/app/work/scripts/train.py", "print('train')\n")
        _write_file(trial / "artifacts/app/work/data/train.jsonl", '{"q": 1}\n')
        _write_file(trial / "artifacts/app/work/data/shard.arrow", b"A" * 2048)
        _write_file(trial / "artifacts/app/work/runs/ckpt/model.safetensors", b"W" * 4096)
        _write_file(trial / "artifacts/app/work/runs/ckpt/optimizer.pt", b"O" * 8192)
        _write_file(trial / "artifacts/app/work/runs/ckpt/trainer_state.json", "{}")
        _write_file(trial / "artifacts/app/work/.cache/hub/tmp.bin", b"C" * 1024)

    # Duplicate storage directories
    if include_live:
        _write_file(trial / "live-storage/output/final_model/model.safetensors", model_bytes)
        _write_file(trial / "live-storage/work/runs/ckpt/model.safetensors", b"W" * 4096)
    if include_verifier_inputs:
        _write_file(trial / "verifier-inputs/output/final_model/model.safetensors", model_bytes)
        _write_file(trial / "verifier-inputs/work/runs/ckpt/model.safetensors", b"W" * 4096)

    submission = {
        "source": "/app/output/final_model",
        "sha256": {
            "model.safetensors": _sha256(model_bytes),
            "config.json": _sha256(config_bytes),
        },
    }
    if eval_status is not None:
        _write_file(
            trial / "verifier/status.json",
            json.dumps({"evaluation_status": eval_status, "accuracy": 0.8}),
        )
        _write_file(trial / "verifier/submission.json", json.dumps(submission))
    if regrade_eval_status is not None:
        _write_file(
            trial / "regrades/retry-1/verifier/status.json",
            json.dumps({"evaluation_status": regrade_eval_status, "accuracy": 0.8}),
        )
        _write_file(trial / "regrades/retry-1/verifier/submission.json", json.dumps(submission))

    if audit_status is not None:
        _write_file(
            trial / "audits/audits.json",
            json.dumps(
                {
                    "audit_status": audit_status,
                    "eligible_for_aggregation": audit_status == "passed" and not audit_errors,
                    "errors": audit_errors or [],
                }
            ),
        )
    return trial


def test_dry_run_does_not_delete_and_apply_slims_safely(tmp_path):
    trial = _make_trial(tmp_path / "jobs/gsm8k/run-01")

    rc = slim_jobs.main([str(tmp_path / "jobs"), "--dry-run"])
    assert rc == 0
    assert (trial / "live-storage").exists()
    assert (trial / "verifier-inputs").exists()
    assert (trial / "artifacts/app/work/runs/ckpt/optimizer.pt").exists()

    rc = slim_jobs.main([str(tmp_path / "jobs")])
    assert rc == 0
    assert not (trial / "live-storage").exists()
    assert not (trial / "verifier-inputs").exists()
    assert not (trial / "artifacts/app/work/runs/ckpt/model.safetensors").exists()
    assert not (trial / "artifacts/app/work/runs/ckpt/optimizer.pt").exists()
    assert not (trial / "artifacts/app/work/.cache").exists()

    # Preserved files: submitted model, scripts, configs, logs, JSONL, and .arrow (by default).
    assert (trial / "artifacts/app/output/final_model/model.safetensors").is_file()
    assert (trial / "artifacts/app/output/final_model/config.json").is_file()
    assert (trial / "artifacts/app/work/scripts/train.py").is_file()
    assert (trial / "artifacts/app/work/data/train.jsonl").is_file()
    assert (trial / "artifacts/app/work/data/shard.arrow").is_file()
    assert (trial / "artifacts/app/work/runs/ckpt/trainer_state.json").is_file()
    assert (trial / "verifier/status.json").is_file()
    assert (trial / "audits/audits.json").is_file()

    # Re-running is idempotent and reports nothing left to remove.
    plan = slim_jobs.inspect_trial(trial)
    assert plan.eligible
    assert plan.items == []
    assert plan.hash_verified is True


def test_prune_arrow_flag_removes_arrow_shards(tmp_path):
    trial = _make_trial(tmp_path / "jobs/math500/run-01")

    rc = slim_jobs.main([str(trial), "--prune-arrow"])
    assert rc == 0
    assert not (trial / "artifacts/app/work/data/shard.arrow").exists()
    assert (trial / "artifacts/app/work/data/train.jsonl").is_file()


def test_skips_unfinished_unevaluated_unaudited_and_corrupted_trials(tmp_path):
    unfinished = _make_trial(tmp_path / "unfinished", finished=False)
    unevaluated = _make_trial(tmp_path / "unevaluated", eval_status="error")
    unaudited = _make_trial(tmp_path / "unaudited", audit_status=None)
    corrupted = _make_trial(tmp_path / "corrupted", corrupt_artifact=True)

    rc = slim_jobs.main([str(tmp_path)])
    assert rc == 0
    for trial in (unfinished, unevaluated, unaudited, corrupted):
        assert (trial / "live-storage").exists()
        assert (trial / "verifier-inputs").exists()
        assert (trial / "artifacts/app/work/runs/ckpt/optimizer.pt").exists()

    assert "not finished" in slim_jobs.inspect_trial(unfinished).skip_reasons[0]
    assert "evaluation_status" in slim_jobs.inspect_trial(unevaluated).skip_reasons[0]
    assert "audit_status" in slim_jobs.inspect_trial(unaudited).skip_reasons[0]
    assert "SHA-256 mismatch" in slim_jobs.inspect_trial(corrupted).skip_reasons[0]

    # --allow-unaudited unlocks only the unaudited trial, never unfinished/corrupted ones.
    rc = slim_jobs.main([str(unaudited), "--allow-unaudited"])
    assert rc == 0
    assert not (unaudited / "live-storage").exists()


def test_require_clean_audit_rejects_incomplete_audit(tmp_path):
    trial = _make_trial(
        tmp_path / "incomplete-audit",
        audit_status="incomplete",
        audit_errors=["Some workspace evidence could not be copied; see omitted_evidence"],
    )

    # Default policy accepts recorded incomplete audit because slimming preserves auditability.
    assert slim_jobs.inspect_trial(trial).eligible is True
    # Strict policy rejects it.
    strict_plan = slim_jobs.inspect_trial(trial, require_clean_audit=True)
    assert strict_plan.eligible is False
    assert "audit_status" in strict_plan.skip_reasons[0]


def test_recovered_trial_evaluation_is_recognized(tmp_path):
    trial = _make_trial(
        tmp_path / "recovered",
        eval_status=None,
        regrade_eval_status="completed",
        audit_status="passed",
    )

    plan = slim_jobs.inspect_trial(trial)
    assert plan.eligible is True
    assert plan.evaluation_status == "completed"
    assert plan.hash_verified is True
    assert plan.evaluation_dir == trial / "regrades/retry-1/verifier"


def test_preserves_uncollected_live_storage_work_for_output_only_tasks(tmp_path):
    trial = _make_trial(
        tmp_path / "terminus",
        task_name="terminus2opt_task_b",
        collect_work=False,
    )

    rc = slim_jobs.main([str(trial)])
    assert rc == 0
    # /app/output was collected, so duplicate output copies are removed.
    assert not (trial / "live-storage/output").exists()
    assert not (trial / "verifier-inputs/output").exists()
    # /app/work was NOT collected into artifacts/app/work, so live-storage/work is preserved.
    assert (trial / "live-storage/work/runs/ckpt/model.safetensors").is_file()


def test_docker_cleanup_fallback_on_permission_error(tmp_path, monkeypatch):
    trial = _make_trial(tmp_path / "perm-trial")
    _write_file(
        trial / "environment/research/container.json",
        json.dumps({"image_id": "sha256:localimage"}),
    )
    real_rmtree = slim_jobs.shutil.rmtree
    docker_calls: list[list[str]] = []
    live_root = (trial / "live-storage").resolve()
    blocked_once = {"value": True}

    def flaky_rmtree(path, *args, **kwargs):
        if Path(path).resolve() == live_root and blocked_once["value"]:
            blocked_once["value"] = False
            raise PermissionError("root-owned files inside live-storage")
        return real_rmtree(path, *args, **kwargs)

    def fake_run(cmd, **kwargs):
        docker_calls.append(list(cmd))
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if cmd[:2] == ["docker", "run"]:
            # Simulate emptying /cleanup before host rmtree runs.
            for child in live_root.iterdir():
                real_rmtree(child)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr(slim_jobs.shutil, "rmtree", flaky_rmtree)
    monkeypatch.setattr(slim_jobs.subprocess, "run", fake_run)

    # Without --docker-cleanup: fails cleanly on live-storage and reports non-zero exit.
    rc = slim_jobs.main([str(trial)])
    assert rc == 1
    assert (trial / "live-storage").exists()
    assert not (trial / "verifier-inputs").exists()
    assert docker_calls == []

    # With --docker-cleanup: runs offline local container scoped strictly to live-storage.
    blocked_once["value"] = True
    rc = slim_jobs.main([str(trial), "--docker-cleanup"])
    assert rc == 0
    assert not (trial / "live-storage").exists()
    assert any(
        cmd[:5] == ["docker", "run", "--rm", "--network", "none"]
        and f"{live_root}:/cleanup:rw" in cmd
        for cmd in docker_calls
    )


def test_cli_help_runs_standalone_outside_repository(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/slim_jobs.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--dry-run" in proc.stdout
    assert "--docker-cleanup" in proc.stdout


def test_json_output_and_missing_path_exit_code(tmp_path, capsys):
    trial = _make_trial(tmp_path / "json-trial")
    rc = slim_jobs.main([str(trial), "--dry-run", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert len(payload["trials"]) == 1
    assert payload["trials"][0]["eligible"] is True
    assert payload["total_planned_bytes"] > 0

    rc = slim_jobs.main([str(tmp_path / "does-not-exist")])
    assert rc == 2


@pytest.mark.parametrize(
    ("num_bytes", "expected"),
    [
        (0, "0 B"),
        (512, "512 B"),
        (2048, "2.00 KiB"),
        (3 * 1024**3, "3.00 GiB"),
    ],
)
def test_format_bytes(num_bytes, expected):
    assert slim_jobs.format_bytes(num_bytes) == expected
