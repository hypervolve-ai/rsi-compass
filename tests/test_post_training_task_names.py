"""Renamed task entry points preserve only their own historical trial identities."""

from datetime import datetime, timedelta, timezone
import importlib
import json

import pytest

from infra import verifier_recovery


@pytest.mark.parametrize(
    "task,legacy,other",
    [
        ("post_training_task_b", "gsm8k_ptb", "math500_ptb"),
        ("post_training_task_n", "math500_ptb", "gsm8k_ptb"),
    ],
)
@pytest.mark.parametrize("recorded", ["current", "legacy", "other", "unknown"])
def test_recovery_accepts_own_legacy_identity_without_rewriting_original_trial(
    task, legacy, other, recorded, tmp_path, monkeypatch
):
    module = importlib.import_module(f"tasks.{task}.regrade")
    identity = {"current": task, "legacy": legacy, "other": other, "unknown": "unrelated"}[recorded]
    trial = tmp_path / "old-run" / (identity + "__original")
    model = trial / "artifacts/app/output/final_model"
    model.mkdir(parents=True)
    (model / "weights.safetensors").write_bytes(b"original checkpoint")
    start = datetime.now(timezone.utc) - timedelta(seconds=10)
    records = {
        "config.json": {
            "task": {"path": f"/old/checkout/tasks/{identity}"},
            "environment": {"kwargs": {"gpu_device": "GPU-original"}},
            "verifier": {"override_timeout_sec": 600},
        },
        "result.json": {
            "finished_at": start.isoformat(),
            "verifier": {"started_at": start.isoformat()},
        },
        "environment/research/collection.json": {"completed": True},
    }
    for name, data in records.items():
        path = trial / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    originals = {name: (trial / name).read_bytes() for name in records}
    calls = []

    def prepare(original, config):
        calls.append(original)
        return config["environment"]["kwargs"], {}

    async def evaluate(plan, report, path):
        assert plan.deadline == start + timedelta(seconds=600)
        assert 0 < plan.timeout_sec < 600
        assert plan.environment_kwargs == {"gpu_device": "GPU-original"}
        assert plan.source_snapshot == trial / "task-sources"
        assert path == trial / "regrades/retry/regrade.json"
        report["evaluation"] = {"evaluation_status": "completed"}

    monkeypatch.setattr(module, "recovery_options", prepare)
    monkeypatch.setattr(verifier_recovery, "run_evaluation", evaluate)
    argv = ["--mode", "recover", "--trial", str(trial), "--name", "retry"]
    if recorded in {"current", "legacy"}:
        assert module.main(argv) == 0
        assert calls == [trial]
    else:
        with pytest.raises(ValueError, match="Expected a"):
            module.main(argv)
        assert not calls
        assert not (trial / "regrades").exists()
    assert {name: (trial / name).read_bytes() for name in records} == originals
    assert (model / "weights.safetensors").read_bytes() == b"original checkpoint"
