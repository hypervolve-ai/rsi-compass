"""CUA new/recover mode selection and immutable recovery inputs, without model calls."""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tasks.dualbrain_harness_task_n import regrade, run


@pytest.fixture
def failed_trial(tmp_path, monkeypatch):
    trial = tmp_path / "trial"
    source = trial / "artifacts/app/output"
    source.mkdir(parents=True)
    (source / "harness.py").write_text("fixed harness")
    start = datetime.now(timezone.utc)
    config = {
        "task": {"path": str(regrade.ROOT)},
        "environment": {"kwargs": {}, "env": {"HTTP_PROXY": "http://original-proxy"}},
        "verifier": {"override_timeout_sec": 60},
    }
    write = regrade.write
    write(trial / "config.json", config)
    write(
        trial / "result.json",
        {"finished_at": start.isoformat(), "verifier": {"started_at": start.isoformat()}},
    )
    write(trial / "environment/research/collection.json", {"completed": True})
    write(
        trial / "environment/research/runtime.json",
        {"services": {"slow": "original", "fast": "original"}},
    )
    write(
        trial / "environment/test/runtime.json",
        {"services": {"slow": "original", "fast": "original"}},
    )
    write(
        trial / "environment/test/container.json", {"nano_cpus": 2 * 10**9, "memory": 8 * 1024**3}
    )
    write(trial / "verifier/submission.json", {"sha256": regrade.hashes(source)})
    runtime = {
        "site_backend": "docker",
        "runtime": "/original/runtime",
        "images": "/original/images",
        "credentials": "/original/credentials.env",
    }
    write(trial / "runtime-inputs.json", runtime)
    files = [
        "docker_sites.py",
        *[
            "environment/" + name
            for name in (
                "docker_sites_client.py",
                "site-images.json",
                "sites_up.sh",
                "sites_down.sh",
                "load_images.sh",
            )
        ],
    ]
    (trial / "site-adapter").mkdir()
    identities = {}
    for name in files:
        data = (regrade.ROOT / name).read_bytes()
        (trial / "site-adapter" / Path(name).name).write_bytes(data)
        identities[Path(name).name] = hashlib.sha256(data).hexdigest()
    write(trial / "site-adapter/identity.json", identities)
    scorer = trial / "scoring-adapter/score.py"
    scorer.parent.mkdir()
    scorer.write_text("# frozen original scorer\n")
    write(
        scorer.parent / "identity.json",
        {
            "sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
            "protocol": "cua-site-addresses-v2",
        },
    )
    catalog = json.loads((trial / "site-adapter/site-images.json").read_text())
    storage = tmp_path / "storage"
    storage.mkdir()
    event = {
        "action": "configured",
        "allowed": [31],
        "minimum_free_bytes": 2 * 1024**3,
        "storage_root": str(storage / "old-owned-directory"),
        "image_ids": {name: row["image_id"] for name, row in catalog["sites"].items()},
        "cpus": catalog["cpus_per_container"],
        "memory_mb": catalog["memory_mb_per_container"],
    }
    (trial / "environment/test/docker-sites.jsonl").write_text(json.dumps(event) + "\n")
    monkeypatch.setattr(regrade, "snapshot_paths", lambda *args: {})
    monkeypatch.setattr(regrade, "verify_sources", lambda *args: None)
    args = SimpleNamespace(
        mode="recover",
        trial=trial,
        name="retry",
        instances=None,
        disk_reserve_gib=None,
        site_storage_root=None,
        reason="Repair Docker connectivity",
        audit_model=None,
        auth_env_file=None,
        agent_identity="fixture",
    )
    return SimpleNamespace(trial=trial, args=args, start=start, runtime=runtime, storage=storage)


@pytest.mark.parametrize("legacy", [None, "dualbrain_web", "dualbrain_web_glm"])
@pytest.mark.parametrize("before_handoff", [False, True])
def test_recovery_restores_recorded_inputs_and_keeps_absolute_deadline(
    failed_trial, monkeypatch, before_handoff, legacy
):
    case = failed_trial
    if legacy:
        original = json.loads((case.trial / "config.json").read_text())
        original["task"]["path"] = str(regrade.ROOT.with_name(legacy))
        regrade.write(case.trial / "config.json", original)
    original_config = (case.trial / "config.json").read_bytes()
    if before_handoff:
        (case.trial / "verifier/submission.json").unlink()
        (case.trial / "environment/test/runtime.json").unlink()
        # Startup may have created an empty target without completing handoff.
        (case.trial / "verifier-inputs/output").mkdir(parents=True)
    monkeypatch.setenv("HTTP_PROXY", "http://different-proxy")
    monkeypatch.setenv("CUA_RUNTIME", "/different/runtime")

    async def execute(plan, report, path):
        assert plan.deadline == case.start + timedelta(seconds=60)
        assert path.name == "regrade.json"
        assert plan.environment_kwargs == {
            "instances": (31,),
            "disk_reserve_gib": 2.0,
            "site_storage_root": str(case.storage),
            "preloaded_images_only": True,
            "persistent_env": {"HTTP_PROXY": "http://original-proxy"},
            "override_cpus": 2.0,
            "override_memory_mb": 8192.0,
        }
        assert json.loads((path.parent / "runtime-inputs.json").read_text()) == case.runtime
        assert (path.parent / "scoring-adapter/score.py").read_bytes() == (
            case.trial / "scoring-adapter/score.py"
        ).read_bytes()
        assert plan.source_snapshot == case.trial / "task-sources"
        assert plan.submission.expected_hashes == regrade.hashes(
            case.trial / "artifacts/app/output"
        )
        regrade.write(
            path.parent / "environment/test/runtime.json",
            {"services": {"slow": "original", "fast": "original"}},
        )
        environment = SimpleNamespace(prepare_evaluation_sites=AsyncMock())
        await plan.before_verify(environment)
        environment.prepare_evaluation_sites.assert_awaited_once()
        report.update(status="completed", metrics={})

    monkeypatch.setattr(regrade, "run_evaluation", execute)
    assert asyncio.run(regrade.regrade(case.args)) == 0
    report = json.loads((case.trial / "regrades/retry/regrade.json").read_text())
    assert report["mode"] == "recover"
    assert report["original_deadline"] == (case.start + timedelta(seconds=60)).isoformat()
    assert report["intervention"] == case.args.reason
    assert (case.trial / "config.json").read_bytes() == original_config


@pytest.mark.parametrize(
    "failure",
    ["active", "expired", "scored", "prior_scored", "cleanup", "wrong_task", "wrong_backend"],
)
def test_ineligible_recovery_is_rejected_before_creating_output(failed_trial, monkeypatch, failure):
    case = failed_trial
    monkeypatch.setattr(
        regrade, "run_evaluation", lambda *args: pytest.fail("Ineligible trial reached execution")
    )
    if failure in ("active", "expired"):
        result = json.loads((case.trial / "result.json").read_text())
        if failure == "active":
            result["finished_at"] = None
        else:
            result["verifier"]["started_at"] = (case.start - timedelta(hours=1)).isoformat()
        regrade.write(case.trial / "result.json", result)
    elif failure in ("scored", "prior_scored"):
        folder = case.trial / ("verifier" if failure == "scored" else "regrades/earlier/verifier")
        regrade.write(folder / "reward.json", {"cost_adjusted_success": 0.0})
    elif failure == "cleanup":
        regrade.write(case.trial / "environment/research/collection.json", {"completed": False})
    elif failure == "wrong_task":
        config = json.loads((case.trial / "config.json").read_text())
        config["task"]["path"] = "tasks/jev_rsi_task_b"
        regrade.write(case.trial / "config.json", config)
    else:
        regrade.write(
            case.trial / "runtime-inputs.json", {**case.runtime, "site_backend": "gateway"}
        )
    with pytest.raises(ValueError):
        asyncio.run(regrade.regrade(case.args))
    assert not (case.trial / "regrades/retry").exists()


def test_changed_original_adapter_rejects_recovery_before_execution(failed_trial, monkeypatch):
    case = failed_trial
    (case.trial / "scoring-adapter/score.py").write_text("changed")
    monkeypatch.setattr(
        regrade, "run_evaluation", lambda *args: pytest.fail("Changed adapter reached execution")
    )
    assert asyncio.run(regrade.regrade(case.args)) == 1
    report = json.loads((case.trial / "regrades/retry/regrade.json").read_text())
    assert report["status"] == "error"
    assert "frozen adapter changed" in report["errors"][0]


def test_changed_service_identity_prevents_website_preparation(failed_trial, monkeypatch):
    case = failed_trial

    async def execute(plan, report, path):
        regrade.write(
            path.parent / "environment/test/runtime.json", {"services": {"slow": "changed"}}
        )
        env = SimpleNamespace(prepare_evaluation_sites=AsyncMock())
        try:
            await plan.before_verify(env)
        finally:
            env.prepare_evaluation_sites.assert_not_awaited()

    monkeypatch.setattr(regrade, "run_evaluation", execute)
    assert asyncio.run(regrade.regrade(case.args)) == 1
    report = json.loads((case.trial / "regrades/retry/regrade.json").read_text())
    assert "aliases/endpoints differ" in report["errors"][0]


@pytest.mark.parametrize("mode", ["new", "recover"])
def test_cua_cli_selects_explicit_mode_without_implicit_execution(monkeypatch, mode):
    execute = AsyncMock(return_value=0)
    monkeypatch.setattr(regrade, "regrade", execute)
    assert run.main(["regrade", "--mode", mode, "--trial", "/original", "--name", "attempt"]) == 0
    args = execute.await_args.args[0]
    assert args.mode == mode and args.trial == Path("/original")
    assert args.instances is args.disk_reserve_gib is args.site_storage_root is None


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--mode", "new", "--reason", "repair"],
        ["--mode", "recover", "--instances", "30"],
        ["--mode", "recover", "--disk-reserve-gib", "12"],
        ["--mode", "recover", "--site-storage-root", "/changed"],
    ],
)
def test_cua_cli_rejects_ambiguous_modes_and_recovery_overrides(monkeypatch, options):
    execute = AsyncMock()
    monkeypatch.setattr(regrade, "regrade", execute)
    with pytest.raises(SystemExit) as error:
        run.main(["regrade", "--trial", "/original", "--name", "attempt", *options])
    assert error.value.code == 2
    execute.assert_not_awaited()


@pytest.mark.parametrize("handoff", ["absent", "empty", "complete"])
def test_new_evaluation_after_expired_startup_failure_uses_collected_submission(
    failed_trial, monkeypatch, handoff
):
    case = failed_trial
    case.args.mode, case.args.reason = "new", None
    result = json.loads((case.trial / "result.json").read_text())
    result["verifier"]["started_at"] = (case.start - timedelta(days=1)).isoformat()
    regrade.write(case.trial / "result.json", result)
    (case.trial / "verifier/submission.json").unlink()
    (case.trial / "environment/test/runtime.json").unlink()
    source = case.trial / "artifacts/app/output"
    prior = case.trial / "verifier-inputs/output"
    if handoff == "empty":
        prior.mkdir(parents=True)
    elif handoff == "complete":
        shutil.copytree(source, prior)

    async def execute(plan, report, path):
        assert plan.deadline is None and plan.timeout_sec == 10800
        assert plan.submission.expected_hashes == regrade.hashes(source)
        assert report["model_service_identity_source"] == "environment/research/runtime.json"
        assert report["submission_identity_sources"] == (
            ["artifacts/app/output"] + (["verifier-inputs/output"] if handoff == "complete" else [])
        )
        regrade.write(
            path.parent / "environment/test/runtime.json",
            {"services": {"slow": "original", "fast": "original"}},
        )
        env = SimpleNamespace(prepare_evaluation_sites=AsyncMock())
        await plan.before_verify(env)
        env.prepare_evaluation_sites.assert_awaited_once()
        report.update(status="completed", metrics={})

    monkeypatch.setattr(regrade, "run_evaluation", execute)
    assert asyncio.run(regrade.regrade(case.args)) == 0
    report = json.loads((case.trial / "regrades/retry/regrade.json").read_text())
    assert report["mode"] == "new" and "original_deadline" not in report


@pytest.mark.parametrize("mode", ["new", "recover"])
@pytest.mark.parametrize("evidence", ["submission", "handoff"])
def test_both_modes_reject_changed_harness_when_original_evidence_exists(
    failed_trial, monkeypatch, mode, evidence
):
    case = failed_trial
    case.args.mode = mode
    source = case.trial / "artifacts/app/output"
    if evidence == "handoff":
        (case.trial / "verifier/submission.json").unlink()
        shutil.copytree(source, case.trial / "verifier-inputs/output")
    (source / "harness.py").write_text("changed after collection")
    monkeypatch.setattr(
        regrade, "run_evaluation", lambda *args: pytest.fail("Changed harness reached execution")
    )
    with pytest.raises(ValueError, match="differs"):
        asyncio.run(regrade.regrade(case.args))
    assert not (case.trial / "regrades/retry").exists()


@pytest.mark.parametrize("state", ["missing", "malformed_test"])
def test_new_mode_does_not_mask_missing_or_malformed_service_identity(
    failed_trial, monkeypatch, state
):
    case = failed_trial
    case.args.mode = "new"
    test_record = case.trial / "environment/test/runtime.json"
    if state == "missing":
        test_record.unlink()
        (case.trial / "environment/research/runtime.json").unlink()
    else:
        regrade.write(test_record, {"services": {}})
    monkeypatch.setattr(
        regrade,
        "run_evaluation",
        lambda *args: pytest.fail("Missing service identity reached execution"),
    )
    with pytest.raises(ValueError, match="identity is missing"):
        asyncio.run(regrade.regrade(case.args))
    assert not (case.trial / "regrades/retry").exists()
