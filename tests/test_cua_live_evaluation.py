"""Live re-evaluation controls without websites, model calls or external data."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from tasks.dualbrain_harness_task_n import regrade
from tasks.dualbrain_harness_task_n.environment import CUAEnvironment


@pytest.mark.parametrize("values", [[], [0], [34], [30, 30], [True], ["30"]])
def test_live_evaluation_rejects_invalid_instance_sets(values):
    with pytest.raises(ValueError):
        regrade.checked_instances(values)


def test_single_suite_overlay_and_host_allowlist_are_narrowed(tmp_path, monkeypatch):
    task = Task(regrade.ROOT)
    env = CUAEnvironment(
        environment_dir=task.paths.tests_dir,
        environment_name="cua-live-contract",
        session_id="cua-live-contract",
        trial_paths=TrialPaths(tmp_path),
        task_env_config=task.config.verifier.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
        instances=[30],
        disk_reserve_gib=2,
    )
    values = env._runtime_overlay()["services"]["main"]["environment"]
    assert values["HIDDEN_INSTANCES"] == values["CUA_ALLOWED"] == "30"

    def configure(main):
        assert main == "main-id"
        assert env._site_manager.allowed == (30,)
        assert env._site_manager.minimum_free_bytes == 2 * 1024**3

    env._site_manager = SimpleNamespace(
        allowed=(30, 31, 32, 33), minimum_free_bytes=12 * 1024**3, configure=configure
    )
    monkeypatch.setattr(
        env, "exec", AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="{}"))
    )
    monkeypatch.setattr(
        env,
        "_run_docker_compose_command",
        AsyncMock(return_value=SimpleNamespace(stdout="main-id")),
    )
    monkeypatch.setattr(env, "_ensure_site_images", AsyncMock())
    asyncio.run(env._check_runtime(tmp_path))


def test_lower_disk_reserve_does_not_allow_missing_or_changed_images():
    env = object.__new__(CUAEnvironment)
    env.preloaded_images_only = True
    env._site_catalog = {"sites": {"site": {"image_id": "expected"}}}
    env._site_manager = SimpleNamespace(main="owned")
    env.evaluation_disk_reserve = 2 * 1024**3
    env._site_backend = SimpleNamespace(
        docker=lambda *a: SimpleNamespace(stdout=json.dumps([{"Id": "wrong"}])),
        available_bytes=lambda *a: 100 * 1024**3,
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        asyncio.run(env._ensure_site_images())
    env._site_backend.docker = lambda *a: SimpleNamespace(stdout=json.dumps([{"Id": "expected"}]))
    env._site_backend.available_bytes = lambda *a: 1 * 1024**3
    with pytest.raises(RuntimeError, match="recorded evaluation reserve"):
        asyncio.run(env._ensure_site_images())


def test_live_evaluation_rejects_mutated_source_submission_before_environment_start(tmp_path):
    trial = tmp_path / "trial"
    for d in ["environment/research", "verifier", "artifacts/app/output/harness"]:
        (trial / d).mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"finished_at": "2026-11-24T00:00:00Z"}))
    (trial / "environment/research/collection.json").write_text('{"completed":true}')
    (trial / "verifier/submission.json").write_text('{"sha256":{}}')
    (trial / "artifacts/app/output/harness/harness.py").write_text("changed")
    args = SimpleNamespace(
        mode="new", trial=trial, instances=[30], disk_reserve_gib=None, site_storage_root=None
    )
    with pytest.raises(ValueError, match="differs from the original"):
        asyncio.run(regrade.regrade(args))


def test_disk_watchdog_cleans_owned_processes_and_never_returns_a_score(tmp_path, monkeypatch):
    from threading import Event

    env = SimpleNamespace(
        _site_backend=SimpleNamespace(available_bytes=lambda *a: 512 * 1024**2),
        _site_manager=SimpleNamespace(
            main="owned-main", closing=Event(), cleanup=lambda **kwargs: None
        ),
        exec=AsyncMock(),
        COLLECT_COMMAND="trusted collection",
    )

    async def operation():
        await asyncio.Event().wait()

    original_wait = asyncio.wait

    async def fast_wait(tasks, timeout):
        return await original_wait(tasks, timeout=0.001)

    monkeypatch.setattr(regrade.asyncio, "wait", fast_wait)
    with pytest.raises(RuntimeError, match="below 1 GiB"):
        asyncio.run(regrade.guarded(env, operation(), tmp_path))
    env.exec.assert_awaited_once_with(command="trusted collection", timeout_sec=200, user="root")
    assert env._site_manager.closing.is_set()
    assert json.loads((tmp_path / "disk-abort.json").read_text())["threshold_bytes"] == 1024**3


@pytest.mark.parametrize(
    "invalid,audit_result", [(False, 0), (False, 1), (False, "missing"), (True, None)]
)
def test_cua_common_plan_retains_services_scoring_and_audit_exit(
    tmp_path, monkeypatch, invalid, audit_result
):
    """Exercise CUA orchestration without a model call; common execution is tested separately."""
    trial = tmp_path / "original"
    for folder in ("environment/research", "environment/test", "verifier", "artifacts/app/output"):
        (trial / folder).mkdir(parents=True)
    (trial / "artifacts/app/output/harness.py").write_text("fixed harness")
    identity = regrade.hashes(trial / "artifacts/app/output")
    regrade.write(trial / "result.json", {"finished_at": "2026-11-24T00:00:00Z"})
    regrade.write(trial / "environment/research/collection.json", {"completed": True})
    regrade.write(trial / "verifier/submission.json", {"sha256": identity})
    regrade.write(
        trial / "environment/test/runtime.json",
        {"services": {"slow_model": "selected-slow", "fast_model": "selected-fast"}},
    )
    monkeypatch.setattr(regrade, "snapshot_paths", lambda *args: {})
    monkeypatch.setattr(regrade, "verify_sources", lambda *args: None)
    coverage = []
    monkeypatch.setattr(regrade, "validate_complete", lambda *args, **kwargs: coverage.append(args))

    async def run(plan, report, path):
        assert plan.environment_class is CUAEnvironment
        assert plan.environment_kwargs["instances"] == (30,)
        assert plan.environment_kwargs["service_models"] == {
            "SLOW_BRAIN_MODEL": "selected-slow",
            "JEV_MODEL": "selected-fast",
        }
        assert plan.environment_kwargs["preloaded_images_only"] is True
        assert plan.timeout_sec == 10800 and plan.deadline is None
        assert plan.source_snapshot == trial / "task-sources"
        assert plan.submission.expected_hashes == identity
        assert plan.guard is regrade.guarded
        regrade.write(
            plan.paths.trial_dir / "environment/test/runtime.json",
            {"services": {"slow_model": "selected-slow", "fast_model": "selected-fast"}},
        )
        environment = SimpleNamespace(prepare_evaluation_sites=AsyncMock())
        await plan.before_verify(environment)
        environment.prepare_evaluation_sites.assert_awaited_once()
        regrade.write(
            plan.paths.trial_dir / "task-sources/scorer/hidden/test_45.json",
            {"task_ids": list(range(45))},
        )
        rewards = {regrade.METRIC: 0.0 if invalid else 0.5}
        status = {"evaluation_status": "invalid_submission" if invalid else "completed"}
        regrade.write(
            plan.paths.verifier_dir / "metrics.json",
            {
                "status": "invalid" if invalid else "scored",
                "reward": {"metric": regrade.METRIC, "value": rewards[regrade.METRIC]},
                "metrics": {},
            },
        )
        report.update(plan.validate_result(plan.paths.verifier_dir, status, rewards))
        report["status"] = "completed"

    monkeypatch.setattr(regrade, "run_evaluation", run)

    def audit(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        if audit_result != "missing":
            regrade.write(
                output / "audits.json",
                {
                    "audit_status": "passed" if audit_result == 0 else "incomplete",
                    "eligible_for_aggregation": audit_result == 0,
                },
            )
        return SimpleNamespace(returncode=1 if audit_result == "missing" else audit_result)

    monkeypatch.setattr(regrade.subprocess, "run", audit)
    args = SimpleNamespace(
        mode="new",
        trial=trial,
        instances=[30],
        name="fresh",
        disk_reserve_gib=2,
        site_storage_root=None,
        audit_model="judge" if audit_result is not None else None,
        auth_env_file=None,
        agent_identity="test agent",
    )
    expected_rc = 1 if audit_result in (1, "missing") else 0
    assert asyncio.run(regrade.regrade(args)) == expected_rc
    report = json.loads((trial / "regrades/fresh/regrade.json").read_text())
    assert report["model_service_identity_matches_original"] is True
    assert len(coverage) == (0 if invalid else 1)
    if expected_rc:
        assert report["status"] == "audit_incomplete"
    assert regrade.hashes(trial / "artifacts/app/output") == identity
