"""Exercise the real Harbor Verifier and ArtifactHandler without a model or daemon."""

import asyncio
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import hashlib
import importlib.util
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
from harbor.models.task.config import TaskOS
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.evaluation import (
    EvaluationPlan,
    Submission,
    inventory_hashes,
    run_evaluation,
    write_report,
)
from infra.task_sources import inventory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def evaluation_case(tmp_path):
    source = tmp_path / "submission"
    source.mkdir()
    (source / "model.bin").write_bytes(b"fixed submission")
    expected = inventory_hashes(inventory(source))
    calls, settings = [], {"failure": None}
    remote = tmp_path / "container-logs"
    inputs = tmp_path / "container-inputs"

    class Environment:
        os = TaskOS.LINUX

        def __init__(self, **kwargs):
            settings["environment"] = kwargs
            self.default_user = None

        async def start(self):
            calls.append("start")
            remote.mkdir()
            if settings["failure"] == "startup":
                raise RuntimeError("startup failed")

        @contextmanager
        def with_default_user(self, user):
            self.default_user = user
            try:
                yield
            finally:
                self.default_user = None

        async def empty_dirs(self, dirs, **kwargs):
            calls.append("empty")

        async def upload_dir(self, source_dir, target_dir):
            calls.append("upload")
            shutil.copytree(source_dir, inputs / Path(target_dir).name)

        def is_path_mounted(self, *args):
            return False

        async def exec(self, command, **kwargs):
            if command.startswith("rm -f"):
                for name in ("reward.json", "reward.txt"):
                    (remote / name).unlink(missing_ok=True)
            elif "/tests/test.sh" in command and not command.startswith(("chmod", "test -x")):
                calls.append("score")
                assert (inputs / "output/model.bin").read_bytes() == b"fixed submission"
                settings["user"] = self.default_user
                settings["verifier_env"] = kwargs["env"]
                if settings.get("grader"):
                    rc = settings["grader"].grade(
                        inputs / "output",
                        ROOT / "tests/fixtures",
                        ROOT / "tests/fixtures/model_config.json",
                        remote,
                    )
                    if settings.get("corrupt_receipt"):
                        write_report(remote / "submission.json", {"sha256": {}})
                    return SimpleNamespace(return_code=rc, stdout="", stderr="")
                status = "invalid_submission" if settings["failure"] == "invalid" else "completed"
                write_report(remote / "status.json", {"evaluation_status": status})
                write_report(remote / "submission.json", {"sha256": expected})
                (remote / "trace.txt").write_text("evidence survives failure")
                if settings["failure"] in ("timeout", "cancel"):
                    settings["scoring"].set()
                    await asyncio.Event().wait()
                if settings["failure"] == "source_changed":
                    (source / "model.bin").write_bytes(b"changed")
                if settings["failure"] == "binding":
                    write_report(remote / "submission.json", {"sha256": {}})
                if settings["failure"] != "missing_reward":
                    write_report(
                        remote / "reward.json",
                        {"accuracy": 0.0 if status == "invalid_submission" else 0.5},
                    )
                if settings["failure"] == "exit":
                    return SimpleNamespace(
                        return_code=7, stdout="failed after reward", stderr="bad command"
                    )
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def download_dir(self, source_dir, target_dir):
            calls.append("download")
            if settings["failure"] == "download":
                raise OSError("download failed")
            shutil.copytree(remote, target_dir, dirs_exist_ok=True)

        async def stop(self):
            calls.append("stop")
            if settings["failure"] == "cleanup" or settings.get("cleanup_failure"):
                raise RuntimeError("cleanup failed")

    task = Task(ROOT / "tasks/post_training_task_b")
    task.config.verifier.user = "worker"
    plan = EvaluationPlan(
        task=task,
        paths=TrialPaths(tmp_path / "trial"),
        submission=Submission(source, "app/output"),
        environment_class=Environment,
        environment_name="test",
        session_id="test",
        timeout_sec=10,
        verifier_env=lambda remaining: {"REMAINING_SECONDS": str(remaining)},
    )
    report = {}
    path = tmp_path / "evaluation.json"
    return SimpleNamespace(
        plan=plan,
        report=report,
        path=path,
        calls=calls,
        settings=settings,
        run=lambda: run_evaluation(plan, report, path),
    )


@pytest.mark.parametrize("state", [None, "invalid"])
def test_real_harbor_handoff_and_invalid_zero_are_completed(evaluation_case, state):
    case = evaluation_case
    case.settings["failure"] = state
    asyncio.run(case.run())
    saved = json.loads(case.path.read_text())
    assert saved["status"] == "completed"
    assert saved["rewards"] == {"accuracy": 0.0 if state else 0.5}
    assert saved["evaluation"]["evaluation_status"] == (
        "invalid_submission" if state else "completed"
    )
    assert "result" not in saved
    assert saved["cleanup_status"] == "completed"
    assert saved["audit_status"] == "not_run"
    assert "eligible_for_aggregation" not in saved
    assert case.settings["user"] == "worker"
    assert float(case.settings["verifier_env"]["REMAINING_SECONDS"]) == 10
    assert case.calls.index("upload") < case.calls.index("score") < case.calls.index("stop")


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
@pytest.mark.parametrize("corrupt_receipt", [False, True])
def test_real_ptb_invalid_grader_and_shared_runner_agree(evaluation_case, task, corrupt_receipt):
    case = evaluation_case
    spec = importlib.util.spec_from_file_location(
        task + "_invalid_grade", ROOT / "tasks" / task / "tests/grade.py"
    )
    grader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(grader)
    case.plan.task = Task(ROOT / "tasks" / task)
    case.settings.update(grader=grader, corrupt_receipt=corrupt_receipt)
    if corrupt_receipt:
        with pytest.raises(ValueError, match="identity differs"):
            asyncio.run(case.run())
        assert case.report["status"] == "error"
    else:
        asyncio.run(case.run())
        assert case.report["status"] == "completed"
        assert case.report["evaluation"]["evaluation_status"] == "invalid_submission"
        assert case.report["rewards"] == {"accuracy": 0.0}
        assert case.report["submission_binding"] is True
        assert json.loads((case.plan.paths.verifier_dir / "submission.json").read_text())[
            "sha256"
        ] == (inventory_hashes(inventory(case.plan.submission.source)))
    assert case.calls[-1] == "stop"


@pytest.mark.parametrize(
    "failure",
    ["startup", "exit", "missing_reward", "source_changed", "binding", "download", "cleanup"],
)
def test_errors_remain_errors_and_always_clean_up(evaluation_case, failure):
    case = evaluation_case
    case.settings["failure"] = failure
    with pytest.raises(Exception):
        asyncio.run(case.run())
    saved = json.loads(case.path.read_text())
    assert saved["status"] == "error"
    assert saved["errors"]
    assert case.calls[-1] == "stop"
    if failure not in ("startup", "download"):
        assert (case.plan.paths.verifier_dir / "trace.txt").exists()
    if failure == "exit":
        assert saved["error"].endswith("code 7")
        assert (case.plan.paths.verifier_dir / "reward.json").exists()
    if failure == "download":
        assert "evidence_collection_error" in saved
    if failure == "cleanup":
        assert saved["cleanup_status"] == "error"


def test_timeout_collects_partial_logs_before_cleanup(evaluation_case):
    case = evaluation_case
    case.settings.update(failure="timeout", scoring=asyncio.Event())
    case.plan.timeout_sec = 0.02
    with pytest.raises(TimeoutError):
        asyncio.run(case.run())
    assert case.calls.index("download") < case.calls.index("stop")
    assert (case.plan.paths.verifier_dir / "trace.txt").exists()
    assert not (case.plan.paths.verifier_dir / "reward.json").exists()
    assert json.loads(case.path.read_text())["status"] == "error"


def test_cancellation_propagates_after_evidence_and_cleanup(evaluation_case):
    case = evaluation_case

    async def cancel():
        case.settings.update(failure="cancel", scoring=asyncio.Event())
        operation = asyncio.create_task(case.run())
        await case.settings["scoring"].wait()
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation

    asyncio.run(cancel())
    assert case.calls[-2:] == ["download", "stop"]
    assert json.loads(case.path.read_text())["status"] == "error"


def test_expired_deadline_never_starts_environment(evaluation_case):
    case = evaluation_case
    case.plan.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(TimeoutError):
        asyncio.run(case.run())
    assert not case.calls
    assert json.loads(case.path.read_text())["budget_mode"] == "original_deadline"


def test_original_hash_mismatch_rejected_before_start(evaluation_case):
    case = evaluation_case
    case.plan.submission.expected_hashes = {"model.bin": "wrong"}
    with pytest.raises(ValueError, match="recorded original"):
        asyncio.run(case.run())
    assert not case.calls


def test_task_result_validator_failure_cannot_become_success(evaluation_case):
    case = evaluation_case

    def incomplete(*args):
        raise ValueError("Incomplete denominator")

    case.plan.validate_result = incomplete
    with pytest.raises(ValueError, match="denominator"):
        asyncio.run(case.run())
    assert case.calls[-1] == "stop"
    assert json.loads(case.path.read_text())["status"] == "error"


def test_cleanup_failure_does_not_replace_original_error(evaluation_case):
    case = evaluation_case
    case.settings.update(failure="exit", cleanup_failure=True)
    with pytest.raises(RuntimeError, match="code 7"):
        asyncio.run(case.run())
    report = json.loads(case.path.read_text())
    assert report["error"].endswith("code 7")
    assert any("Cleanup:" in error for error in report["errors"])


def test_new_evaluation_does_not_spend_scoring_budget_on_preparation(evaluation_case):
    case = evaluation_case

    async def prepare(environment):
        await asyncio.sleep(0.03)

    case.plan.before_verify = prepare
    case.plan.timeout_sec = 0.02
    asyncio.run(case.run())
    assert case.report["status"] == "completed"
    assert float(case.settings["verifier_env"]["REMAINING_SECONDS"]) == 0.02


def test_harbor_filters_escaping_artifact_links(evaluation_case):
    case = evaluation_case
    source = case.plan.submission.source
    (source / "unsafe").symlink_to("/etc/passwd")
    # A task may choose to ignore non-submission files when binding its output.
    case.plan.submission.inspect = lambda root: {
        "model.bin": hashlib.sha256((root / "model.bin").read_bytes()).hexdigest()
    }
    case.plan.submission.hashes = lambda value: value
    asyncio.run(case.run())
    assert not (case.path.parent / "container-inputs/output/unsafe").exists()
