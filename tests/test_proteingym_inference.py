"""Bounded inference-container cleanup and its failure semantics, with a fake Docker CLI."""

import asyncio
import json
import time

import pyarrow
import pyarrow.parquet as parquet
import pytest

from tasks.proteingym_common import inference


class FakeProcess:
    """A stand-in for an asyncio subprocess whose exit is controlled by the test."""

    def __init__(self, code=0, output=b"", hang=False):
        self._code = code
        self._output = output
        self._exited = asyncio.Event()
        self.returncode = None
        self.killed = False
        if not hang:
            self._finish(code)

    def _finish(self, code):
        self.returncode = code
        self._exited.set()

    async def wait(self):
        await self._exited.wait()
        return self.returncode

    async def communicate(self):
        await self.wait()
        return self._output, b""

    def kill(self):
        self.killed = True
        self._finish(-9)


class FakeDocker:
    """Scripted behaviour for `docker run` and the control commands."""

    def __init__(self, *, run="exit0", kill=0, remove=0, absent=True, remove_hangs=False):
        self.run_mode = run
        self.kill_code = kill
        self.remove_code = remove
        self.absent = absent
        self.remove_hangs = remove_hangs
        self.calls = []
        self.run_process = None

    async def __call__(self, *args, **kwargs):
        command = args[1:]
        self.calls.append(command[0] if command[0] != "container" else "inspect")
        if command[0] == "run":
            hang = self.run_mode in ("hang", "hang-forever")
            self.run_process = FakeProcess(code=0 if self.run_mode == "exit0" else 3, hang=hang)
            return self.run_process
        if command[0] == "kill":
            if self.kill_code == 0 and self.run_mode == "hang":
                self.run_process._finish(137)
            return FakeProcess(code=self.kill_code)
        if command[0] == "rm":
            if self.remove_hangs:
                return FakeProcess(hang=True)
            return FakeProcess(code=self.remove_code)
        if command[0] == "container":
            if self.absent:
                return FakeProcess(code=1, output=b"Error: No such container: x")
            return FakeProcess(code=0, output=b"/pg-infer-x")
        raise AssertionError(command)


@pytest.fixture
def layout(tmp_path):
    hidden = tmp_path / "hidden"
    hidden.mkdir()
    parquet.write_table(
        pyarrow.table(
            {
                "row_id": [1],
                "assay_id": ["assay_01"],
                "mutant": ["A1C"],
                "mutated_sequence": ["C"],
                "wildtype_sequence": ["A"],
            }
        ),
        hidden / inference.INPUT_NAME,
    )
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "predict.py").write_text("print(1)\n")
    models = tmp_path / "models"
    models.mkdir()
    return {"hidden": hidden, "submission": submission, "models": models, "run": tmp_path / "run"}


def run_inference(layout, budget):
    return inference.run(
        run_dir=layout["run"],
        hidden_inputs=layout["hidden"] / inference.INPUT_NAME,
        image="sha256:fixture",
        models_dir=layout["models"],
        submission_dir=layout["submission"],
        gpu_device=None,
        cpus=None,
        memory_mb=None,
        budget_seconds=budget,
        session="test",
    )


@pytest.fixture
def fast(monkeypatch):
    for name in (
        "STOP_TIMEOUT_SEC",
        "REMOVE_TIMEOUT_SEC",
        "CLI_EXIT_TIMEOUT_SEC",
        "VERIFY_TIMEOUT_SEC",
    ):
        monkeypatch.setattr(inference, name, 0.2)


def install(monkeypatch, docker):
    monkeypatch.setattr(inference.asyncio, "create_subprocess_exec", docker)


def receipt_of(layout):
    return json.loads((layout["run"] / inference.RECEIPT).read_text())


def test_normal_exit_removes_the_container_and_confirms_it(layout, monkeypatch, fast):
    docker = FakeDocker(run="exit0")
    install(monkeypatch, docker)
    receipt = asyncio.run(run_inference(layout, 600))
    assert receipt["status"] == "completed"
    assert receipt["cleanup"]["confirmed"] is True
    assert "kill" not in docker.calls
    assert docker.calls == ["run", "rm", "inspect"]


def test_timeout_with_confirmed_cleanup_stays_a_submission_timeout(layout, monkeypatch, fast):
    docker = FakeDocker(run="hang")
    install(monkeypatch, docker)
    started = time.monotonic()
    receipt = asyncio.run(run_inference(layout, inference.REPORTING_RESERVE_SEC + 0.3))
    assert time.monotonic() - started < 5
    assert receipt["status"] == "timeout"
    assert receipt["cleanup"]["confirmed"] is True
    assert docker.calls == ["run", "kill", "rm", "inspect"]
    assert receipt_of(layout)["status"] == "timeout"


def test_caller_cancellation_cleans_up_records_and_reraises(layout, monkeypatch, fast):
    docker = FakeDocker(run="hang")
    install(monkeypatch, docker)

    async def scenario():
        task = asyncio.create_task(run_inference(layout, 3600))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    receipt = receipt_of(layout)
    assert receipt["status"] == "cancelled"
    assert receipt["cleanup"]["confirmed"] is True
    assert "kill" in docker.calls and "rm" in docker.calls


@pytest.mark.parametrize(
    "failure",
    ["kill_and_remove_fail", "container_still_present", "remove_hangs", "cli_never_exits"],
)
def test_unconfirmed_cleanup_is_an_infrastructure_error(layout, monkeypatch, fast, failure):
    options = {"run": "hang"}
    if failure == "kill_and_remove_fail":
        options.update(kill=1, remove=1, absent=False)
    elif failure == "container_still_present":
        options.update(absent=False)
    elif failure == "remove_hangs":
        options.update(remove_hangs=True, absent=False)
    else:
        options.update(run="hang-forever", kill=1)
    docker = FakeDocker(**options)
    install(monkeypatch, docker)
    if failure == "cli_never_exits":
        # A CLI process that ignores even SIGKILL within the bound.
        original = FakeProcess.kill
        monkeypatch.setattr(FakeProcess, "kill", lambda self: setattr(self, "killed", True))
    started = time.monotonic()
    receipt = asyncio.run(run_inference(layout, inference.REPORTING_RESERVE_SEC + 0.3))
    assert time.monotonic() - started < 15, "cleanup must be bounded"
    assert receipt["status"] == "infrastructure_error"
    assert receipt["original_status"] == "timeout"
    assert receipt["cleanup"]["confirmed"] is False
    assert "removed" in receipt["error"]
    if failure == "cli_never_exits":
        monkeypatch.setattr(FakeProcess, "kill", original)


def test_cleanup_never_targets_another_container(layout, monkeypatch, fast):
    seen = []
    docker = FakeDocker(run="hang")

    async def recording(*args, **kwargs):
        seen.append(args)
        return await docker(*args, **kwargs)

    install(monkeypatch, recording)
    receipt = asyncio.run(run_inference(layout, inference.REPORTING_RESERVE_SEC + 0.3))
    name = receipt["container_name"]
    for args in seen[1:]:
        assert args[-1] == name, args
        assert "prune" not in args and "--all" not in args
