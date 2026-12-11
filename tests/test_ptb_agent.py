"""Agent configuration and container cleanup contracts shared by both PTB tasks."""

import asyncio
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from infra import task_launcher
from infra.claude_agent import PreparedClaude
from harbor.agents.factory import AgentFactory
from harbor.agents.installed.base import NonZeroAgentExitCodeError
from harbor.agents.installed.claude_code import ClaudeCode
from harbor.environments.docker.docker import DockerEnvironment
from harbor.models.trial.config import AgentConfig
from harbor.models.trial.paths import TrialPaths
from tasks.post_training_task_b.environment import PTBEnvironment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_selected_gpu_is_recorded_in_environment_options(task):
    config = importlib.import_module(f"tasks.{task}.run").build_config(
        {}, {"name": "nop"}, "GPU-selected"
    )
    assert config["environment"]["kwargs"] == {"gpu_device": "GPU-selected"}
    assert (
        importlib.import_module(f"tasks.{task}.environment")
        .PTBEnvironment.parse_options(config["environment"]["kwargs"])
        .gpu_device
        == "GPU-selected"
    )
    assert config["agents"][0]["override_timeout_sec"] == 18000
    assert config["verifier"]["override_timeout_sec"] == 7200


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_optional_agent_uses_fixed_native_budget_and_config(tmp_path, monkeypatch, task):
    monkeypatch.chdir(tmp_path)  # The shared agent does not depend on caller cwd.
    selected = json.loads((ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json").read_text())
    config = importlib.import_module(f"tasks.{task}.run").build_config({}, selected)
    assert config["agents"][0]["override_timeout_sec"] == 18000
    assert "research_hours" not in config["agents"][0]["kwargs"]
    selected["kwargs"]["reasoning_effort"] = "high"
    selected["kwargs"]["disallowed_tools"] = "WebSearch"
    obj = AgentFactory.create_agent_from_config(AgentConfig.model_validate(selected), tmp_path)
    assert type(obj) is PreparedClaude
    flags = obj.build_cli_flags()
    assert "--effort high" in flags and "--disallowedTools WebSearch" in flags
    assert "--plugin-dir" not in flags and "--add-dir" not in flags
    assert "--settings" not in flags  # Harbor injects the native settings itself.
    assert obj.config_source == {"cleanupPeriodDays": 3650, "includeCoAuthoredBy": False}
    assert obj._version == selected["kwargs"]["version"]


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
@pytest.mark.parametrize("failure", [False, True])
def test_agent_returns_or_fails_without_checkpoint_driven_continuation(tmp_path, failure, task):
    selected = json.loads((ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json").read_text())
    obj = AgentFactory.create_agent_from_config(AgentConfig.model_validate(selected), tmp_path)
    error = NonZeroAgentExitCodeError("transient failure") if failure else None
    native = AsyncMock(side_effect=error)
    env = SimpleNamespace(exec=AsyncMock())

    async def run():
        with patch.object(ClaudeCode, "run", native):
            if failure:
                with pytest.raises(NonZeroAgentExitCodeError):
                    await obj.run("original task", env, None)
            else:
                await obj.run("original task", env, None)
        native.assert_awaited_once_with("original task", env, None)
        env.exec.assert_not_called()

    asyncio.run(run())


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_regrade_dispatch_preserves_checkpoint_budget_and_output(tmp_path, task):
    regrade = importlib.import_module(f"tasks.{task}.regrade")
    run = importlib.import_module(f"tasks.{task}.run")

    model = tmp_path / "checkpoint"
    with (
        patch.object(regrade, "regrade", AsyncMock()) as evaluate,
        patch.object(task_launcher.subprocess, "run") as launch,
    ):
        run.main(
            [
                "regrade",
                "--mode",
                "new",
                "--model",
                str(model),
                "--job-name",
                "fixed-model",
            ],
        )
    evaluate.assert_awaited_once_with(model, "fixed-model", None)
    launch.assert_not_called()


def env_stub(tmp_path, phase):
    obj = object.__new__(PTBEnvironment)
    obj.phase = phase
    obj.trial_paths = TrialPaths(tmp_path)
    return obj


@pytest.mark.parametrize("phase", ["research", "test"])
def test_cancelled_research_exec_stops_container_writers(tmp_path, phase):
    obj = env_stub(tmp_path, phase)
    result = SimpleNamespace(return_code=0)

    async def run():
        with patch.object(
            DockerEnvironment, "exec", AsyncMock(side_effect=[asyncio.CancelledError(), result])
        ) as execute:
            with pytest.raises(asyncio.CancelledError):
                await obj.exec("long-running command")
            assert execute.await_count == (2 if phase == "research" else 1)
        receipt = tmp_path / "environment/research/collection.json"
        if phase == "research":
            assert json.loads(receipt.read_text())["completed"] is True
        else:
            assert not receipt.exists()

    asyncio.run(run())


@pytest.mark.parametrize("return_code", [0, 1])
def test_verifier_requires_successful_host_recorded_collection(tmp_path, return_code):
    research = env_stub(tmp_path, "research")
    verifier = env_stub(tmp_path, "test")
    # A fixed-model regrade legitimately has no research container.
    verifier._require_research_collection()
    directory = tmp_path / "environment/research"
    directory.mkdir(parents=True)
    (directory / "container.json").write_text("{}")
    # A research-written report alone cannot certify collection.
    work = tmp_path / "live-storage/work"
    work.mkdir(parents=True)
    (work / "harbor-collection.json").write_text('{"completed": true}')
    with pytest.raises(RuntimeError, match="cleanup did not complete"):
        verifier._require_research_collection()

    async def run():
        with patch.object(
            DockerEnvironment,
            "exec",
            AsyncMock(return_value=SimpleNamespace(return_code=return_code)),
        ):
            await research.service_exec(PTBEnvironment.COLLECT_COMMAND, service="main")

    asyncio.run(run())
    if return_code:
        with pytest.raises(RuntimeError, match="cleanup did not complete"):
            verifier._require_research_collection()
    else:
        verifier._require_research_collection()
