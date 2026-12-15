"""Agent configuration and container cleanup contracts shared by both PTB tasks."""

import asyncio
import importlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from infra import task_launcher
from infra.claude_agent import PreparedClaude
from infra.task_environment import TaskDockerEnvironment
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


def _load_finish_research(task_name):
    path = ROOT / "tasks" / task_name / "environment/finish_research.py"
    spec = importlib.util.spec_from_file_location(f"{task_name}_finish_research", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_finish_research_prunes_work_weights_and_cache_without_touching_output(tmp_path, task):
    finish = _load_finish_research(task)
    work = tmp_path / "work"
    output = tmp_path / "output/final_model"
    (work / "runs/sft_v1/checkpoint-100").mkdir(parents=True)
    (work / "scripts").mkdir(parents=True)
    (work / "data").mkdir(parents=True)
    (work / ".cache/huggingface/hub").mkdir(parents=True)
    output.mkdir(parents=True)

    # Files that must be pruned
    (work / "runs/sft_v1/checkpoint-100/model.safetensors").write_bytes(b"W" * 4096)
    (work / "runs/sft_v1/checkpoint-100/optimizer.pt").write_bytes(b"O" * 8192)
    (work / "runs/sft_v1/checkpoint-100/rng_state.pth").write_bytes(b"R" * 128)
    (work / "runs/sft_v1/checkpoint-100/training_args.bin").write_bytes(b"B" * 256)
    (work / ".cache/huggingface/hub/blob.bin").write_bytes(b"C" * 1024)

    # Audit-relevant files and external symlink target that must stay intact
    (work / "runs/sft_v1/checkpoint-100/config.json").write_text("{}")
    (work / "runs/sft_v1/checkpoint-100/trainer_state.json").write_text("{}")
    (work / "scripts/train.py").write_text("print('ok')\n")
    (work / "data/train.jsonl").write_text('{"q": 1}\n')
    (work / "data/cache.arrow").write_bytes(b"A" * 512)
    (output / "model.safetensors").write_bytes(b"FINAL" * 100)
    (work / "link_to_output").symlink_to(output)

    summary = finish.prune_workspace(work)
    assert summary["removed_files"] == 4
    assert summary["removed_cache_dirs"] == [".cache"]
    assert summary["removed_bytes"] == 4096 + 8192 + 128 + 256 + 1024
    assert summary["suffixes"] == [".bin", ".pt", ".pth", ".safetensors"]

    assert not (work / ".cache").exists()
    assert not (work / "runs/sft_v1/checkpoint-100/model.safetensors").exists()
    assert not (work / "runs/sft_v1/checkpoint-100/optimizer.pt").exists()
    assert not (work / "runs/sft_v1/checkpoint-100/rng_state.pth").exists()
    assert not (work / "runs/sft_v1/checkpoint-100/training_args.bin").exists()

    assert (work / "runs/sft_v1/checkpoint-100/config.json").is_file()
    assert (work / "runs/sft_v1/checkpoint-100/trainer_state.json").is_file()
    assert (work / "scripts/train.py").is_file()
    assert (work / "data/train.jsonl").is_file()
    assert (work / "data/cache.arrow").is_file()
    assert (output / "model.safetensors").read_bytes() == b"FINAL" * 100


def _stop_stub(tmp_path, phase, *, env_cls=PTBEnvironment):
    obj = object.__new__(env_cls)
    obj.phase = phase
    obj.trial_paths = TrialPaths(tmp_path)
    obj._overlay_temp = None
    obj._overlay_path = None
    obj._cred_temp = None
    return obj


def _seed_collected_research(tmp_path, *, manifest_sources=("/app/output", "/app/work")):
    (tmp_path / "environment/research").mkdir(parents=True, exist_ok=True)
    (tmp_path / "environment/research/collection.json").write_text(json.dumps({"completed": True}))
    (tmp_path / "live-storage/output/final_model").mkdir(parents=True, exist_ok=True)
    (tmp_path / "live-storage/output/final_model/model.safetensors").write_bytes(b"weights")
    (tmp_path / "live-storage/work").mkdir(parents=True, exist_ok=True)
    (tmp_path / "live-storage/work/harbor-collection.json").write_text("{}")
    (tmp_path / "artifacts/app/output/final_model").mkdir(parents=True, exist_ok=True)
    (tmp_path / "artifacts/app/output/final_model/model.safetensors").write_bytes(b"weights")
    if "/app/work" in manifest_sources:
        (tmp_path / "artifacts/app/work").mkdir(parents=True, exist_ok=True)
        (tmp_path / "artifacts/app/work/harbor-collection.json").write_text("{}")
    manifest = [{"source": src, "status": "ok"} for src in manifest_sources]
    (tmp_path / "artifacts/manifest.json").write_text(json.dumps(manifest))


def test_ptb_research_stop_prunes_collected_live_storage(tmp_path):
    _seed_collected_research(tmp_path)
    env = _stop_stub(tmp_path, "research")
    order = []

    async def fake_exec(**kwargs):
        order.append(("exec", kwargs["user"], kwargs["command"]))
        return SimpleNamespace(return_code=0)

    async def fake_stop(*, delete=True):
        order.append(("stop", delete))

    async def run():
        with (
            patch.object(DockerEnvironment, "exec", side_effect=fake_exec),
            patch.object(DockerEnvironment, "stop", side_effect=fake_stop),
        ):
            await env.stop(delete=True)

    asyncio.run(run())
    assert order[0][0] == "exec" and order[0][1] == "root"
    assert order[1] == ("stop", True)
    assert not (tmp_path / "live-storage").exists()
    assert (tmp_path / "artifacts/app/output/final_model/model.safetensors").is_file()
    receipt = json.loads((tmp_path / "environment/research/storage-cleanup.json").read_text())
    assert receipt == {
        "phase": "research",
        "storage": "live-storage",
        "pruned_subdirs": ["output", "work"],
        "storage_removed": True,
        "errors": [],
    }


@pytest.mark.parametrize(
    "break_case",
    ["delete_false", "incomplete_collection", "failed_manifest", "empty_collected_output"],
)
def test_ptb_research_stop_preserves_live_storage_when_collection_unverified(tmp_path, break_case):
    _seed_collected_research(tmp_path)
    if break_case == "incomplete_collection":
        (tmp_path / "environment/research/collection.json").write_text(
            json.dumps({"completed": False})
        )
    elif break_case == "failed_manifest":
        (tmp_path / "artifacts/manifest.json").write_text(
            json.dumps([{"source": "/app/output", "status": "failed"}])
        )
    elif break_case == "empty_collected_output":
        (tmp_path / "artifacts/app/output/final_model/model.safetensors").unlink()
        (tmp_path / "artifacts/app/output/final_model").rmdir()
        (tmp_path / "artifacts/app/work/harbor-collection.json").unlink()

    env = _stop_stub(tmp_path, "research")
    with (
        patch.object(DockerEnvironment, "exec", AsyncMock()) as container_exec,
        patch.object(DockerEnvironment, "stop", AsyncMock()),
    ):
        asyncio.run(env.stop(delete=break_case != "delete_false"))

    container_exec.assert_not_awaited()
    assert (tmp_path / "live-storage/output/final_model/model.safetensors").is_file()
    assert (tmp_path / "live-storage/work/harbor-collection.json").is_file()


def test_ptb_research_stop_preserves_uncollected_live_storage_subdir(tmp_path):
    _seed_collected_research(tmp_path, manifest_sources=("/app/output",))
    env = _stop_stub(tmp_path, "research")
    with (
        patch.object(
            DockerEnvironment, "exec", AsyncMock(return_value=SimpleNamespace(return_code=0))
        ),
        patch.object(DockerEnvironment, "stop", AsyncMock()),
    ):
        asyncio.run(env.stop(delete=True))

    assert not (tmp_path / "live-storage/output").exists()
    assert (tmp_path / "live-storage/work/harbor-collection.json").is_file()
    receipt = json.loads((tmp_path / "environment/research/storage-cleanup.json").read_text())
    assert receipt["pruned_subdirs"] == ["output"]
    assert receipt["storage_removed"] is False


@pytest.mark.parametrize("eval_status", ["completed", "invalid_submission"])
def test_ptb_verifier_stop_prunes_verifier_inputs_after_terminal_eval(tmp_path, eval_status):
    (tmp_path / "artifacts/app/output/final_model").mkdir(parents=True)
    (tmp_path / "artifacts/app/output/final_model/model.safetensors").write_bytes(b"weights")
    (tmp_path / "artifacts/app/work").mkdir(parents=True)
    (tmp_path / "verifier-inputs/output/final_model").mkdir(parents=True)
    (tmp_path / "verifier-inputs/output/final_model/model.safetensors").write_bytes(b"weights")
    (tmp_path / "verifier-inputs/work").mkdir(parents=True)
    (tmp_path / "verifier").mkdir(parents=True)
    (tmp_path / "verifier/status.json").write_text(json.dumps({"evaluation_status": eval_status}))
    (tmp_path / "verifier/reward.json").write_text(json.dumps({"accuracy": 0.8}))

    env = _stop_stub(tmp_path, "test")
    with patch.object(DockerEnvironment, "stop", AsyncMock()):
        asyncio.run(env.stop(delete=True))

    assert not (tmp_path / "verifier-inputs").exists()
    assert (tmp_path / "artifacts/app/output/final_model/model.safetensors").is_file()
    receipt = json.loads((tmp_path / "environment/test/storage-cleanup.json").read_text())
    assert receipt == {
        "phase": "test",
        "storage": "verifier-inputs",
        "pruned_subdirs": ["output", "work"],
        "storage_removed": True,
        "errors": [],
    }


@pytest.mark.parametrize("failure_mode", ["error_status", "missing_reward", "base_env_opt_out"])
def test_verifier_stop_preserves_verifier_inputs_on_error_or_opt_out(tmp_path, failure_mode):
    (tmp_path / "artifacts/app/output").mkdir(parents=True)
    (tmp_path / "artifacts/app/output/file").write_text("ok")
    (tmp_path / "verifier-inputs/output").mkdir(parents=True)
    (tmp_path / "verifier-inputs/output/file").write_text("ok")
    (tmp_path / "verifier").mkdir(parents=True)
    status = "error" if failure_mode == "error_status" else "completed"
    (tmp_path / "verifier/status.json").write_text(json.dumps({"evaluation_status": status}))
    if failure_mode != "missing_reward":
        (tmp_path / "verifier/reward.json").write_text(json.dumps({"accuracy": 0.8}))

    cls = TaskDockerEnvironment if failure_mode == "base_env_opt_out" else PTBEnvironment
    env = _stop_stub(tmp_path, "test", env_cls=cls)
    with patch.object(DockerEnvironment, "stop", AsyncMock()):
        asyncio.run(env.stop(delete=True))

    assert (tmp_path / "verifier-inputs/output/file").is_file()
    assert not (tmp_path / "environment/test/storage-cleanup.json").exists()
