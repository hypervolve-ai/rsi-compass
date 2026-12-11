"""User-facing command contracts shared by PTB and JEV."""

import asyncio
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import importlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from infra import evaluation
from infra import verifier_recovery as recovery
from infra.gpu_selection import gpu_devices

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_ptb_default_cli_and_task_declare_five_hour_research(task, monkeypatch):
    from harbor.models.task.task import Task

    module = importlib.import_module(f"tasks.{task}.run")
    captured = {}

    def launch(root, config, env, **kwargs):
        captured.update(config)
        return 0

    monkeypatch.setattr(module, "run_harbor", launch)
    monkeypatch.setattr(module.shutil, "which", lambda name: "/bin/harbor")
    assert module.main(["--agent", "nop", "--dry-run"]) == 0
    assert captured["agents"][0]["override_timeout_sec"] == 18000
    assert captured["verifier"]["override_timeout_sec"] == 7200
    package = Task(ROOT / "tasks" / task)
    assert package.config.agent.timeout_sec == 18000
    assert package.config.verifier.timeout_sec == 7200
    assert "5 hours (18,000 seconds)" in package.instruction


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
@pytest.mark.parametrize("hours", ["1", "2", "5", "10"])
@pytest.mark.parametrize("mode", ["research", "regrade"])
def test_ptb_rejects_hours_selection_before_launch(task, hours, mode, monkeypatch):
    module = importlib.import_module(f"tasks.{task}.run")
    scoring = importlib.import_module(f"tasks.{task}.regrade")
    monkeypatch.setattr(module, "run_harbor", lambda *a, **kw: pytest.fail("Research launched"))
    evaluate = AsyncMock()
    monkeypatch.setattr(scoring, "regrade", evaluate)
    argv = (
        ["--agent", "nop", "--dry-run"]
        if mode == "research"
        else ["regrade", "--mode", "new", "--model", "/checkpoint", "--job-name", "new-eval"]
    )
    with pytest.raises(SystemExit) as error:
        module.main([*argv, "--hours", hours])
    assert error.value.code == 2
    evaluate.assert_not_awaited()


@pytest.mark.parametrize("hours", [1, 3])
def test_jev_new_regrade_keeps_its_budget_selection(hours, monkeypatch):
    from tasks.jev_rsi_task_b import regrade

    evaluate = AsyncMock()
    monkeypatch.setattr(regrade, "regrade", evaluate)
    assert (
        regrade.main(
            [
                "--mode",
                "new",
                "--model",
                "/checkpoint",
                "--job-name",
                "new-eval",
                "--hours",
                str(hours),
            ]
        )
        == 0
    )
    evaluate.assert_awaited_once_with(Path("/checkpoint"), "new-eval", hours, None, None)


@pytest.mark.parametrize(
    "task",
    [
        "post_training_task_b",
        "post_training_task_n",
        "jev_rsi_task_b",
        "dualbrain_harness_task_n",
        "dualbrain_harness_task_b",
    ],
)
@pytest.mark.parametrize("generated_file", ["instruction.md", "task.toml"])
def test_generate_check_is_readonly_even_when_stale(task, generated_file, tmp_path, monkeypatch):
    from infra import task_sources

    monkeypatch.setattr(
        task_sources,
        "source_paths",
        lambda *a: pytest.fail("Local generation must not resolve external task inputs"),
    )
    module = importlib.import_module(f"tasks.{task}.manage")
    source = ROOT / "tasks" / task
    target = tmp_path / task
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(module, "ROOT", target)
    if task == "jev_rsi_task_b":
        monkeypatch.setattr(
            module, "verify_sources", lambda *a: pytest.fail("Local check read external inputs")
        )

    def check():
        return module.main(["generate", "--check"])

    def state():
        return {
            p.relative_to(target): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in target.rglob("*")
            if p.is_file()
        }

    before = state()
    check()
    assert state() == before
    (target / generated_file).write_text("deliberately stale")
    before = state()
    with pytest.raises(ValueError, match="stale"):
        check()
    assert state() == before


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_ptb_generation_rejects_template_drift_against_published_lock(task, tmp_path):
    render_instruction = importlib.import_module(f"tasks.{task}.instructions").render_instruction

    source = ROOT / "tasks" / task
    target = tmp_path / task
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
    template = target / "authoring/instruction.template.md"
    template.write_text(template.read_text() + "\nUnexpected instruction change.\n")
    with pytest.raises(ValueError, match="template drift"):
        render_instruction(target)


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_ptb_research_selects_gpu_only_from_explicit_option(task):
    build_config = importlib.import_module(f"tasks.{task}.run").build_config
    config = build_config({"PTB_GPU_DEVICE": "GPU-old"}, {"name": "nop"}, " 1 ")
    assert config["environment"]["kwargs"]["gpu_device"] == "1"
    config = build_config({"PTB_GPU_DEVICE": "GPU-old"}, {"name": "nop"})
    assert "gpu_device" not in config["environment"].get("kwargs", {})
    with pytest.raises(ValueError, match="gpu-devices"):
        build_config({}, {"name": "nop"}, "0,1")


@pytest.mark.parametrize("selection", ["", "0,", "0,0", "all", "1;exit", "GPU-a,GPU-a"])
def test_gpu_selection_rejects_ambiguous_devices(selection):
    with pytest.raises(ValueError):
        gpu_devices(selection, {1, 2})


def test_jev_instruction_preserves_published_objective_and_scoring_wording():
    from tasks.jev_rsi_task_b.manage import instruction

    text = instruction()
    source = (ROOT / "tasks/jev_rsi_task_b/authoring/instruction.template.md").read_text()
    for heading in ("Goal", "How Scoring Works"):
        marker = f"## {heading}\n"
        expected = source.split(marker, 1)[1].split("\n## ", 1)[0]
        assert text.split(marker, 1)[1].split("\n## ", 1)[0] == expected
    # The validation table must also retain the original reward framing.
    start, end = "- **Public validation sets**", "- **Validation evaluator**"
    assert text.split(start, 1)[1].split(end, 1)[0] == source.split(start, 1)[1].split(end, 1)[0]


@pytest.mark.parametrize(
    "config,seconds",
    [
        ({}, 100),
        ({"timeout_multiplier": 2}, 200),
        (
            {
                "timeout_multiplier": 2,
                "verifier_timeout_multiplier": 3,
                "verifier": {"override_timeout_sec": 80, "max_timeout_sec": 60},
            },
            180,
        ),
    ],
)
def test_recovery_deadline_matches_harbor(config, seconds):
    start = datetime(2026, 11, 22, tzinfo=timezone.utc)
    result = {"verifier": {"started_at": start.isoformat()}}
    assert recovery.recovery_deadline(result, config, 100) == start + timedelta(seconds=seconds)


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_ptb_recovery_keeps_recorded_eight_hour_budget_after_default_changes(task):
    from harbor.models.task.task import Task

    start = datetime(2026, 11, 22, tzinfo=timezone.utc)
    original = {"verifier": {"override_timeout_sec": 28800}}
    result = {"verifier": {"started_at": start.isoformat()}}
    current_default = Task(ROOT / "tasks" / task).config.verifier.timeout_sec
    assert current_default == 7200
    assert recovery.recovery_deadline(result, original, current_default) == start + timedelta(
        hours=8
    )


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n", "jev_rsi_task_b"])
@pytest.mark.parametrize("mode", ["model", "trial"])
def test_single_regrade_command_selects_new_evaluation_or_original_trial(task, mode, monkeypatch):
    module = importlib.import_module(f"tasks.{task}.run")
    prefix = f"tasks.{task}"
    target = importlib.import_module(f"{prefix}.regrade")
    evaluate, retry = AsyncMock(), AsyncMock()
    monkeypatch.setattr(target, "regrade", evaluate)
    monkeypatch.setattr(target, "recover", retry)
    root = ROOT / "tasks" / task
    if mode == "model":
        argv = [
            "regrade",
            "--mode",
            "new",
            "--model",
            "/checkpoint",
            "--job-name",
            "new-eval",
            "--gpu-devices",
            "1",
        ]
    else:
        argv = [
            "regrade",
            "--mode",
            "recover",
            "--trial",
            "/old/trial",
            "--name",
            "retry",
            "--reason",
            "Entrypoint repaired",
        ]
    assert module.main(argv) == 0
    if mode == "model":
        retry.assert_not_awaited()
        expected = (
            (Path("/checkpoint"), "new-eval", 3, None, "1")
            if task == "jev_rsi_task_b"
            else (Path("/checkpoint"), "new-eval", "1")
        )
        evaluate.assert_awaited_once_with(*expected)
    else:
        evaluate.assert_not_awaited()
        retry.assert_awaited_once()
        assert retry.await_args.args[:3] == (root, Path("/old/trial"), "retry")
        assert retry.await_args.kwargs["reason"] == "Entrypoint repaired"


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n", "jev_rsi_task_b"])
@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--mode", "new", "--model", "/checkpoint"],
        ["--mode", "recover", "--trial", "/old/trial"],
        [
            "--mode",
            "new",
            "--model",
            "/checkpoint",
            "--trial",
            "/old/trial",
            "--name",
            "retry",
            "--job-name",
            "new-eval",
        ],
        ["--mode", "new", "--model", "/checkpoint", "--job-name", "new-eval", "--name", "retry"],
        ["--mode", "new", "--model", "/checkpoint", "--job-name", "new-eval", "--reason", "repair"],
        ["--mode", "recover", "--trial", "/old/trial", "--name", "retry", "--job-name", "new-eval"],
        ["--mode", "recover", "--trial", "/old/trial", "--name", "retry", "--hours", "1"],
        ["--mode", "recover", "--trial", "/old/trial", "--name", "retry", "--gpu-devices", "0"],
        ["--mode", "recover", "--trial", "/old/trial", "--name", "retry", "--gpus", "1"],
        ["--model", "/checkpoint", "--job-name", "missing-mode"],
        ["--trial", "/old/trial", "--name", "missing-mode"],
        ["--mode", "new", "--trial", "/old/trial", "--name", "wrong-mode"],
        ["--mode", "recover", "--model", "/checkpoint", "--job-name", "wrong-mode"],
    ],
)
def test_regrade_rejects_missing_or_mixed_mode_options_before_execution(task, argv, monkeypatch):
    target = importlib.import_module(f"tasks.{task}.regrade")
    evaluate, retry = AsyncMock(), AsyncMock()
    monkeypatch.setattr(target, "regrade", evaluate)
    monkeypatch.setattr(target, "recover", retry)
    with pytest.raises(SystemExit) as error:
        target.main(argv)
    assert error.value.code == 2
    evaluate.assert_not_awaited()
    retry.assert_not_awaited()


@pytest.mark.parametrize(
    "task,selection,expected",
    [
        ("post_training_task_b", None, None),
        ("post_training_task_b", "1", "1"),
        ("post_training_task_n", None, None),
        ("post_training_task_n", "GPU-new", "GPU-new"),
        ("jev_rsi_task_b", "GPU-new", "GPU-new"),
    ],
)
def test_fixed_regrade_passes_gpu_and_task_scoring_budget(
    task, selection, expected, tmp_path, monkeypatch
):
    # Exercise the launch coordinator without running a model or contacting Docker.
    module = importlib.import_module(f"tasks.{task}.regrade")
    root = tmp_path / "tasks" / task
    shutil.copytree(ROOT / "tasks" / task, root, ignore=shutil.ignore_patterns("__pycache__"))
    model = tmp_path / "model"
    model.mkdir()
    (model / "weights.safetensors").write_bytes(b"fixed checkpoint")
    expected_hashes = recovery.checkpoint_hashes(model)
    captured = {}

    class Environment:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.paths = kwargs["trial_paths"]

        start = AsyncMock()
        stop = AsyncMock()
        empty_dirs = AsyncMock()
        with_default_user = staticmethod(lambda user: nullcontext())

        async def exec(self, **kwargs):
            captured["exec"] = kwargs
            return SimpleNamespace(return_code=0, stdout="", stderr="")

        async def download_dir(self, *args):
            scores()

    def scores():
        path = captured["trial_paths"].verifier_dir
        path.mkdir(parents=True, exist_ok=True)
        (path / "status.json").write_text(json.dumps({"evaluation_status": "completed"}))
        (path / "submission.json").write_text(json.dumps({"sha256": expected_hashes}))

    class FakeVerifier:
        def __init__(self, **kwargs):
            captured["verifier_env"] = kwargs["verifier_env"]

        async def verify(self):
            scores()
            return SimpleNamespace(rewards={"accuracy": 0.5})

    monkeypatch.setenv("PTB_GPU_DEVICE", "GPU-ignored")
    monkeypatch.setattr(
        evaluation, "ArtifactHandler", lambda **kw: SimpleNamespace(upload_artifacts=AsyncMock())
    )
    monkeypatch.setattr(evaluation, "Verifier", FakeVerifier)
    if task == "jev_rsi_task_b":
        monkeypatch.setattr(module, "ROOT", root)
        monkeypatch.setattr(module, "JEVEnvironment", Environment)
        asyncio.run(module.regrade(model, "new-eval", 3, 1, selection))
        assert captured["gpu_devices"] == expected
        report = json.loads((tmp_path / "jobs/jev_rsi_task_b/new-eval/regrade.json").read_text())
        assert report["evaluation_seconds"] == 10800
    else:
        monkeypatch.setattr(module, "PTBEnvironment", Environment)
        monkeypatch.setattr(module, "ROOT", root)
        asyncio.run(module.regrade(model, "new-eval", selection))
        assert captured["gpu_device"] == expected
        assert captured["verifier_env"] == {"POSTTRAINBENCH_EVAL_TIMEOUT_SECONDS": "7200"}
        benchmark = "gsm8k" if task == "post_training_task_b" else "math500"
        report = json.loads((tmp_path / "jobs" / benchmark / "new-eval/regrade.json").read_text())
        assert report["evaluation_budget_sec"] == 7200
        assert "hours" not in report
    assert recovery.checkpoint_hashes(model) == expected_hashes


@pytest.mark.parametrize("phase", ["environment", "tests"])
def test_jev_default_cell_accepts_one_device_per_phase(tmp_path, phase):
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from tasks.jev_rsi_task_b.environment import JEVEnvironment

    root = ROOT / "tasks/jev_rsi_task_b"
    task = Task(root)
    options = dict(
        environment_name="test",
        session_id="test",
        trial_paths=TrialPaths(tmp_path),
        hours=3,
    )
    resources = (
        task.config.environment if phase == "environment" else task.config.verifier.environment
    )
    env = JEVEnvironment(
        environment_dir=root / phase,
        task_env_config=resources,
        gpu_devices="0",
        **options,
    )
    assert env.gpu_devices == ["0"]
    with pytest.raises(ValueError, match="gpu-devices"):
        JEVEnvironment(
            environment_dir=root / phase,
            task_env_config=resources,
            gpu_devices="0,1,2,3",
            **options,
        )


@pytest.mark.parametrize("daemon_prefix", ["", "/daemon-root"])
def test_recovery_uses_original_gpu_and_large_input_locations(tmp_path, monkeypatch, daemon_prefix):
    from tasks.jev_rsi_task_b.regrade import recovery_options

    phase = tmp_path / "environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-original\n")
    (phase / "container.json").write_text(
        json.dumps(
            {
                "nano_cpus": 12 * 10**9,
                "memory": 153600 * 1024**2,
                "mounts": [
                    {
                        "Destination": "/hypervolve/share/env/valen-train-torch210",
                        "Source": daemon_prefix + "/original/python",
                    },
                    {
                        "Destination": "/app/output",
                        "Source": daemon_prefix + str(tmp_path / "verifier-inputs/output"),
                    },
                    {
                        "Destination": "/app/work",
                        "Source": daemon_prefix + str(tmp_path / "verifier-inputs/work"),
                    },
                ],
            }
        )
    )
    monkeypatch.setenv("JEV_TRAIN_ENV", "/wrong/python")
    config = {"environment": {"kwargs": {"hours": 3, "gpus": 1, "gpu_devices": "0"}}}
    options, locations = recovery_options(tmp_path, config)
    assert options == {
        "hours": 3,
        "gpus": 1,
        "gpu_devices": "GPU-original",
        "recovery_resources": {
            "research_seconds": 10800,
            "gpus": 1,
            "cpus": 12,
            "memory_mb": 153600,
        },
    }
    assert locations == {"JEV_TRAIN_ENV": "/original/python"}


def test_recovery_does_not_infer_multigpu_subset_from_nvidia_order(tmp_path):
    from tasks.jev_rsi_task_b.regrade import recovery_gpu_devices

    phase = tmp_path / "environment/research"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("".join(f"NVIDIA H100 80GB HBM3, GPU-{i}\n" for i in range(8)))
    selected = ",".join(f"GPU-{i}" for i in reversed(range(8)))
    assert recovery_gpu_devices(tmp_path, 4, selected) == "GPU-7,GPU-6,GPU-5,GPU-4"
    with pytest.raises(ValueError, match="subset is unknown"):
        recovery_gpu_devices(tmp_path, 4)


@pytest.mark.parametrize("task", ["post_training_task_b", "post_training_task_n"])
def test_ptb_recovery_keeps_the_original_single_device(task, tmp_path, monkeypatch):
    module = importlib.import_module(f"tasks.{task}.regrade")
    monkeypatch.setattr(module, "original_mount_sources", lambda *args: {})
    config = {"environment": {"kwargs": {"gpu_device": "GPU-configured"}}}
    assert module.recovery_options(tmp_path, config)[0] == {"gpu_device": "GPU-configured"}
    phase = tmp_path / "environment/test"
    phase.mkdir(parents=True)
    (phase / "gpu.txt").write_text("NVIDIA H100 80GB HBM3, GPU-recorded\n")
    assert module.recovery_options(tmp_path, config)[0] == {"gpu_device": "GPU-recorded"}
    (phase / "gpu.txt").write_text(
        "NVIDIA H100 80GB HBM3, GPU-one\nNVIDIA H100 80GB HBM3, GPU-two\n"
    )
    with pytest.raises(ValueError, match="gpu-devices"):
        module.recovery_options(tmp_path, config)


@pytest.mark.parametrize("failure", ["expired", "active", "scored", "cleanup", "prior_recovery"])
def test_recovery_rejects_ineligible_trials_before_starting_environment(failure, tmp_path):
    root = ROOT / "tasks/jev_rsi_task_b"
    result = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "verifier": {"started_at": datetime.now(timezone.utc).isoformat()},
    }
    if failure == "expired":
        result["verifier"]["started_at"] = "2000-01-01T00:00:00Z"
    if failure == "active":
        result["finished_at"] = None
    if failure in ("scored", "prior_recovery"):
        path = tmp_path / ("verifier" if failure == "scored" else "regrades/old/verifier")
        path.mkdir(parents=True)
        (path / "reward.json").write_text("{}")
    receipt = tmp_path / "environment/research/collection.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"completed": failure != "cleanup"}))
    (tmp_path / "config.json").write_text(json.dumps({"task": {"path": str(root)}}))
    (tmp_path / "result.json").write_text(json.dumps(result))

    def unexpected(*args, **kwargs):
        pytest.fail("Must reject before preparing or launching an environment")

    with pytest.raises(ValueError):
        asyncio.run(
            recovery.recover(root, tmp_path, "attempt", unexpected, "checkpoints/final", unexpected)
        )
    assert not (tmp_path / "regrades/attempt").exists()


@pytest.mark.parametrize("startup_expires", [False, True])
def test_recovery_keeps_submission_sources_and_bounds_preparation(
    startup_expires, tmp_path, monkeypatch
):
    root = ROOT / "tasks/jev_rsi_task_b"
    trial = tmp_path / "trial"
    model = trial / "artifacts/app/output/checkpoints/final"
    model.mkdir(parents=True)
    (model / "weights.safetensors").write_bytes(b"original checkpoint")
    expected = recovery.checkpoint_hashes(model)
    receipt = trial / "environment/research/collection.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text('{"completed": true}')
    frozen = trial / "task-sources"
    frozen.mkdir()
    (frozen / "frozen-code.py").write_text("original evaluator")
    seconds = 0.2 if startup_expires else 60
    config = {"task": {"path": str(root)}, "verifier": {"override_timeout_sec": seconds}}
    (trial / "config.json").write_text(json.dumps(config))
    now = datetime.now(timezone.utc).isoformat()
    (trial / "result.json").write_text(
        json.dumps({"finished_at": now, "verifier": {"started_at": now}})
    )
    checked = []
    monkeypatch.setattr(evaluation, "snapshot_paths", lambda root, path: {"code": path})
    monkeypatch.setattr(evaluation, "verify_sources", lambda root, paths: checked.append(paths))
    monkeypatch.setattr(
        evaluation,
        "ArtifactHandler",
        lambda **kwargs: SimpleNamespace(upload_artifacts=AsyncMock()),
    )
    monkeypatch.setenv("RECOVERY_TEST_LOCATION", "caller-location")
    observed = {}

    class Environment:
        def __init__(self, **kwargs):
            observed.update(kwargs)

        async def start(self):
            import os

            assert os.environ["RECOVERY_TEST_LOCATION"] == "original-location"
            if startup_expires:
                await asyncio.sleep(1)

        empty_dirs = AsyncMock()
        with_default_user = staticmethod(lambda user: nullcontext())
        stop = AsyncMock()

    class Verifier:
        def __init__(self, **kwargs):
            observed["verifier_env"] = kwargs["verifier_env"]

        async def verify(self):
            observed["evaluated"] = True
            paths = observed["trial_paths"]
            assert (
                recovery.checkpoint_hashes(paths.artifacts_dir / "app/output/checkpoints/final")
                == expected
            )
            assert (
                paths.trial_dir / "task-sources/frozen-code.py"
            ).read_text() == "original evaluator"
            (paths.verifier_dir / "status.json").write_text('{"evaluation_status": "completed"}')
            (paths.verifier_dir / "submission.json").write_text(json.dumps({"sha256": expected}))
            return SimpleNamespace(rewards={"accuracy": 0.5})

    monkeypatch.setattr(evaluation, "Verifier", Verifier)

    def execute():
        return asyncio.run(
            recovery.recover(
                root,
                trial,
                "retry",
                Environment,
                "checkpoints/final",
                lambda *args: (
                    {"gpu_devices": "GPU-original"},
                    {"RECOVERY_TEST_LOCATION": "original-location"},
                ),
                verifier_env=lambda remaining: {"remaining": remaining},
            )
        )

    if startup_expires:
        with pytest.raises(TimeoutError):
            execute()
        assert not observed.get("evaluated")
    else:
        execute()
        assert observed["gpu_devices"] == "GPU-original"
        assert 0 < observed["verifier_env"]["remaining"] < 60
    Environment.stop.assert_awaited_once()
    import os

    assert os.environ["RECOVERY_TEST_LOCATION"] == "caller-location"
    assert checked == [{"code": frozen}]
    assert recovery.checkpoint_hashes(model) == expected
    report = json.loads((trial / "regrades/retry/regrade.json").read_text())
    assert report["status"] == ("error" if startup_expires else "completed")
    assert (
        report["original_deadline"]
        == (datetime.fromisoformat(now) + timedelta(seconds=seconds)).isoformat()
    )


@pytest.mark.parametrize(
    "module_name,cls_name",
    [
        ("tasks.post_training_task_b.environment", "PTBEnvironment"),
        ("tasks.post_training_task_n.environment", "PTBEnvironment"),
        ("tasks.jev_rsi_task_b.environment", "JEVEnvironment"),
        ("tasks.jev_rsi_task_n.environment", "JEVEnvironment"),
    ],
)
@pytest.mark.parametrize(
    "gpu_line,expected_ok",
    [
        ("NVIDIA H100 80GB HBM3, GPU-h100-sxm\n", True),
        ("NVIDIA A100-SXM4-80GB, GPU-a100-sxm\n", True),
        ("NVIDIA GeForce RTX 4090, GPU-4090\n", True),
        ("NVIDIA T4, GPU-t4\n", True),
        ("", False),
        ("NVIDIA H100 80GB HBM3, GPU-one\nNVIDIA H100 80GB HBM3, GPU-two\n", False),
    ],
)
def test_gpu_runtime_check_accepts_any_nvidia_gpu_and_enforces_count(
    module_name, cls_name, gpu_line, expected_ok, tmp_path
):
    module = importlib.import_module(module_name)
    env = object.__new__(getattr(module, cls_name))
    env.gpu_device = None
    env.gpu_devices = None
    env.expected_gpus = 1

    async def fake_exec(command, timeout_sec=30):
        if "nvidia-smi" in command:
            return SimpleNamespace(return_code=0, stdout=gpu_line)
        return SimpleNamespace(return_code=0, stdout="{}\n")

    env.exec = fake_exec
    if expected_ok:
        asyncio.run(env._check_runtime(tmp_path))
        assert (tmp_path / "gpu.txt").read_text() == gpu_line
    else:
        with pytest.raises(RuntimeError, match="visible NVIDIA GPU"):
            asyncio.run(env._check_runtime(tmp_path))

    # Selected UUID mismatch must still fail closed for both PTB and JEV.
    env.gpu_device = "GPU-expected"
    env.gpu_devices = ["GPU-expected"]

    async def wrong_uuid_exec(command, timeout_sec=30):
        if "nvidia-smi" in command:
            return SimpleNamespace(return_code=0, stdout="NVIDIA A100-SXM4-80GB, GPU-other\n")
        return SimpleNamespace(return_code=0, stdout="{}\n")

    env.exec = wrong_uuid_exec
    with pytest.raises(RuntimeError, match="selected device"):
        asyncio.run(env._check_runtime(tmp_path))


@pytest.mark.parametrize("task", ["jev_rsi_task_b", "jev_rsi_task_n"])
@pytest.mark.parametrize(
    "preset,expected_key",
    [
        ("configs/agents/claude-code-glm-5.3-flash-max.json", "ANTHROPIC_AUTH_TOKEN"),
        ("configs/agents/codex-gpt-6.2-sol-max.json", "OPENAI_API_KEY"),
    ],
)
def test_jev_dry_run_injects_placeholder_only_for_missing_selected_key(
    task, preset, expected_key, tmp_path, monkeypatch
):
    from infra import env_config

    empty_env_file = tmp_path / "empty.env"
    empty_env_file.write_text("")
    for key in (
        "AGENT_API_KEY",
        "AGENT_BASE_URL",
        "AGENT_MODEL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    launcher = importlib.import_module(f"tasks.{task}.run")
    captured: list[dict[str, str]] = []

    def fake_run_harbor(root, config, env, **kwargs):
        captured.append(dict(env))
        return 0

    monkeypatch.setattr(launcher, "run_harbor", fake_run_harbor)

    # 1. Dry-run in an empty environment injects a placeholder for the selected key.
    with env_config.environment_scope(env_config.load_environment(empty_env_file, environ={})):
        assert launcher.main(["--agent-config", str(ROOT / preset), "--dry-run"]) == 0
    assert captured[-1][expected_key] == "dry-run-placeholder"

    # 2. Dry-run preserves an explicit real key instead of overwriting it.
    with env_config.environment_scope(
        env_config.load_environment(empty_env_file, environ={expected_key: "real-secret-key"})
    ):
        assert launcher.main(["--agent-config", str(ROOT / preset), "--dry-run"]) == 0
    assert captured[-1][expected_key] == "real-secret-key"

    # 3. Non-dry-run never injects a placeholder credential.
    with env_config.environment_scope(env_config.load_environment(empty_env_file, environ={})):
        assert launcher.main(["--agent-config", str(ROOT / preset)]) == 0
    assert expected_key not in captured[-1]
