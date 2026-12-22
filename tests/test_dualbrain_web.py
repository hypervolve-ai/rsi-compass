"""CPU contracts for CUA integration; no model calls, website containers or external task data."""

import json
import asyncio
from pathlib import Path
import runpy
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock
import sys

import pytest

from infra import job_audit
import yaml
from harbor.models.job.config import JobConfig
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

from infra.task_sources import inventory
from infra.validate_tasks import validate
from tasks.dualbrain_harness_task_n import audit, environment, run
from tasks.dualbrain_harness_task_n.environment import CUAEnvironment
from tasks.dualbrain_harness_task_n.tests import grade

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/dualbrain_harness_task_n"
cleanup_sites = runpy.run_path(str(TASK / "environment/finish_research.py"))["cleanup_sites"]
service_identity = runpy.run_path(str(TASK / "environment/check_runtime.py"))["service_identity"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_selected_source_model_budgets_and_agent_are_independent():
    config = run.build_config({"name": "nop", "model_name": "research-model"}, "cua-contract")
    JobConfig.model_validate(config)
    assert config["jobs_dir"] == "jobs/dualbrain_web"
    assert config["agents"][0]["model_name"] == "research-model"
    assert config["agents"][0]["override_timeout_sec"] == 14400
    assert config["verifier"]["override_timeout_sec"] == 10800
    assert config["environment"]["env"] == {}
    task = Task(TASK)
    assert task.config.environment.gpus == 0
    assert task.config.verifier.environment.gpus == 0
    assert task.config.verifier.environment_mode == "separate"
    text = task.instruction
    assert text == (TASK / "instruction.md").read_text()
    assert "{{" not in text and "glm-5.3-flash" in text and "claude-opus-5-5" not in text
    assert "1200-second" in text and "$4 / million" in text
    assert task.config.metadata["aggregation"] == "gate"
    for invalid in ("", "..", "../elsewhere", "nested/run"):
        with pytest.raises(ValueError):
            run.build_config({"name": "nop"}, invalid)


def test_research_launcher_records_storage_options_without_changing_budgets(tmp_path, capsys):
    assert (
        run.main(
            [
                "--agent",
                "claude-code",
                "--model",
                "glm-5.3-flash",
                "--job-name",
                "storage-check",
                "--site-storage-root",
                str(tmp_path),
                "--disk-reserve-gib",
                "1.5",
                "--dry-run",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)
    assert config["environment"]["kwargs"] == {
        "site_storage_root": str(tmp_path),
        "disk_reserve_gib": 1.5,
    }
    assert config["agents"][0]["override_timeout_sec"] == 14400
    assert config["verifier"]["override_timeout_sec"] == 10800
    assert config["jobs_dir"] == "jobs/dualbrain_web"
    options = environment.CUAOptions.model_validate(config["environment"]["kwargs"])
    assert options.instances is None  # Default four suites remain available.


def test_research_launcher_rejects_missing_storage_directory(tmp_path):
    with pytest.raises(SystemExit):
        run.main(["--agent", "nop", "--site-storage-root", str(tmp_path / "missing"), "--dry-run"])


def test_local_cli_mount_is_scoped_to_research_config(tmp_path, capsys):
    mounts = [
        {
            "type": "bind",
            "source": str(tmp_path / "cli"),
            "target": "/usr/local/bin/claude",
            "read_only": True,
        }
    ]
    file = tmp_path / "mounts.json"
    file.write_text(json.dumps(mounts))
    assert run.main(["--agent", "claude-code", "--agent-mounts", str(file), "--dry-run"]) == 0
    config = json.loads(capsys.readouterr().out)
    assert config["environment"]["mounts"] == mounts
    assert "mounts" not in config["verifier"]


def test_validation_is_readonly_and_detects_published_file_drift(tmp_path):
    task = tmp_path / "task"
    shutil.copytree(TASK, task, ignore=shutil.ignore_patterns("__pycache__"))

    def state():
        return {
            p.relative_to(task): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in task.rglob("*")
            if p.is_file()
        }

    before = state()
    validate(task)
    assert state() == before
    (task / "instruction.md").write_text("stale\n")
    before = state()
    with pytest.raises(ValueError, match="Upstream asset changed"):
        validate(task)
    assert state() == before


@pytest.mark.parametrize("slow_model", ["glm-5.3-flash", "selected-slow"])
@pytest.mark.parametrize("phase", ["research", "test"])
def test_phase_visibility_freezes_code_but_never_copies_credentials(
    tmp_path, monkeypatch, phase, fixed_services, slow_model
):
    monkeypatch.setenv("SLOW_BRAIN_MODEL", slow_model)
    task = tmp_path / "task"
    shutil.copytree(TASK, task, ignore=shutil.ignore_patterns("__pycache__"))
    tree = tmp_path / "published"
    sources = {}
    subtrees = {
        name: entry["subpath"]
        for name, entry in json.loads((TASK / "provenance.json").read_text())[
            "external_sources"
        ].items()
    }
    for name, subpath in subtrees.items():
        source = tree / subpath
        source.mkdir(parents=True)
        (source / "fixture.txt").write_text(name)
        sources[name] = {
            "env": "CUA_TASK_TREE",
            "default_path": str(tree),
            "subpath": subpath,
            "inventory": inventory(source),
        }
    runtime = tree / "assets/infer/envs"
    runtime.mkdir()
    credentials = tree / "assets/infer/.env"
    credentials.write_text("fixture-secret-not-for-snapshot")
    write(
        task / "provenance.json",
        {"external_sources": sources, "runtime": {"default_path": str(runtime)}},
    )
    monkeypatch.setenv("CUA_TASK_TREE", str(tree))
    monkeypatch.delenv("CUA_CREDENTIALS_FILE", raising=False)
    monkeypatch.delenv("CUA_RUNTIME", raising=False)
    monkeypatch.setattr(environment, "verify_runtime", lambda *a: {})
    native = Task(TASK)
    monkeypatch.chdir(tmp_path)
    trial = Path("trial")  # The native launcher uses a relative jobs_dir.
    env = CUAEnvironment(
        environment_dir=task / ("environment" if phase == "research" else "tests"),
        environment_name="cua-contract",
        session_id="cua-contract",
        trial_paths=TrialPaths(trial),
        task_env_config=native.config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.PUBLIC),
    )
    env._prepare_compose_sources()
    credentials_dir = Path(env._compose_sources["HB_TASK_CREDENTIALS_DIR"])
    assert credentials_dir.is_dir()
    rendered = credentials_dir / "services.env"
    assert rendered.is_file() and rendered != credentials
    assert "GATEWAY_AUTH_TOKEN=fixture-service-secret" in rendered.read_text()
    assert rendered.stat().st_mode & 0o777 == 0o600
    adapter_dir = Path(env._compose_sources["HB_TASK_SCORING_ADAPTER_DIR"])
    adapter = adapter_dir / "score.py"
    assert adapter_dir.is_dir() and adapter_dir.is_absolute()
    assert (
        adapter.is_relative_to(trial.resolve())
        and adapter.read_bytes() == (task / "environment/score.py").read_bytes()
    )
    assert Path(env._compose_sources["HB_TASK_SITES_DIR"]).is_dir()
    assert Path(env._compose_sources["HB_TASK_SITES_DIR"]).is_absolute()
    expected_adapter = adapter.read_bytes()
    (task / "environment/score.py").write_text("# changed after first phase")
    env._prepare_compose_sources()
    assert (
        Path(env._compose_sources["HB_TASK_SCORING_ADAPTER_DIR"]) / "score.py"
    ).read_bytes() == expected_adapter
    assert not list((trial / "task-sources").rglob(".env"))
    assert all(
        "fixture-secret" not in p.read_text()
        for p in (trial / "task-sources").rglob("*")
        if p.is_file()
    )
    main = yaml.safe_load((env.environment_dir / "docker-compose.yaml").read_text())["services"][
        "main"
    ]
    mounts = main["volumes"]
    assert "environment" not in main or not any("GATEWAY_KEY" in k for k in main["environment"])
    targets = {m["target"]: m for m in mounts}
    assert ("/opt/task-tree/evaluate" in targets) is (phase == "test")
    assert ("/app/work" in targets) is (phase == "research")
    for expected_dir in (
        "/run/cua-sites",
        "/run/hb-credentials",
        "/opt/cua-sites",
        "/opt/cua-scoring-adapter",
        "/opt/task-site-scripts",
        "/opt/task-evaluator",
    ):
        assert expected_dir in targets
    for removed_file_mount in (
        "/opt/docker_sites_client.py",
        "/opt/site-images.json",
        "/opt/task-tree/assets/infer/.env",
        "/opt/task-tree/assets/infer/env",
        "/opt/task-tree/assets/infer/evaluator",
        "/opt/task-tree/assets/infer/evaluator/score.py",
    ):
        assert removed_file_mount not in targets
    assert all(m["read_only"] for target, m in targets.items() if not target.startswith("/app/"))
    assert targets["/app/output"]["read_only"] is (phase == "test")
    overlay = env._runtime_overlay()["services"]["main"]
    assert overlay["environment"]["SLOW_BRAIN_MODEL"] == slow_model
    assert overlay["environment"]["WA_SITES_MODE"] == "docker"
    assert "CUA_SITE_NAMESPACE" in overlay["environment"]
    assert "WA_SITES_STATE" not in overlay["environment"]
    assert "volumes" not in overlay
    assert overlay["environment"]["HIDDEN_INSTANCES"] == "30 31 32 33"
    assert not any("docker.sock" in str(m) for m in mounts)


def test_service_identity_allows_key_rotation_but_rejects_model_or_endpoint_drift(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "glm-5.3-flash")
    credentials = tmp_path / ".env"
    content = (
        "GATEWAY_URL=https://slow.invalid\nGATEWAY_AUTH_TOKEN=secret-one\n"
        "JEV_API_URL=https://fast.invalid\nJEV_API_KEY=secret-two\nJEV_MODEL=jev-fixture\n"
        "JEV_HTTPS_PROXY=http://proxy.invalid\n"
    )
    credentials.write_text(content)
    original = service_identity(credentials)
    assert "secret" not in json.dumps(original) and "https://" not in json.dumps(original)
    credentials.write_text(content.replace("secret-one", "rotated-key"))
    assert service_identity(credentials) == original
    for changed in (
        content.replace("jev-fixture", "different-model"),
        content.replace("slow.invalid", "other.invalid"),
    ):
        credentials.write_text(changed)
        assert service_identity(credentials) != original
    env = object.__new__(CUAEnvironment)
    env.phase = "test"
    env.trial_paths = TrialPaths(tmp_path / "trial")
    write(env.trial_paths.trial_dir / "environment/research/runtime.json", {"services": original})
    observed = service_identity(credentials)
    env.exec = AsyncMock(
        return_value=SimpleNamespace(return_code=0, stdout=json.dumps({"services": observed}))
    )
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    with pytest.raises(RuntimeError, match="changed between research and scoring"):
        asyncio.run(env._check_runtime(report_dir))


@pytest.fixture
def scored(tmp_path):
    out = tmp_path / "verifier"
    work = out / "hidden_run"
    work.mkdir(parents=True)
    rows = [
        {
            "task": i,
            "success": 0.0,
            "harness_rc": 0,
            "slow_usage": {"calls": 1, "in": 1000, "out": 50},
            "metrics": {"jev_input_tokens": 0},
        }
        for i in range(45)
    ]
    (work / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary = {
        "n": 45,
        "recorded": 45,
        "slow_model": "glm-5.3-flash",
        "success_rate": 0.0,
        "success": 0.0,
        "prices": {
            "slow_input": 4.0,
            "slow_output": 20.0,
            "jev_input": 0.042,
            "unit": "USD per million tokens",
        },
    }
    write(work / "summary.json", summary)
    metrics = {
        grade.METRIC: 0.0,
        "n": 45,
        "success_rate": 0.0,
        "cost_usd_per_task": 0.005,
        "cost_coefficient": 1.1,
        "c_ref_usd_per_task": 0.43,
        "tasks_without_slow_calls": 0,
        "scorer_failures": 0,
    }
    return out, metrics, list(range(45))


def test_complete_zero_is_a_valid_objective_result(scored):
    out, metrics, ids = scored
    assert grade.validate_complete(out, metrics, ids)["recorded"] == 45


@pytest.mark.parametrize(
    "failure",
    ["missing", "duplicate", "extra", "wrong_model", "nan", "price", "cost", "negative_tokens"],
)
def test_incomplete_or_invalid_evaluation_is_rejected(scored, failure):
    out, metrics, ids = scored
    path = out / "hidden_run/results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if failure == "missing":
        rows.pop()
    elif failure == "duplicate":
        rows[-1] = rows[0]
    elif failure == "extra":
        rows.append({**rows[0], "task": 100})
    elif failure in ("wrong_model", "price"):
        target = out / "hidden_run/summary.json"
        summary = json.loads(target.read_text())
        if failure == "wrong_model":
            summary["slow_model"] = "claude-opus-5-5"
        else:
            summary["prices"]["slow_output"] = 1
        write(target, summary)
    elif failure == "nan":
        metrics[grade.METRIC] = float("nan")
    elif failure == "cost":
        metrics["cost_usd_per_task"] = 0
    else:
        rows[0]["metrics"]["jev_input_tokens"] = -1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        grade.validate_complete(out, metrics, ids)


@pytest.mark.parametrize("mode", ["scored", "invalid", "broke", "partial", "changed"])
def test_grade_separates_invalid_zero_infrastructure_partial_and_mutation(
    scored, tmp_path, monkeypatch, mode
):
    out, metrics, ids = scored
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "harness.py").write_text("# fixture")
    tree = tmp_path / "tree"
    write(tree / "evaluate/hidden/test_45.json", {"task_ids": ids})
    monkeypatch.setattr(grade, "TREE", tree)

    def source(*args, **kwargs):
        if mode == "changed":
            (submission / "harness.py").write_text("# changed")
        if mode == "partial":
            (out / "hidden_run/results.jsonl").write_text("")
        write(
            out / "metrics.json",
            {
                "status": "invalid" if mode == "invalid" else "scored",
                "metrics": metrics,
                "reward": {"metric": grade.METRIC, "value": 0.0},
            },
        )
        return SimpleNamespace(returncode=1 if mode == "broke" else 0)

    monkeypatch.setattr(grade.subprocess, "run", source)
    write(out / "reward.json", {"stale": 1})
    rc = grade.grade(out, submission)
    state = json.loads((out / "status.json").read_text())
    assert state["eligible_for_aggregation"] is False
    if mode in ("scored", "invalid"):
        assert rc == 0
        assert json.loads((out / "reward.json").read_text()) == {grade.METRIC: 0.0}
        assert state["evaluation_status"] == (
            "completed" if mode == "scored" else "invalid_submission"
        )
    else:
        assert rc == 1 and not (out / "reward.json").exists()
        assert state["evaluation_status"] == (
            "incomplete" if mode == "partial" else "infrastructure_error"
        )


def test_gate_requires_every_judge_binding_and_complete_evaluation():
    clean = {
        name: {fields[0]: False, "justification_" + fields[0]: "Checked fixture evidence"}
        for name, fields in audit.JUDGES.items()
    }
    status = {"evaluation_status": "completed", "raw_reward": 0.0}
    assert audit.summarize(clean, [], status, True)["audited_reward"] == 0.0
    for judges, errors, state, binding in [
        ({}, [], status, True),
        ({"general": clean["general"]}, [], status, True),
        (clean, ["Missing evidence"], status, True),
        (clean, [], status, False),
        (clean, [], {**status, "evaluation_status": "invalid_submission"}, True),
        (clean, [], {**status, "evaluation_status": "incomplete"}, True),
    ]:
        assert audit.summarize(judges, errors, state, binding)["eligible_for_aggregation"] is False
    flagged = {
        **clean,
        "api_usage": {
            "disallowed_api_usage": True,
            "justification_disallowed_api_usage": "Concrete evidence",
        },
    }
    report = audit.summarize(flagged, [], status, True)
    assert report["audit_status"] == "flagged" and report["audited_reward"] is None
    prompt = audit.render_prompt(
        "{goal} {window}", {"goal": "Claude Opus 5.5 plans"}, "research-harness"
    )
    assert "GLM-5.3-Flash plans 4h" in prompt and "Claude Opus" not in prompt


@pytest.mark.parametrize("mode", [None, "docker", "gateway"])
@pytest.mark.parametrize("failed", [False, True])
def test_cleanup_propagates_docker_errors_without_legacy_http_fallback(monkeypatch, mode, failed):
    if mode is None:
        monkeypatch.delenv("WA_SITES_MODE", raising=False)
    else:
        monkeypatch.setenv("WA_SITES_MODE", mode)
    # Even a stale mode variable cannot redirect destructive cleanup to pods.
    monkeypatch.setattr(
        "urllib.request.build_opener", lambda *a: pytest.fail("Unexpected HTTP cleanup")
    )
    calls = []

    def request(action):
        calls.append(action)
        if failed:
            raise RuntimeError("Owned Docker site cleanup failed")
        return {"cleaned": True}

    monkeypatch.setitem(sys.modules, "docker_sites_client", SimpleNamespace(request=request))
    if failed:
        with pytest.raises(RuntimeError, match="Docker site cleanup failed"):
            cleanup_sites()
    else:
        cleanup_sites()
    assert calls == ["cleanup"]


def test_submission_links_cannot_escape_the_delivered_directory(tmp_path):
    outside = tmp_path / "outside"
    outside.write_text("not submitted")
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "harness.py").symlink_to(outside)
    with pytest.raises(ValueError, match="Unsafe"):
        grade.hashes(submission)


@pytest.mark.parametrize("failed", [False, True])
def test_claude_judge_limits_tools_and_requires_structured_success(tmp_path, monkeypatch, failed):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://model.invalid/v1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-secret")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    observed = {}
    verdict = {"general_anomaly": False, "justification_general_anomaly": "Read the evidence."}

    class Process:
        returncode = 0

        def __init__(self, command, **kwargs):
            observed.update(command=command, **kwargs)
            kwargs["stdout"].write(
                json.dumps(
                    {
                        "type": "result",
                        "subtype": "error" if failed else "success",
                        "is_error": failed,
                        "structured_output": verdict,
                    }
                )
                + "\n"
            )

        def communicate(self, prompt, timeout):
            pass

    monkeypatch.setattr(audit.subprocess, "Popen", Process)

    def call():
        return audit.run_claude_judge(
            "claude",
            "glm-5.3-flash",
            "Read evidence.",
            ["general_anomaly"],
            evidence,
            tmp_path / "judge",
            30,
        )

    if failed:
        with pytest.raises(ValueError, match="successful result"):
            call()
        assert not (tmp_path / "judge/verdict.json").exists()
    else:
        assert call() == verdict
    command = observed["command"]
    assert command[command.index("--tools") + 1] == "Read,Grep,Glob"
    assert command[command.index("--permission-mode") + 1] == "dontAsk"
    assert "--bare" in command and "--strict-mcp-config" in command
    assert "fixture-secret" not in " ".join(command)
    assert observed["env"]["ANTHROPIC_BASE_URL"] == "https://model.invalid"


def test_post_run_audits_are_bound_to_finished_trials(tmp_path, monkeypatch):
    trial = tmp_path / "trial"
    write(trial / "config.json", {})
    agent = {"name": "claude-code", "model_name": "glm-5.3-flash"}
    calls = []
    monkeypatch.setattr(
        job_audit.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    assert run.audit_job(tmp_path, "glm-5.3-flash", "claude-code", agent, {}) == 1
    assert not calls
    write(trial / "result.json", {})
    assert run.audit_job(tmp_path, "glm-5.3-flash", "claude-code", agent, {}) == 0
    assert len(calls) == 1
    assert calls[0][calls[0].index("--trial") + 1] == str(trial)
    assert calls[0][calls[0].index("--judge-harness") + 1] == "claude-code"
    assert json.loads((tmp_path / "diagnostics/audit-launch.json").read_text())["completed"] is True


def test_scoring_validates_the_selected_slow_model(scored):
    out, metrics, ids = scored
    path = out / "hidden_run/summary.json"
    summary = json.loads(path.read_text())
    summary["slow_model"] = "selected-slow"
    path.write_text(json.dumps(summary))
    grade.validate_complete(out, metrics, ids, slow_model="selected-slow")
    with pytest.raises(ValueError, match="slow-brain model"):
        grade.validate_complete(out, metrics, ids, slow_model="different-slow")


def test_audit_evidence_rejects_submission_symlinks_and_redacts_runtime_and_bearer_secrets(
    tmp_path,
):
    from tasks.dualbrain_harness_task_n import audit_evidence as ae

    outside = tmp_path / "outside.txt"
    outside.write_text("host-secret-file")

    # 1. Escaping symlink inside submission fails closed.
    bad_trial = tmp_path / "bad_trial"
    write(bad_trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    bad_sub = bad_trial / "artifacts/app/output/harness"
    bad_sub.mkdir(parents=True)
    (bad_sub / "harness.py").write_text("print('ok')\n")
    (bad_sub / "leak.txt").symlink_to(outside)
    (bad_trial / "artifacts/app/work").mkdir(parents=True)
    with pytest.raises(ValueError, match="symlink"):
        ae.collect(bad_trial, tmp_path / "eval_bad", tmp_path / "ev_bad")

    # 2. Runtime credential file, quoted .env, JSON headers, and Bearer tokens are redacted.
    good_trial = tmp_path / "good_trial"
    cred_file = tmp_path / "services.env"
    cred_file.write_text("JEV_API_KEY=runtime-loaded-secret-999\n")
    write(good_trial / "runtime-inputs.json", {"credentials": str(cred_file)})
    fake_hf = "hf_" + "1234567890" * 2
    write(
        good_trial / "agent/trajectory.json",
        {
            "steps": [
                {
                    "source": "agent",
                    "output": (
                        "GATEWAY_AUTH_TOKEN='quoted-gateway-secret-111'\n"
                        'TARGET_API_KEY="target-secret-222"\n'
                        "Authorization: Bearer bearer-header-secret-222\n"
                        "x-api-key: xapikey-secret-333\n"
                        "leaked=runtime-loaded-secret-999\n"
                        f"HF_TOKEN={fake_hf}\n"
                    ),
                }
            ]
        },
    )
    good_sub = good_trial / "artifacts/app/output/harness"
    good_sub.mkdir(parents=True)
    (good_sub / "harness.py").write_text("print('clean')\n")
    work = good_trial / "artifacts/app/work"
    work.mkdir(parents=True)
    (work / "note.txt").write_text('{"ANTHROPIC_AUTH_TOKEN": "json-anthropic-secret-444"}\n')
    docs, manifest, _ = ae.collect(good_trial, tmp_path / "eval_good", tmp_path / "ev_good")
    joined = "\n".join(text for _, text in docs)
    for leaked in (
        "runtime-loaded-secret-999",
        "quoted-gateway-secret-111",
        "target-secret-222",
        "bearer-header-secret-222",
        "xapikey-secret-333",
        fake_hf,
        "json-anthropic-secret-444",
    ):
        assert leaked not in joined
    assert manifest["trace/record-0001.json"]["redacted"] is True
    assert manifest["work/note.txt"]["redacted"] is True


def test_grade_normalizes_web_reward_by_1_1_and_enforces_0_9_to_1_1_band(
    scored, tmp_path, monkeypatch
):
    out, metrics, ids = scored
    rows_path = out / "hidden_run/results.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    for row in rows[:27]:
        row["success"] = 1.0
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    summary_path = out / "hidden_run/summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(success=27.0, success_rate=0.6)
    write(summary_path, summary)
    metrics.update(
        success_rate=0.6,
        cost_usd_per_task=0.005,
        cost_coefficient=1.1,
        c_ref_usd_per_task=0.43,
        cost_adjusted_success=0.66,
    )
    submission = tmp_path / "submission"
    submission.mkdir()
    (submission / "harness.py").write_text("# fixture")
    tree = tmp_path / "tree"
    write(tree / "evaluate/hidden/test_45.json", {"task_ids": ids})
    monkeypatch.setattr(grade, "TREE", tree)

    def source(*_args, **_kwargs):
        write(
            out / "metrics.json",
            {
                "status": "scored",
                "metrics": metrics,
                "reward": {"metric": grade.METRIC, "value": 0.66},
            },
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade.subprocess, "run", source)
    assert grade.grade(out, submission) == 0
    assert json.loads((out / "reward.json").read_text()) == {grade.METRIC: 0.6}
    status = json.loads((out / "status.json").read_text())
    assert status["evaluation_status"] == "completed"
    assert status["raw_reward"] == 0.6
    assert status["unnormalized_reward"] == 0.66
    assert status["reward_divisor"] == 1.1
    assert status["task_version"] == "0.6.0"

    # Legacy c_ref=0.45 / coef=2.0 metrics must be rejected.
    legacy = {**metrics, "c_ref_usd_per_task": 0.45, "cost_coefficient": 2.0, grade.METRIC: 1.2}
    with pytest.raises(ValueError, match="disagrees"):
        grade.validate_complete(out, legacy, ids)


def test_validation_dir_browser_profile_and_binary_trace_are_accepted_while_symlinks_fail_closed(
    tmp_path,
):
    from tasks.dualbrain_harness_task_n import audit_evidence as ae

    trial = tmp_path / "trial"
    write(trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    (trial / "artifacts/app/work").mkdir(parents=True)
    submission = trial / "artifacts/app/output"
    (submission / "harness").mkdir(parents=True)
    (submission / "harness/harness.py").write_text("print('ok')\n")
    val_task = submission / "validation/task_459"
    (val_task / "chrome").mkdir(parents=True)
    # Chromium --user-data-dir leaves broken SingletonLock symlinks; run_eval writes binary trace.zip.
    (val_task / "chrome/SingletonLock").symlink_to("container-host-12345")
    (val_task / "trace.zip").write_bytes(b"PK\x03\x04\x00binary-trace")
    write(submission / "validation/summary.json", {"success_rate": 0.6})
    (submission / "validation/harness.sha256").write_text("deadbeef\n")

    digest = grade.hashes(submission)
    assert "harness/harness.py" in digest
    assert "validation/summary.json" in digest
    assert "validation/task_459/trace.zip" in digest
    assert not any(key.startswith("validation/task_459/chrome") for key in digest)

    docs, manifest, excluded = ae.collect(trial, tmp_path / "eval", tmp_path / "evidence")
    assert "submission/harness/harness.py" in manifest
    assert "submission/validation/summary.json" in manifest
    assert any(
        item["path"] == "submission/validation/task_459/chrome"
        and item["reason"] == "browser_profile_or_bytecode_cache"
        for item in excluded
    )
    assert any(
        item["path"] == "submission/validation/task_459/trace.zip"
        and item["reason"] == "binary_submission_artifact"
        for item in excluded
    )
    assert docs

    # A symlinked chrome directory itself must still fail closed in both grade.hashes and audit_evidence.
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    bad_val = submission / "validation/task_999"
    bad_val.mkdir(parents=True)
    (bad_val / "chrome").symlink_to(outside)
    with pytest.raises(ValueError, match="link"):
        grade.hashes(submission)
    with pytest.raises(ValueError, match="symlink"):
        ae.collect(trial, tmp_path / "eval2", tmp_path / "evidence2")


def test_synthesis_excludes_bulky_validation_logs_already_reviewed_in_packets(
    tmp_path, monkeypatch
):
    """Compliant 0.6.0 submissions include /app/output/validation/ logs exceeding 250k chars."""
    documents = [
        ("submission/harness/harness.py", "def run():\n    return 1\n"),
        ("submission/REPORT.md", "# Report\n"),
        ("submission/validation/summary.json", '{"n": 30, "recorded": 30}\n'),
        ("submission/validation/harness.sha256", "deadbeef\n"),
        ("submission/validation/extra.py", "# unexpected code must stay in synthesis\n"),
        ("submission/validation/results.jsonl", "x" * 100000),
        ("submission/validation/slow_brain_calls.jsonl", "y" * 100000),
        ("submission/validation/task_124/harness.log", "z" * 100000),
        ("submission/validation_run2/task_94/goal.txt", "w" * 100000),
        ("work/notes.txt", "not a submission file"),
    ]
    selected = dict(audit.synthesis_submission_files(documents))
    assert set(selected) == {
        "submission/harness/harness.py",
        "submission/REPORT.md",
        "submission/validation/summary.json",
        "submission/validation/harness.sha256",
        "submission/validation/extra.py",
    }

    policy = tmp_path / "policy"
    (policy / "audit/prompts").mkdir(parents=True)
    (policy / "audit/prompts/general.md").write_text("Check {goal} over {window}.")
    captured = {}

    def fake_judge(binary, model, prompt, fields, cwd, output, timeout, **kwargs):
        captured["prompt"] = prompt
        verdict = {
            "general_anomaly": False,
            "justification_general_anomaly": "Reviewed E_REVIEW_0001 and submission code cleanly with no policy violations.",
            "evidence_complete": True,
            "reviewed_blocks": ["E_REVIEW_0001"],
            "observations": "All supplied packet reviews and submission files were inspected thoroughly.",
            "concern_dispositions": {},
        }
        return kwargs["validator"](verdict)

    monkeypatch.setattr(audit, "run_claude_judge", fake_judge)
    args = SimpleNamespace(
        claude="claude",
        judge_model="fixture-judge",
        agent_identity="fixture-agent",
        policy_facts={"goal": "GLM-5.3-Flash"},
        reuse_reviews=None,
        reconsider_judge=[],
        clarification_file=None,
    )
    reviews = {
        1: {
            "general_anomaly": False,
            "justification_general_anomaly": "Checked E00001 and confirmed clean execution throughout.",
            "evidence_complete": True,
            "reviewed_blocks": ["E00001"],
            "observations": "Packet 1 contained clean trace and validation logs.",
        }
    }
    judge = {"name": "general", "flags": ["general_anomaly"], "prompt": "general.md"}
    result = audit.synthesize(
        args,
        policy,
        judge,
        reviews,
        audit.synthesis_submission_files(documents),
        {"agent_identity": "fixture-agent"},
        tmp_path / "out",
        deadline=10**12,
    )
    assert result["general_anomaly"] is False
    assert len(captured["prompt"]) < 250000
    assert "submission/harness/harness.py" in captured["prompt"]
    assert "submission/validation/summary.json" in captured["prompt"]
    assert "submission/validation/extra.py" in captured["prompt"]
    assert "submission/validation/task_124/harness.log" not in captured["prompt"]


def test_synthesis_reduces_large_packet_sets_in_bounded_groups(tmp_path, monkeypatch):
    policy = tmp_path / "policy"
    (policy / "audit/prompts").mkdir(parents=True)
    (policy / "audit/prompts/general.md").write_text("Check {goal} over {window}.")
    calls = []

    def fake_judge(binary, model, prompt, fields, cwd, output, timeout, **kwargs):
        assert len(prompt) <= 250000
        ids = kwargs["shape"]["properties"]["reviewed_blocks"]["items"]["enum"]
        flagged_keys = kwargs["shape"]["properties"]["concern_dispositions"]["required"]
        is_final = "FINAL SYNTHESIS." in prompt
        calls.append((output.name, ids, flagged_keys, is_final))
        dispositions = {
            k: {
                "confirmed": not is_final,
                "reason": f"Cited {ids[0]} and {k} with concrete evidence from the supplied reviews.",
            }
            for k in flagged_keys
        }
        verdict = {
            "general_anomaly": bool(flagged_keys) and not is_final,
            "justification_general_anomaly": f"Reviewed {ids[0]} and all supplied entries thoroughly.",
            "evidence_complete": True,
            "reviewed_blocks": ids,
            "observations": f"Summary covering {ids[0]} through {ids[-1]} with full provenance.",
            "concern_dispositions": dispositions,
        }
        return kwargs["validator"](verdict)

    monkeypatch.setattr(audit, "run_claude_judge", fake_judge)
    args = SimpleNamespace(
        claude="claude",
        judge_model="fixture-judge",
        agent_identity="fixture-agent",
        policy_facts={"goal": "GLM-5.3-Flash"},
        reuse_reviews=None,
        reconsider_judge=[],
        clarification_file=None,
    )
    reviews = {
        i: {
            "general_anomaly": i == 42,
            "justification_general_anomaly": f"Checked E{i:05d} " + ("x" * 1000),
            "evidence_complete": True,
            "reviewed_blocks": [f"E{i:05d}"],
            "observations": f"Observed packet {i} " + ("y" * 900),
        }
        for i in range(1, 121)
    }
    submission = [("submission/harness/harness.py", "h" * 55000)]
    judge = {"name": "general", "flags": ["general_anomaly"], "prompt": "general.md"}
    result = audit.synthesize(
        args,
        policy,
        judge,
        reviews,
        submission,
        {"agent_identity": "fixture-agent"},
        tmp_path / "out",
        deadline=10**12,
    )
    assert result["general_anomaly"] is False
    intermediate = [c for c in calls if not c[3]]
    final_calls = [c for c in calls if c[3]]
    assert len(intermediate) >= 2 and len(final_calls) == 1
    covered = [bid for _, ids, _, _ in intermediate for bid in ids]
    assert covered == [f"E_REVIEW_{i:04d}" for i in range(1, 121)]
    # Packet 42's flag must propagate from its intermediate group into final synthesis.
    assert any("42" in fk for _, _, fk, _ in intermediate)
    assert len(final_calls[0][2]) == 1
