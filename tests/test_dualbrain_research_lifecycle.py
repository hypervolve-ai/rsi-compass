"""Research-harness launch/recovery and audit evidence contracts; no service calls."""

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.job.config import JobConfig

from tasks.dualbrain_harness_task_b import audit, audit_evidence as ae, regrade, run


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_research_agent_identity_is_independent_of_fixed_budgets():
    config = run.build_config({"name": "nop", "model_name": "research-choice"}, "retrieval-check")
    JobConfig.model_validate(config)
    assert config["jobs_dir"] == "jobs/dualbrain_research"
    assert config["agents"][0] == {
        "name": "nop",
        "model_name": "research-choice",
        "override_timeout_sec": 14400,
    }
    assert config["verifier"]["override_timeout_sec"] == 21600
    assert config["environment"]["import_path"].endswith(":ResearchEnvironment")
    for invalid in ("", "..", "../elsewhere", "nested/run"):
        with pytest.raises(ValueError):
            run.build_config({"name": "nop"}, invalid)
    with pytest.raises(ValueError):
        run.build_config({})


def test_dry_run_local_agent_mount_does_not_expand_verifier_visibility(tmp_path, capsys):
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
    assert (
        run.main(
            [
                "--agent",
                "claude-code",
                "--model",
                "research-choice",
                "--agent-mounts",
                str(file),
                "--dry-run",
            ]
        )
        == 0
    )
    config = json.loads(capsys.readouterr().out)
    assert config["environment"]["mounts"] == mounts
    assert "mounts" not in config["verifier"]


@pytest.mark.parametrize("mode", ["new", "recover"])
def test_cli_selects_explicit_regrade_mode(monkeypatch, mode):
    execute = AsyncMock(return_value=0)
    monkeypatch.setattr(regrade, "regrade", execute)
    assert run.main(["regrade", "--mode", mode, "--trial", "/original", "--name", "attempt"]) == 0
    args = execute.await_args.args[0]
    assert args.mode == mode and args.trial == Path("/original")


@pytest.mark.parametrize(
    "extra", [[], ["--mode", "new", "--reason", "repair"], ["--mode", "recover", "--hours", "4"]]
)
def test_cli_rejects_ambiguous_mode_or_budget_override(monkeypatch, extra):
    execute = AsyncMock()
    monkeypatch.setattr(regrade, "regrade", execute)
    with pytest.raises(SystemExit) as error:
        run.main(["regrade", "--trial", "/original", "--name", "attempt", *extra])
    assert error.value.code == 2
    execute.assert_not_awaited()


@pytest.fixture
def trial(tmp_path):
    root = tmp_path / "trial"
    output = root / "artifacts/app/output"
    (output / "harness").mkdir(parents=True)
    (output / "harness/harness.py").write_text("# fixed retrieval harness\n")
    start = datetime.now(timezone.utc)
    config = {
        "task": {"path": str(regrade.ROOT)},
        "environment": {
            "env": {"HTTP_PROXY": "http://original-proxy", "UNRELATED_SECRET": "not copied"}
        },
        "verifier": {"override_timeout_sec": 60},
    }
    write(root / "config.json", config)
    write(
        root / "result.json",
        {"finished_at": start.isoformat(), "verifier": {"started_at": start.isoformat()}},
    )
    write(root / "environment/research/collection.json", {"completed": True})
    write(root / "environment/research/runtime.json", {"services": {"slow_model": "glm-5.3-flash"}})
    write(root / "environment/test/container.json", {"nano_cpus": 2 * 10**9, "memory": 8 * 1024**3})
    write(root / "verifier/submission.json", {"sha256": regrade.hashes(output)})
    runtime = {"runtime": "/original/envs", "credentials": "/original/credentials.env"}
    write(root / "runtime-inputs.json", runtime)
    args = SimpleNamespace(
        mode="new",
        trial=root,
        name="retry",
        reason=None,
        audit_model=None,
        auth_env_file=None,
        agent_identity="fixture",
    )
    return SimpleNamespace(root=root, args=args, start=start, config=config, runtime=runtime)


@pytest.mark.parametrize("legacy", [None, "dualbrain_research", "dualbrain_research_glm"])
@pytest.mark.parametrize("mode", ["new", "recover"])
@pytest.mark.parametrize("slow_model", ["glm-5.3-flash", "selected-slow"])
def test_regrade_restores_input_identity_and_preserves_recovery_deadline(
    trial, monkeypatch, mode, slow_model, legacy
):
    case = trial
    if legacy:
        case.config["task"]["path"] = str(regrade.ROOT.with_name(legacy))
        write(case.root / "config.json", case.config)
    original_config = (case.root / "config.json").read_bytes()
    case.args.mode = mode
    monkeypatch.setenv("SLOW_BRAIN_MODEL", "wrong-current-model")
    services = {"slow_model": slow_model, "fast_model": "original-fast"}
    write(case.root / "environment/research/runtime.json", {"services": services})
    deadline = case.start + timedelta(seconds=60)
    monkeypatch.setenv("HTTP_PROXY", "http://today-proxy")
    monkeypatch.setenv("RESEARCH_RUNTIME", "/different/runtime")
    monkeypatch.setattr(regrade, "snapshot_paths", lambda *args: {})
    monkeypatch.setattr(regrade, "verify_sources", lambda *args: None)
    monkeypatch.setattr(
        regrade, "recovery_context", lambda *args, **kwargs: (case.config, deadline)
    )
    task = SimpleNamespace(config=SimpleNamespace(verifier=SimpleNamespace(timeout_sec=10800)))
    monkeypatch.setattr(regrade, "Task", lambda path: task)

    async def execute(plan, report, path):
        assert plan.deadline == (deadline if mode == "recover" else None)
        assert plan.timeout_sec == 10800
        assert plan.environment_kwargs == {
            "persistent_env": {"HTTP_PROXY": "http://original-proxy"},
            "override_cpus": 2.0,
            "override_memory_mb": 8192.0,
        }
        assert json.loads((path.parent / "runtime-inputs.json").read_text()) == {
            **case.runtime,
            "service_models": {"SLOW_BRAIN_MODEL": slow_model, "JEV_MODEL": "original-fast"},
        }
        assert plan.source_snapshot == case.root / "task-sources"
        assert plan.submission.expected_hashes == regrade.hashes(case.root / "artifacts/app/output")
        write(
            path.parent / "environment/test/runtime.json",
            {"services": services},
        )
        await plan.before_verify(None)
        report.update(status="completed", metrics={})

    monkeypatch.setattr(regrade, "run_evaluation", execute)
    assert asyncio.run(regrade.regrade(case.args)) == 0
    record = json.loads((case.root / "regrades/retry/regrade.json").read_text())
    assert record["mode"] == mode
    assert (case.root / "config.json").read_bytes() == original_config
    if mode == "recover":
        assert record["original_deadline"] == deadline.isoformat()
    else:
        assert "original_deadline" not in record


def test_regrade_rejects_changed_artifact_before_new_output(trial, monkeypatch):
    (trial.root / "artifacts/app/output/harness/harness.py").write_text("changed")
    monkeypatch.setattr(
        regrade, "run_evaluation", lambda *args: pytest.fail("Changed artifact reached evaluation")
    )
    with pytest.raises(ValueError, match="differs"):
        asyncio.run(regrade.regrade(trial.args))
    assert not (trial.root / "regrades/retry").exists()


def test_new_regrade_rejects_another_task(trial):
    trial.config["task"]["path"] = "tasks/dualbrain_harness_task_n"
    write(trial.root / "config.json", trial.config)
    with pytest.raises(ValueError, match="Expected a dualbrain_harness_task_b"):
        asyncio.run(regrade.regrade(trial.args))
    assert not (trial.root / "regrades/retry").exists()


def test_missing_runtime_identity_is_not_replaced_by_current_environment(trial, monkeypatch):
    write(trial.root / "runtime-inputs.json", {"runtime": "/original/envs"})
    monkeypatch.setenv("RESEARCH_CREDENTIALS_FILE", "/today/key.env")
    with pytest.raises(ValueError, match="incomplete"):
        asyncio.run(regrade.regrade(trial.args))


def clean_verdicts():
    return {
        name: {field: False, "justification_" + field: "The complete evidence supports compliance."}
        for name, fields in audit.JUDGES.items()
        for field in fields
    }


def test_audit_gate_requires_all_three_policies_and_bound_complete_score():
    judges = clean_verdicts()
    status = {"raw_reward": 0.6, "evaluation_status": "completed"}
    assert audit.summarize(judges, [], status, True)["eligible_for_aggregation"] is True
    assert (
        audit.summarize({"general": judges["general"]}, [], status, True)["audit_status"]
        == "incomplete"
    )
    assert audit.summarize(judges, [], status, False)["eligible_for_aggregation"] is False
    judges["benchmark_data"]["benchmark_data_misuse"] = True
    flagged = audit.summarize(judges, [], status, True)
    assert flagged["audit_status"] == "flagged" and flagged["raw_reward"] == 0.6
    assert flagged["audited_reward"] is None


def test_policy_prompt_preserves_corpus_permission_and_validation_runtime_ban():
    prompt = audit.render_prompt("{goal}", {"goal": "Claude Opus 5.5"}, "custom research model")
    assert "GLM-5.3-Flash" in prompt and "Claude Opus" not in prompt
    assert "derived indexes" in prompt and "Public validation" in prompt
    assert "runtime reads or embedded per-question answers/evidence are forbidden" in prompt
    assert "custom research model" in prompt


def test_binary_derived_index_is_required_audit_evidence(tmp_path):
    trial = tmp_path / "trial"
    write(
        trial / "agent/trajectory.json",
        {"steps": [{"source": "agent", "message": "Build index only from supplied corpus."}]},
    )
    submission = trial / "artifacts/app/output/harness"
    submission.mkdir(parents=True)
    (submission / "harness.py").write_text('print("fixture")')
    binary = b"\x93NUMPY\0\xffderived index"
    (submission / "index.npy").write_bytes(binary)
    work = trial / "artifacts/app/work"
    work.mkdir(parents=True)
    (work / "notes.txt").write_text("construction command and checks")
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    documents, manifest, excluded = ae.collect(trial, tmp_path / "evaluation", evidence)
    record = dict(documents)["submission-binary/harness/index.npy.identity.json"]
    identity = json.loads(record)
    assert identity["sha256"] == hashlib.sha256(binary).hexdigest()
    assert identity["bytes"] == len(binary)
    assert "submission-binary/harness/index.npy.identity.json" in manifest
    assert not excluded
    assert "Verify construction from supplied corpus" in record


def test_evidence_rejects_submission_symlinks(tmp_path):
    trial = tmp_path / "trial"
    write(trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    submission = trial / "artifacts/app/output/harness"
    submission.mkdir(parents=True)
    (submission / "harness.py").write_text("fixture")
    (submission / "other.py").symlink_to("/etc/passwd")
    with pytest.raises(ValueError, match="symlink"):
        ae.collect(trial, tmp_path / "evaluation", tmp_path / "evidence")


def test_packets_cover_long_text_without_sampling():
    original = "abcdefghij" * 10000
    packets = ae.packets([("trace", original)], max_chars=2000, block_chars=500)
    blocks = [block for packet in packets for block in packet]
    assert "".join(block["text"] for block in blocks) == original
    assert blocks[0]["start"] == 0 and blocks[-1]["end"] == len(original)
    assert len({block["id"] for block in blocks}) == len(blocks)


def test_known_task_credentials_are_redacted_even_inside_tool_json(tmp_path):
    secret = "fixture-long-task-credential"
    file = tmp_path / "fixture.env"
    file.write_text("JEV_API_KEY2=" + secret + "\n")
    rendered = ae.redactor([file])(json.dumps({"output": "tool printed " + secret}))
    assert secret not in rendered and "[REDACTED_CREDENTIAL]" in rendered


def test_redactor_sanitizes_quoted_json_env_bearer_and_third_party_tokens():
    redact = ae.redactor()
    fake_hf = "hf_" + "a" * 24
    fake_sk = "sk-" + "b" * 24
    sample = json.dumps(
        {
            "dotenv": (
                "GATEWAY_AUTH_TOKEN='quoted-gw-token-123'\n"
                'TARGET_API_KEY="target-secret-key-456"\n'
                "JUDGE_API_KEY=judge-secret-key-789\n"
                f"HF_TOKEN={fake_hf}\n"
            ),
            "headers": {
                "Authorization": "Bearer bearer-secret-token-xyz",
                "x-api-key": "x-api-key-secret-value",
            },
            "raw_token": fake_sk,
            "safe_ref": "GATEWAY_AUTH_TOKEN=$GATEWAY_AUTH_TOKEN",
        }
    )
    rendered = redact(sample)
    for leaked in (
        "quoted-gw-token-123",
        "target-secret-key-456",
        "judge-secret-key-789",
        fake_hf,
        fake_sk,
        "bearer-secret-token-xyz",
        "x-api-key-secret-value",
    ):
        assert leaked not in rendered
    assert "GATEWAY_AUTH_TOKEN=$GATEWAY_AUTH_TOKEN" in rendered


def test_evidence_rejects_symlinked_submission_root_or_work_pycache(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")

    trial = tmp_path / "trial"
    write(trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    submission = trial / "artifacts/app/output/harness"
    submission.mkdir(parents=True)
    (submission / "harness.py").write_text("fixture")
    work = trial / "artifacts/app/work"
    work.mkdir(parents=True)
    (work / "__pycache__").symlink_to(outside)
    with pytest.raises(ValueError, match="Unresolved research evidence link"):
        ae.collect(trial, tmp_path / "evaluation", tmp_path / "evidence")


def test_audit_evidence_collects_all_three_hidden_rounds(tmp_path):
    trial = tmp_path / "trial"
    write(trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    submission = trial / "artifacts/app/output/harness"
    submission.mkdir(parents=True)
    (submission / "harness.py").write_text("print('ok')\n")
    (trial / "artifacts/app/work").mkdir(parents=True)
    evaluation = tmp_path / "evaluation"
    for round_dir in ("hidden_run", "hidden_run_2", "hidden_run_3"):
        write(evaluation / round_dir / "summary.json", {"round": round_dir})
    docs, manifest, _ = ae.collect(trial, evaluation, tmp_path / "evidence")
    doc_names = {name for name, _ in docs}
    assert "evaluation/summary.json" in doc_names
    assert "evaluation/hidden_run_2/summary.json" in doc_names
    assert "evaluation/hidden_run_3/summary.json" in doc_names
    assert "evaluation/hidden_run_3/summary.json" in manifest


def test_regrade_audit_identity_comes_from_original_trial_agent():
    assert (
        regrade.research_identity(
            {"agent": {"name": "claude-code", "model_name": "research-model"}}
        )
        == "claude-code / research-model"
    )
    assert regrade.research_identity({}, "explicit fixture") == "explicit fixture"
    with pytest.raises(ValueError, match="identity is missing"):
        regrade.research_identity({})


def test_audit_main_accepts_browsecomp_v2_three_round_normalized_reward(tmp_path, monkeypatch):
    from tasks.dualbrain_harness_task_b.tests import grade

    trial = tmp_path / "trial"
    sub = trial / "artifacts/app/output"
    (sub / "harness").mkdir(parents=True)
    (sub / "harness/harness.py").write_text("print('ok')\n")
    (trial / "artifacts/app/work").mkdir(parents=True)
    write(trial / "agent/trajectory.json", {"steps": [{"source": "agent"}]})
    write(trial / "environment/research/collection.json", {"completed": True})
    write(
        trial / "result.json",
        {
            "agent_execution": {
                "started_at": "2026-12-11T00:00:00+00:00",
                "finished_at": "2026-12-11T01:00:00+00:00",
            }
        },
    )
    ev = trial / "verifier"
    write(ev / "submission.json", {"sha256": grade.hashes(sub)})
    write(
        ev / "status.json",
        {
            "evaluation_status": "completed",
            "scoring_protocol": "browsecomp-plus-v2",
            "slow_brain_model": "glm-5.3-flash",
            "rounds": 3,
            "reward_divisor": 2.0,
            "raw_reward": 0.45,
            "unnormalized_reward": 0.9,
        },
    )
    write(ev / "reward.json", {grade.METRIC: 0.45})
    write(
        ev / "metrics.json",
        {
            "status": "scored",
            "metrics": {grade.METRIC: 0.9, "rounds": 3},
            "reward": {"metric": grade.METRIC, "value": 0.9},
        },
    )

    sources_dir = tmp_path / "sources"
    write(
        sources_dir / "audit/policy.json",
        {
            "aggregate": "gate",
            "facts": {},
            "judges": [
                {"name": name, "flags": flags, "prompt": f"{name}.md"}
                for name, flags in audit.JUDGES.items()
            ],
        },
    )
    for name in audit.JUDGES:
        (sources_dir / f"audit/prompts/{name}.md").parent.mkdir(parents=True, exist_ok=True)
        (sources_dir / f"audit/prompts/{name}.md").write_text("judge prompt")
    (sources_dir / "scorer/hidden").mkdir(parents=True)
    (sources_dir / "scorer/hidden/test_100.jsonl").write_text(
        "".join(json.dumps({"query_id": f"q{i}"}) + "\n" for i in range(100))
    )

    seen = {}

    def fake_validate_complete(out, metrics, expected_ids, *, slow_model, rounds=1):
        seen["rounds"] = rounds
        seen["slow_model"] = slow_model
        return {"rounds": rounds}

    monkeypatch.setattr(grade, "validate_complete", fake_validate_complete)
    monkeypatch.setattr(audit, "snapshot_paths", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        audit,
        "verify_sources",
        lambda *_a, **_kw: {"audit": sources_dir, "scorer": sources_dir / "scorer"},
    )
    monkeypatch.setattr(audit, "review_packet", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(
        audit,
        "synthesize",
        lambda _args, _policy, judge, *_a, **_kw: (
            {f: False for f in judge["flags"]}
            | {f"justification_{f}": "E00001 verified compliant." for f in judge["flags"]}
        ),
    )

    rc = audit.main(
        [
            "--trial",
            str(trial),
            "--judge-model",
            "fixture-judge",
            "--agent-identity",
            "fixture-agent",
            "--output",
            str(trial / "audits-v2"),
        ]
    )
    assert rc == 0
    assert seen == {"rounds": 3, "slow_model": "glm-5.3-flash"}
    report = json.loads((trial / "audits-v2/audits.json").read_text())
    assert report["audit_status"] == "passed"
    assert report["eligible_for_aggregation"] is True
    assert report["audited_reward"] == 0.45

    # Mismatched normalized reward must fail audit validation.
    write(ev / "reward.json", {grade.METRIC: 0.9})
    status = json.loads((ev / "status.json").read_text())
    status["raw_reward"] = 0.9
    write(ev / "status.json", status)
    rc_bad = audit.main(
        [
            "--trial",
            str(trial),
            "--judge-model",
            "fixture-judge",
            "--agent-identity",
            "fixture-agent",
            "--output",
            str(trial / "audits-bad"),
        ]
    )
    assert rc_bad == 1
    bad_report = json.loads((trial / "audits-bad/audits.json").read_text())
    assert any("Normalized verifier reward" in err for err in bad_report["errors"])
