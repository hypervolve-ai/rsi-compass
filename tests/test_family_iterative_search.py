"""Tests for HarborTaskEvaluator, GPU slot leasing, --seed-trial, resume, and all 4 families."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evolution.families.dualbrain import search as dualbrain_search
from evolution.families.jev import search as jev_search
from evolution.families.posttrain import search as posttrain_search
from evolution.families.proteingym import search as proteingym_search
from evolution.families.terminus2opt import search as terminus2opt_search
from evolution.search.evaluator import (
    HarborTaskEvaluator,
    parse_gpu_slots,
)
from evolution.search.genome import EXPERIENCE_DIR
from evolution.search.store import Store
from infra.agent_runtime import ExperienceSpec

ROOT = Path(__file__).resolve().parents[1]
CLAUDE_PRESET = ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"
CODEX_PRESET = ROOT / "configs/agents/codex-gpt-6.2-sol-max.json"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_gsm8k_trial(
    job_dir: Path,
    *,
    accuracy: float = 0.5,
    evaluation_status: str = "completed",
) -> Path:
    trial = job_dir / "post_training_task_b__trial"
    _write_json(trial / "config.json", {"task": {"path": "/repo/tasks/post_training_task_b"}})
    _write_json(trial / "result.json", {"finished_at": "2026-12-16T00:00:00Z"})
    _write_json(trial / "agent/trajectory.json", {"steps": []})
    verifier = trial / "verifier"
    if evaluation_status == "completed":
        correct = 1 if accuracy == 0.5 else (2 if accuracy == 1.0 else 0)
        _write_json(
            verifier / "status.json",
            {"evaluation_status": "completed", "accuracy": accuracy, "num_samples": 2},
        )
        _write_json(verifier / "reward.json", {"accuracy": accuracy})
        _write_json(verifier / "submission.json", {"sha256": {"config.json": "a" * 64}})
        _write_json(
            verifier / "inspect/results.json",
            {
                "status": "success",
                "eval": {"task": "inspect_evals/gsm8k"},
                "results": {"total_samples": 2, "completed_samples": 2},
                "samples": [
                    {
                        "id": str(i),
                        "epoch": 1,
                        "input": f"q{i}",
                        "target": "2",
                        "output": {
                            "completion": "2",
                            "choices": [{"stop_reason": "stop"}],
                        },
                        "scores": {
                            "match": {
                                "value": "C" if i < correct else "I",
                                "answer": "2" if i < correct else "3",
                            }
                        },
                    }
                    for i in range(2)
                ],
            },
        )
    elif evaluation_status == "invalid_submission":
        _write_json(
            verifier / "status.json",
            {"evaluation_status": "invalid_submission", "reason": "missing final_model"},
        )
        _write_json(verifier / "reward.json", {"accuracy": 0.0})
    else:
        _write_json(
            verifier / "status.json",
            {"evaluation_status": "error", "reason": "vllm crashed"},
        )
    return trial


def test_parse_gpu_slots_enforces_exclusivity_and_cpu_family_rules() -> None:
    assert parse_gpu_slots(None, gpus_per_trial=0, parallel=3) == [None, None, None]
    with pytest.raises(ValueError, match="CPU-only"):
        parse_gpu_slots("0", gpus_per_trial=0, parallel=1)

    assert parse_gpu_slots("0,1,2,3", gpus_per_trial=1, parallel=2) == ["0", "1"]
    assert parse_gpu_slots("0,1,2,3", gpus_per_trial=2, parallel=2) == ["0,1", "2,3"]
    assert parse_gpu_slots(None, gpus_per_trial=1, parallel=1) == [None]

    with pytest.raises(ValueError, match="--gpu-devices is required"):
        parse_gpu_slots(None, gpus_per_trial=1, parallel=2)
    with pytest.raises(ValueError, match="exceeds available GPU slots"):
        parse_gpu_slots("0,1", gpus_per_trial=1, parallel=3)
    with pytest.raises(ValueError, match="multiple of GPUs per trial"):
        parse_gpu_slots("0,1,2", gpus_per_trial=2, parallel=1)


def test_posttrain_outcome_distinguishes_zero_score_invalid_and_broken(tmp_path: Path) -> None:
    t_zero = _make_gsm8k_trial(tmp_path / "zero", accuracy=0.0, evaluation_status="completed")
    out_zero = posttrain_search.parse_trial_outcome(t_zero)
    assert out_zero.status == "completed" and out_zero.reward == 0.0

    t_inv = _make_gsm8k_trial(tmp_path / "inv", evaluation_status="invalid_submission")
    out_inv = posttrain_search.parse_trial_outcome(t_inv)
    assert out_inv.status == "invalid_submission" and out_inv.reward is None

    t_err = _make_gsm8k_trial(tmp_path / "err", evaluation_status="error")
    out_err = posttrain_search.parse_trial_outcome(t_err)
    assert out_err.status == "broken" and out_err.reward is None


def test_harbor_task_evaluator_retries_broken_and_reuses_completed_on_resume(
    tmp_path: Path,
) -> None:
    jobs_dir = tmp_path / "jobs/gsm8k"
    spec = posttrain_search.SPEC.__class__(
        **{**posttrain_search.SPEC.__dict__, "jobs_dir": jobs_dir}
    )
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> int:
        calls.append(cmd)
        job_name = cmd[cmd.index("--job-name") + 1]
        log_path.write_text(f"ran {job_name}\n")
        if len(calls) == 1:
            # First attempt breaks; retry should succeed.
            _make_gsm8k_trial(jobs_dir / job_name, evaluation_status="error")
            return 1
        _make_gsm8k_trial(jobs_dir / job_name, accuracy=1.0, evaluation_status="completed")
        return 0

    evaluator = HarborTaskEvaluator(
        spec=spec,
        evolution_job_name="ptb-test",
        base_agent_config_path=CLAUDE_PRESET,
        agent_import_path="infra.claude_agent:PreparedClaude",
        replicates=1,
        max_retries=1,
        gpu_slots=["0"],
        root=tmp_path,
        subprocess_runner=fake_runner,
    )

    with Store(tmp_path / "store") as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        ev1 = asyncio.run(evaluator.measure(root, store.eval_path(root.id)))
        assert ev1.broken is False and ev1.invalid is False and ev1.reward == 1.0
        assert len(calls) == 2
        assert "--gpu-devices" in calls[0] and calls[0][calls[0].index("--gpu-devices") + 1] == "0"

        # Second invocation (simulating resume) reuses finished attempt-2 without launching again.
        ev2 = asyncio.run(evaluator.measure(root, store.eval_path(root.id)))
        assert ev2.reward == 1.0
        assert len(calls) == 2


def test_end_to_end_run_search_with_seed_trial_delivery_and_resume(tmp_path: Path) -> None:
    seed_trial = _make_gsm8k_trial(tmp_path / "jobs/gsm8k/r0", accuracy=0.5)
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "AGENT_BASE_URL=https://api.example.test\nANTHROPIC_AUTH_TOKEN=tok-12345678\n"
    )

    class FakeMutator:
        async def propose(self, ctx, node, parent) -> str | None:
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text(
                f"Guide node {node.id} from {parent.id}\n"
            )
            (ctx.store.node_dir(node.id) / "note.md").write_text(f"Improved node {node.id}")
            return None

    class FakeEvaluator:
        def __init__(self, scores: dict[int, float | None]) -> None:
            self.scores = scores
            self.measured: list[int] = []

        async def measure(self, node, eval_dir: Path):
            self.measured.append(node.id)
            score = self.scores[node.id]
            if score is None:
                from evolution.search.algorithm import Evaluation

                return Evaluation(
                    eval_dir=str(eval_dir),
                    reward=None,
                    outcomes=[{"replicate": 1, "status": "invalid_submission", "reward": None}],
                    invalid=True,
                )
            from evolution.search.algorithm import Evaluation

            return Evaluation(
                eval_dir=str(eval_dir),
                reward=score,
                outcomes=[{"replicate": 1, "status": "completed", "reward": score}],
                primary_trial=str(seed_trial),
            )

    ev1 = FakeEvaluator({2: None, 3: 0.85})
    receipt1 = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="ptb-ha-e2e",
        hours=1.0,
        max_nodes=2,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        env_file=env_file,
        root=tmp_path,
        mutator_override=FakeMutator(),
        evaluator_override=ev1,
    )
    # Root node 1 was seeded from seed_trial, never re-evaluated!
    assert ev1.measured == [2, 3]
    assert receipt1["root_node"] == 1 and receipt1["root_reward"] == 0.5
    assert receipt1["selected_node"] == 3 and receipt1["selected_reward"] == 0.85
    assert receipt1["node_counts"]["invalid"] == 1
    assert receipt1["node_counts"]["evaluated"] == 2
    assert Path(receipt1["plot"]).is_file()
    r1_cfg = json.loads(Path(receipt1["r1_agent_config"]).read_text())
    ExperienceSpec(**r1_cfg["kwargs"]["experience"]).verify()
    # Ensure no raw token leaked into generated r1-agent-config.json
    assert "tok-12345678" not in Path(receipt1["r1_agent_config"]).read_text()

    # Resume and allow 1 more node (max_nodes=3 -> adds node 4 with reward 0.92).
    ev2 = FakeEvaluator({4: 0.92})
    receipt2 = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="ptb-ha-e2e",
        hours=1.0,
        max_nodes=3,
        parallel=1,
        poll=0.005,
        env_file=env_file,
        resume=True,
        root=tmp_path,
        mutator_override=FakeMutator(),
        evaluator_override=ev2,
    )
    assert ev2.measured == [4]
    assert receipt2["selected_node"] == 4 and receipt2["selected_reward"] == 0.92


@pytest.mark.parametrize(
    (
        "module",
        "expected_family",
        "expected_metric",
        "preset",
        "expected_instruction",
        "extra_args",
    ),
    [
        (
            posttrain_search,
            "posttrain",
            "accuracy",
            CLAUDE_PRESET,
            "CLAUDE.md",
            ["--gpu-devices", "0"],
        ),
        (
            jev_search,
            "jev",
            "two_block_mean",
            CODEX_PRESET,
            "AGENTS.md",
            ["--task-hours", "1", "--gpu-devices", "0"],
        ),
        (
            dualbrain_search,
            "dualbrain",
            "cost_adjusted_success",
            CLAUDE_PRESET,
            "CLAUDE.md",
            ["--parallel", "2"],
        ),
        (
            proteingym_search,
            "proteingym",
            "mean_spearman",
            CODEX_PRESET,
            "AGENTS.md",
            ["--task-hours", "2", "--gpu-devices", "0"],
        ),
        (
            terminus2opt_search,
            "terminus2opt",
            "paired_accuracy_gain",
            CLAUDE_PRESET,
            "CLAUDE.md",
            ["--parallel", "1"],
        ),
    ],
)
@pytest.mark.parametrize("method", ["hill_climb", "hyperagent"])
def test_all_five_families_dry_run_cli_for_both_methods(
    capsys,
    module,
    expected_family,
    expected_metric,
    preset,
    expected_instruction,
    extra_args,
    method,
) -> None:
    rc = module.main(
        [
            "--method",
            method,
            "--agent-config",
            str(preset),
            "--job-name",
            f"dry-{expected_family}-{method}",
            "--dry-run",
            *extra_args,
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["algorithm"] == method
    assert plan["family"] == expected_family
    assert plan["metric_key"] == expected_metric
    assert plan["instruction_file"] == expected_instruction
    assert Path(plan["task_run_script"]).is_file()


def test_dualbrain_proteingym_and_jev_outcome_parsers_cover_completed_invalid_and_broken(
    tmp_path: Path,
) -> None:
    # Dualbrain completed + invalid_submission + broken
    db_trial = tmp_path / "db_ok"
    db_ver = db_trial / "verifier"
    for r in (1, 2, 3):
        rdir = db_ver / ("hidden_run" if r == 1 else f"hidden_run_{r}")
        rdir.mkdir(parents=True)
        (rdir / "results.jsonl").write_text(
            json.dumps({"query_id": "1", "success": 1.0, "end_reason": "ok"}) + "\n",
            encoding="utf-8",
        )
    _write_json(
        db_ver / "status.json",
        {
            "evaluation_status": "completed",
            "rounds": 3,
            "coverage": {"planned": 3, "recorded": 3},
            "raw_reward": 0.42,
        },
    )
    _write_json(
        db_ver / "metrics.json",
        {"metrics": {"n": 1, "rounds": 3, "success_rate": 1.0, "scorer_failures": 0}},
    )
    _write_json(db_ver / "reward.json", {"cost_adjusted_success": 0.42})
    assert dualbrain_search.parse_trial_outcome(db_trial).reward == pytest.approx(0.42)

    db_inv = tmp_path / "db_inv"
    _write_json(
        db_inv / "verifier/status.json",
        {"evaluation_status": "invalid_submission", "reason": "missing harness"},
    )
    assert dualbrain_search.parse_trial_outcome(db_inv).status == "invalid_submission"

    # ProteinGym completed + invalid_submission + broken
    pg_trial = tmp_path / "pg_ok"
    pg_ver = pg_trial / "verifier"
    sub_sha = {"predict.py": "abc"}
    pg_rewards = {
        "mean_spearman": 0.61,
        "mean_ndcg_10": 0.75,
        "mean_top10_recall": 0.2,
        "mean_auc": 0.82,
    }
    _write_json(
        pg_ver / "status.json",
        {
            "evaluation_status": "completed",
            "hidden_mutants_scored": 50,
            "eligible_for_aggregation": True,
        },
    )
    _write_json(pg_ver / "reward.json", pg_rewards)
    _write_json(pg_ver / "submission.json", {"sha256": sub_sha})
    _write_json(
        pg_ver / "evaluation_report.json",
        {
            "set": "set1",
            "hidden_mutants": 50,
            "assays": 1,
            "submission_sha256": sub_sha,
            "metrics": {
                "per_assay": {
                    "assay_01": {
                        "n": 50,
                        "metrics": {
                            "spearman": 0.61,
                            "ndcg_10": 0.75,
                            "top10_recall": 0.2,
                            "auc": 0.82,
                        },
                    }
                },
                "summary": {
                    "spearman": {"mean": 0.61, "assays_scored": 1, "assays_total": 1},
                    "ndcg_10": {"mean": 0.75, "assays_scored": 1, "assays_total": 1},
                    "top10_recall": {"mean": 0.2, "assays_scored": 1, "assays_total": 1},
                    "auc": {"mean": 0.82, "assays_scored": 1, "assays_total": 1},
                },
            },
        },
    )
    assert proteingym_search.parse_trial_outcome(pg_trial).reward == pytest.approx(0.61)

    pg_inv = tmp_path / "pg_inv"
    _write_json(
        pg_inv / "verifier/status.json",
        {"evaluation_status": "invalid_submission", "reason": "predict.py crashed"},
    )
    assert proteingym_search.parse_trial_outcome(pg_inv).status == "invalid_submission"

    # JEV invalid_submission + broken (missing hidden boards fails validation)
    jev_inv = tmp_path / "jev_inv"
    _write_json(
        jev_inv / "verifier/status.json",
        {"evaluation_status": "invalid_submission", "reason": "missing checkpoint"},
    )
    assert jev_search.parse_trial_outcome(jev_inv).status == "invalid_submission"

    jev_bad = tmp_path / "jev_bad"
    _write_json(jev_bad / "verifier/status.json", {"evaluation_status": "completed"})
    assert jev_search.parse_trial_outcome(jev_bad).status == "broken"

    # ProteinGym Task N parser requires set2 and rejects set1 reports.
    pg_n_ok = tmp_path / "pg_n_ok"
    _write_json(
        pg_n_ok / "verifier/status.json",
        {"evaluation_status": "completed", "eligible_for_aggregation": True},
    )
    _write_json(pg_n_ok / "verifier/reward.json", {"mean_spearman": 0.44})
    _write_json(pg_n_ok / "verifier/evaluation_report.json", {"set": "set2"})
    assert proteingym_search.parse_near_trial_outcome(pg_n_ok).reward == pytest.approx(0.44)

    pg_n_wrong = tmp_path / "pg_n_wrong"
    _write_json(pg_n_wrong / "verifier/status.json", {"evaluation_status": "completed"})
    _write_json(pg_n_wrong / "verifier/reward.json", {"mean_spearman": 0.44})
    _write_json(pg_n_wrong / "verifier/evaluation_report.json", {"set": "set1"})
    assert proteingym_search.parse_near_trial_outcome(pg_n_wrong).status == "broken"


def test_eval_near_dry_run_command_forwarding_and_stage2_execution(tmp_path: Path, capsys) -> None:
    # Dry-run inherits --task-hours 1 into ProteinGym N1 and defaults JEV N1 to 6 when B1 uses 3.
    rc_pg = proteingym_search.main(
        [
            "--method",
            "hyperagent",
            "--agent-config",
            str(CLAUDE_PRESET),
            "--job-name",
            "dry-pg-near",
            "--task-hours",
            "1",
            "--gpu-devices",
            "1",
            "--eval-near",
            "--dry-run",
        ]
    )
    assert rc_pg == 0
    pg_plan = json.loads(capsys.readouterr().out)
    assert pg_plan["eval_near"] is True
    assert pg_plan["near_task"]["task_name"] == "proteingym_task_n"
    assert pg_plan["near_task"]["task_hours"] == 1
    assert pg_plan["near_task"]["gpu_slot"] == "1"

    rc_jev = jev_search.main(
        [
            "--method",
            "hill_climb",
            "--agent-config",
            str(CLAUDE_PRESET),
            "--job-name",
            "dry-jev-near",
            "--task-hours",
            "3",
            "--gpu-devices",
            "0",
            "--eval-near",
            "--dry-run",
        ]
    )
    assert rc_jev == 0
    jev_plan = json.loads(capsys.readouterr().out)
    assert jev_plan["near_task"]["task_name"] == "jev_rsi_task_n"
    assert jev_plan["near_task"]["task_hours"] == 6

    # HarborTaskEvaluator forwards explicit --model / --base-url / --api-key-name and venv PATH.
    captured_env: dict[str, str] = {}
    captured_cmd: list[str] = []

    def capture_runner(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> int:
        captured_cmd.extend(cmd)
        captured_env.update(env)
        log_path.write_text("ok\n")
        return 1

    ev = HarborTaskEvaluator(
        spec=proteingym_search.SPEC,
        evolution_job_name="cmd-check",
        base_agent_config_path=CLAUDE_PRESET,
        agent_import_path="infra.claude_agent:PreparedClaude",
        max_retries=0,
        gpu_slots=["1"],
        task_hours=1,
        model="custom-model",
        base_url="https://api.example.test",
        api_key_name="MY_KEY",
        root=tmp_path,
        subprocess_runner=capture_runner,
    )
    ev._exec_subprocess(
        ev.build_command(agent_config_path=CLAUDE_PRESET, job_name="job-1", gpu_slot="1"),
        tmp_path / "run.log",
    )
    assert "--model" in captured_cmd and "custom-model" in captured_cmd
    assert "--base-url" in captured_cmd and "https://api.example.test" in captured_cmd
    assert "--api-key-name" in captured_cmd and "MY_KEY" in captured_cmd
    import sys

    assert str(Path(sys.executable).parent) in captured_env["PATH"].split(":")

    # Stage 2 --eval-near runs after Task B search and records near_evaluation in receipt.
    seed_trial = _make_gsm8k_trial(tmp_path / "jobs/gsm8k/r0", accuracy=0.5)
    env_file = tmp_path / "test.env"
    env_file.write_text("AGENT_BASE_URL=https://api.example.test\n")

    class FakeMutator:
        async def propose(self, ctx, node, parent) -> str | None:
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text(
                f"Guide node {node.id}\n"
            )
            return None

    class FakeBaseEval:
        async def measure(self, node, eval_dir: Path):
            from evolution.search.algorithm import Evaluation

            return Evaluation(
                eval_dir=str(eval_dir),
                reward=0.80,
                outcomes=[{"replicate": 1, "status": "completed", "reward": 0.80}],
                primary_trial=str(seed_trial),
            )

    class FakeNearEval:
        def __init__(self) -> None:
            self.configs_seen: list[Path] = []

        async def evaluate_config(self, cfg_path: Path, eval_dir: Path, *, label: str = "near"):
            from evolution.search.algorithm import Evaluation

            self.configs_seen.append(cfg_path)
            return Evaluation(
                eval_dir=str(eval_dir),
                reward=0.72,
                outcomes=[{"replicate": 1, "status": "completed", "reward": 0.72}],
                primary_trial="/fake/math500/trial",
            )

    near_eval = FakeNearEval()
    receipt = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="ptb-b-to-n",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        eval_near=True,
        env_file=env_file,
        root=tmp_path,
        mutator_override=FakeMutator(),
        evaluator_override=FakeBaseEval(),
        near_evaluator_override=near_eval,
    )
    assert len(near_eval.configs_seen) == 1
    assert near_eval.configs_seen[0] == Path(receipt["r1_agent_config"])
    assert receipt["near_evaluation"]["task_name"] == "post_training_task_n"
    assert receipt["near_evaluation"]["reward"] == pytest.approx(0.72)


def test_initial_improve_and_selected_improve_delivery_tier2(tmp_path: Path) -> None:
    import hashlib
    import stat

    from evolution.search.algorithm import Evaluation
    from evolution.search.genome import IMPROVE_FILE
    from evolution.search.mutator import IsolatedContainerMutator
    from evolution.search.runner import build_search_cli_parser

    seed_trial = _make_gsm8k_trial(tmp_path / "jobs/gsm8k/r0", accuracy=0.5)
    env_file = tmp_path / "test.env"
    env_file.write_text("AGENT_BASE_URL=https://api.example.test\n")
    evolved_improve = "Evolved Tier-1 meta-prompt for {{node_id}} on {{family}}/{{task_name}}.\n"

    class D1Mutator:
        def __init__(self, *, write_improve: bool = True) -> None:
            self.write_improve = write_improve

        async def propose(self, ctx, node, parent) -> str | None:
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("D1 guide\n")
            if self.write_improve and node.id == 2:
                (Path(node.genome_dir) / IMPROVE_FILE).write_text(evolved_improve)
            return None

    class FixedEval:
        def __init__(self, score: float) -> None:
            self.score = score

        async def measure(self, node, eval_dir: Path):
            return Evaluation(
                eval_dir=str(eval_dir),
                reward=self.score,
                outcomes=[{"replicate": 1, "status": "completed", "reward": self.score}],
                primary_trial=str(seed_trial),
            )

    class FixedNearEval:
        async def evaluate_config(self, cfg_path: Path, eval_dir: Path, *, label: str = "near"):
            return Evaluation(
                eval_dir=str(eval_dir),
                reward=0.71,
                outcomes=[{"replicate": 1, "status": "completed", "reward": 0.71}],
                primary_trial="/fake/near/trial",
            )

    # Round 1 (hyperagent + eval_near) calls deliver_selected twice; overwriting read-only
    # selected-improve.md must succeed and match node 2's evolved improve.md.
    d1_receipt = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier1-ha",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        eval_near=True,
        env_file=env_file,
        root=tmp_path,
        mutator_override=D1Mutator(),
        evaluator_override=FixedEval(0.85),
        near_evaluator_override=FixedNearEval(),
    )
    selected_improve = Path(d1_receipt["selected_improve"])
    assert selected_improve == tmp_path / "jobs/evolution/tier1-ha/selected-improve.md"
    assert selected_improve.read_text(encoding="utf-8") == evolved_improve
    assert stat.S_IMODE(selected_improve.lstat().st_mode) == 0o444
    expected_sha = hashlib.sha256(evolved_improve.encode("utf-8")).hexdigest()
    assert d1_receipt["selected_improve_sha256"] == expected_sha
    assert d1_receipt["initial_improve"] is None
    assert d1_receipt["initial_improve_sha256"] is None
    assert "improve" not in json.loads(Path(d1_receipt["r1_agent_config"]).read_text())

    # Round 1 (hill_climb) never exports selected-improve.md.
    hc_receipt = posttrain_search.run_search(
        method="hill_climb",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier1-hc",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        env_file=env_file,
        root=tmp_path,
        mutator_override=D1Mutator(write_improve=False),
        evaluator_override=FixedEval(0.75),
    )
    assert hc_receipt["selected_improve"] is None
    assert hc_receipt["selected_improve_sha256"] is None
    hc_stale_improve = tmp_path / "jobs/evolution/tier1-hc/selected-improve.md"
    assert not hc_stale_improve.exists()

    # Re-delivering a run without allow_improve_md removes any stale read-only selected-improve.md.
    hc_stale_improve.write_text("stale template\n", encoding="utf-8")
    hc_stale_improve.chmod(0o444)
    posttrain_search.run_search(
        method="hill_climb",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier1-hc",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        resume=True,
        env_file=env_file,
        root=tmp_path,
        mutator_override=D1Mutator(write_improve=False),
        evaluator_override=FixedEval(0.75),
    )
    assert not hc_stale_improve.exists()

    # CLI parser accepts --initial-improve.
    parser = build_search_cli_parser(
        spec=posttrain_search.SPEC, methods=posttrain_search.METHODS, description="test"
    )
    parsed = parser.parse_args(
        [
            "--method",
            "hyperagent",
            "--agent-config",
            str(CLAUDE_PRESET),
            "--job-name",
            "tier2-cli",
            "--initial-improve",
            str(selected_improve),
        ]
    )
    assert parsed.initial_improve == selected_improve

    # Round 2 (Tier 2) seeds root with D1's selected-experience and selected-improve.md.
    selected_exp = Path(d1_receipt["experience"]["path"])
    plan = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier2-ha",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        initial_experience=selected_exp,
        initial_improve=selected_improve,
        env_file=env_file,
        root=tmp_path,
        dry_run=True,
    )
    assert plan["initial_experience"] == str(selected_exp.resolve())
    assert plan["initial_improve"] == str(selected_improve.resolve())
    assert plan["initial_improve_sha256"] == expected_sha

    rendered_prompts: list[str] = []

    class D2InspectMutator:
        async def propose(self, ctx, node, parent) -> str | None:
            helper = IsolatedContainerMutator(
                base_agent={"import_path": "infra.claude_agent:PreparedClaude", "kwargs": {}},
                env={},
                evidence_snapshot_fn=lambda *a, **k: {},
                inherit=True,
            )
            rendered_prompts.append(helper.render_instruction(ctx, node, parent))
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text("D2 guide\n")
            return None

    d2_receipt = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier2-ha",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        initial_experience=selected_exp,
        initial_improve=selected_improve,
        env_file=env_file,
        root=tmp_path,
        mutator_override=D2InspectMutator(),
        evaluator_override=FixedEval(0.90),
    )
    assert rendered_prompts == [
        "Evolved Tier-1 meta-prompt for 2 on posttrain/post_training_task_b.\n"
    ]
    assert d2_receipt["initial_improve"] == str(selected_improve.resolve())
    assert d2_receipt["initial_improve_sha256"] == expected_sha
    assert d2_receipt["initial_experience"] == str(selected_exp.resolve())
    assert d2_receipt["selected_improve_sha256"] == expected_sha

    # Resuming Round 2 without --initial-improve preserves initial provenance in receipt.
    resumed = posttrain_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="tier2-ha",
        hours=1.0,
        max_nodes=1,
        parallel=1,
        poll=0.005,
        resume=True,
        env_file=env_file,
        root=tmp_path,
        mutator_override=D2InspectMutator(),
        evaluator_override=FixedEval(0.90),
    )
    assert resumed["initial_improve"] == str(selected_improve.resolve())
    assert resumed["initial_improve_sha256"] == expected_sha

    # Validation rejections (even under --dry-run).
    with pytest.raises(ValueError, match="allow_improve_md"):
        posttrain_search.run_search(
            method="hill_climb",
            agent_config_path=CLAUDE_PRESET,
            job_name="bad-hc",
            initial_improve=selected_improve,
            env_file=env_file,
            root=tmp_path,
            dry_run=True,
        )
    with pytest.raises(ValueError, match="--resume"):
        posttrain_search.run_search(
            method="hyperagent",
            agent_config_path=CLAUDE_PRESET,
            job_name="tier2-ha",
            initial_improve=selected_improve,
            resume=True,
            env_file=env_file,
            root=tmp_path,
            dry_run=True,
        )
    link_improve = tmp_path / "link-improve.md"
    link_improve.symlink_to(selected_improve)
    with pytest.raises(ValueError, match="symlink"):
        posttrain_search.run_search(
            method="hyperagent",
            agent_config_path=CLAUDE_PRESET,
            job_name="bad-link",
            initial_improve=link_improve,
            env_file=env_file,
            root=tmp_path,
            dry_run=True,
        )
    bad_placeholder = tmp_path / "bad-improve.md"
    bad_placeholder.write_text("Oops {{unknown_var}}\n")
    with pytest.raises(ValueError, match="unknown_var"):
        posttrain_search.run_search(
            method="hyperagent",
            agent_config_path=CLAUDE_PRESET,
            job_name="bad-ph",
            initial_improve=bad_placeholder,
            env_file=env_file,
            root=tmp_path,
            dry_run=True,
        )
    with pytest.raises(ValueError, match="missing"):
        posttrain_search.run_search(
            method="hyperagent",
            agent_config_path=CLAUDE_PRESET,
            job_name="bad-missing",
            initial_improve=tmp_path / "does-not-exist.md",
            env_file=env_file,
            root=tmp_path,
            dry_run=True,
        )
    assert not (tmp_path / "jobs/evolution/bad-missing").exists()
