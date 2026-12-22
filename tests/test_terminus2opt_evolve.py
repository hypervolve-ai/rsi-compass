"""Unit, anti-leak, and search tests for Terminus2OPT Skills Evolve and iterative evolution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from evolution.families.terminus2opt import evolve as t2opt_evolve
from evolution.families.terminus2opt import feedback as t2opt_feedback
from evolution.families.terminus2opt import search as t2opt_search
from evolution.search.algorithm import Evaluation
from evolution.search.evaluator import HarborTaskEvaluator
from evolution.search.genome import EXPERIENCE_DIR
from evolution.search.mutator import build_archive_snapshot
from evolution.search.store import EVALUATED, Store
from infra.agent_runtime import ExperienceSpec

ROOT = Path(__file__).resolve().parents[1]
CLAUDE_PRESET = ROOT / "configs/agents/claude-code-glm-5.3-flash-max.json"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _make_paired_report(
    *,
    num_cases: int,
    repeats: int,
    metric: str,
    seed_scores: list[float],
    final_scores: list[float],
    case_prefix: str,
    status: str = "completed",
    eligible: bool = True,
    binary: bool = True,
    extra: dict | None = None,
) -> dict:
    assert len(seed_scores) == num_cases * repeats
    assert len(final_scores) == num_cases * repeats
    pairs = []
    wins = ties = losses = 0
    for idx in range(num_cases * repeats):
        case_idx = idx // repeats + 1
        rep = idx % repeats + 1
        s_val = seed_scores[idx]
        f_val = final_scores[idx]
        diff = f_val - s_val
        if diff > 1e-9:
            wins += 1
        elif diff < -1e-9:
            losses += 1
        else:
            ties += 1
        pairs.append(
            {
                "case_id": f"{case_prefix}{case_idx:03d}",
                "repetition": rep,
                "seed": s_val,
                "final": f_val,
            }
        )
    seed_mean = round(sum(seed_scores) / len(seed_scores), 6)
    final_mean = round(sum(final_scores) / len(final_scores), 6)
    gain = round(sum(f - s for s, f in zip(seed_scores, final_scores)) / len(seed_scores), 6)
    score_key = "accuracy" if binary else "mean_score"
    report: dict = {
        "status": status,
        "metric": metric,
        "eligible_for_aggregation": eligible,
        "seed": {
            "status": "completed",
            "expected": len(pairs),
            "scored": len(pairs),
            score_key: seed_mean,
        },
        "final": {
            "status": "completed",
            "expected": len(pairs),
            "scored": len(pairs),
            score_key: final_mean,
        },
        metric: gain,
        f"{metric}_ci95": [round(min(gain, -0.05), 6), round(max(gain, 0.05), 6)],
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "seed_sha256": "5" * 64,
        "final_sha256": "f" * 64,
        "identical": False,
        "used_val_seed_cache": False,
        "pairs": pairs,
    }
    if not binary:
        for leg in (report["seed"], report["final"]):
            leg.update(
                completed_trials=len(pairs),
                completion_rate=1.0,
                completed_mean_score=leg["mean_score"],
            )
    else:
        report["judge_consistency"] = {
            "repeated_identical_answer_groups": 3,
            "inconsistent_group_count": 1,
            "judge_consistency_rate": 0.666667,
            "inconsistencies": [
                {
                    "case_id": f"{case_prefix}001",
                    "normalized_answer": "SECRET_HELD_OUT_ANSWER_TOKEN",
                    "observations": [
                        {"leg": "seed", "repetition": 1, "score": 0},
                        {"leg": "final", "repetition": 1, "score": 1},
                    ],
                }
            ],
        }
    if extra:
        report.update(extra)
    return report


def _make_t2opt_b_trial(
    trial: Path,
    *,
    gain_delta: int = 3,
    secret: str = "sk-live-secret-token-12345",
    status: str = "completed",
    eligible: bool = True,
    report_override: dict | None = None,
    write_reward: bool = True,
    reward_override: dict | None = None,
    report_dir: Path | None = None,
    report_name: str = "evaluation.json",
) -> tuple[Path, dict]:
    _write_json(trial / "config.json", {"task": {"path": "/repo/tasks/terminus2opt_task_b"}})
    _write_json(trial / "result.json", {"finished_at": "2026-12-22T00:00:00Z"})
    _write_json(
        trial / "agent/trajectory.json",
        {"steps": [{"text": f"Research log with {secret}"}]},
    )

    harness_dir = trial / "artifacts/app/output/harness"
    (harness_dir / "terminus_2/templates").mkdir(parents=True)
    (harness_dir / "harness.py").write_text("class AgentHarness: pass\n", encoding="utf-8")
    (harness_dir / "terminus_2/templates/terminus-json-plain.txt").write_text(
        "prompt template\n", encoding="utf-8"
    )
    (harness_dir / "cache.pyc").write_bytes(b"\xcb\x0d\x0d\x0a")

    work_dir = trial / "live-storage/work"
    (work_dir / "scripts").mkdir(parents=True)
    (work_dir / "NOTES.md").write_text(f"Notes referencing {secret}\n", encoding="utf-8")
    (work_dir / "scripts/analyze.py").write_text("print('analyze')\n", encoding="utf-8")
    (work_dir / "prompt.j2").write_text("{{ instructions }}\n", encoding="utf-8")
    (work_dir / "run.log").write_text("dev run log\n", encoding="utf-8")

    # Populate forbidden held-out / rubric paths that must never enter /evidence.
    for blocked in (
        work_dir / "assets/evaluate/val_problems.csv",
        work_dir / "evaluate/secret_val.json",
        work_dir / "final/summary.json",
        work_dir / "rubrics/hb999.txt",
        work_dir / "dev_rubrics/hb044.txt",
        work_dir / "val/case.txt",
        work_dir / "validation/case.txt",
        work_dir / "data_by_case/hb044/raw.txt",
        work_dir / "t2opt-evaluations/final/summary.json",
        work_dir / "t2opt-exchange/test/msg.json",
        work_dir / "rubric.txt",
        work_dir / "val_problems.csv",
        work_dir / "problems.csv",
    ):
        blocked.parent.mkdir(parents=True, exist_ok=True)
        blocked.write_text("LEAKED_FORBIDDEN_CONTENT\n", encoding="utf-8")

    # Development evaluation summaries & rows (safe dev split, trials/harness/raw rows omitted).
    dev_eval = trial / "t2opt-evaluations/development/0001"
    (dev_eval / "trials/candidate/repeat-01/hb044-attempt-01").mkdir(parents=True)
    (dev_eval / "trials/candidate/repeat-01/hb044-attempt-01/request.json").write_text(
        "BULKY_DEV_REQUEST\n", encoding="utf-8"
    )
    (dev_eval / "harness").mkdir(parents=True)
    (dev_eval / "harness/harness.py").write_text("duplicate harness\n", encoding="utf-8")
    _write_json(dev_eval / "plan.json", {"cases": ["hb044"], "repeats": 1, "rollouts": 1})
    _write_json(dev_eval / "submission.json", {"sha256": "a" * 64})
    _write_json(
        dev_eval / "summary.json",
        {
            "evaluation": "0001",
            "status": "completed",
            "expected": 1,
            "scored": 1,
            "accuracy": 1.0,
            "cases": [
                {
                    "case_id": "hb044",
                    "repetition": 1,
                    "status": "scored",
                    "score": 1,
                    "requests": 12,
                }
            ],
        },
    )
    _write_json(
        dev_eval / "rows.json",
        {
            "candidate": [
                {
                    "case_id": "hb044",
                    "repetition": 1,
                    "attempt": 1,
                    "status": "scored",
                    "worker_status": "complete",
                    "score": 1,
                    "submitted_answer": "RAW_DEV_SUBMITTED_ANSWER_OMITTED",
                    "target_usage": {
                        "requests": 12,
                        "request_limit_reached": False,
                        "content_filtered": False,
                        "outage_wall_sec": 0.0,
                        "gateway_contaminated": False,
                    },
                    "judge_retries": 0,
                    "judge_outage_recoveries": 0,
                }
            ]
        },
    )

    # Held-out final evaluation & exchange dirs under trial must be explicitly omitted.
    _write_json(trial / "t2opt-evaluations/final/summary.json", {"secret": "val_secret"})
    _write_json(trial / "t2opt-evaluations/final/rows.json", {"final": []})
    _write_json(trial / "t2opt-exchange/test/in/req.json", {"action": "finalize"})
    _write_json(
        trial
        / "t2opt-exchange/research/out/feedback/evaluations/0001/repeat-01/hb044.trajectory.json",
        {"huge": True},
    )

    seed_scores = [0] * 45
    if gain_delta >= 0:
        final_scores = [1] * gain_delta + [0] * (45 - gain_delta)
    else:
        seed_scores = [1] * abs(gain_delta) + [0] * (45 - abs(gain_delta))
        final_scores = [0] * 45
    report = report_override or _make_paired_report(
        num_cases=15,
        repeats=3,
        metric=t2opt_feedback.TASK_B_METRIC,
        seed_scores=seed_scores,
        final_scores=final_scores,
        case_prefix="valhb",
        status=status,
        eligible=eligible,
        binary=True,
    )
    target_eval = report_dir if report_dir is not None else (trial / "verifier")
    _write_json(target_eval / report_name, report)
    if write_reward and report.get("status") == "completed":
        reward_doc = reward_override or {
            t2opt_feedback.TASK_B_METRIC: report[t2opt_feedback.TASK_B_METRIC]
        }
        _write_json(target_eval / "reward.json", reward_doc)
    return trial, report


def _make_t2opt_n_trial(trial: Path, *, seed_val: float = 0.4, final_val: float = 0.6) -> Path:
    report = _make_paired_report(
        num_cases=18,
        repeats=3,
        metric=t2opt_feedback.TASK_N_METRIC,
        seed_scores=[seed_val] * 54,
        final_scores=[final_val] * 54,
        case_prefix="valda",
        binary=False,
    )
    _write_json(trial / "verifier/evaluation.json", report)
    _write_json(
        trial / "verifier/reward.json",
        {t2opt_feedback.TASK_N_METRIC: report[t2opt_feedback.TASK_N_METRIC]},
    )
    return trial


def test_evidence_snapshot_strips_held_out_val_details_and_redacts_secrets(tmp_path: Path) -> None:
    secret = "sk-live-secret-token-12345"
    trial, _report = _make_t2opt_b_trial(tmp_path / "t2opt_b_ok", secret=secret, gain_delta=3)
    dest = tmp_path / "evidence"
    receipt = t2opt_evolve.evidence_snapshot(trial, dest, secrets=(secret,))

    assert receipt["feedback"] == {"evaluation": "verifier", "audit": None}
    assert "trajectory.json" in receipt["files"]
    assert "evaluation/reward.json" in receipt["files"]
    assert "evaluation/eval_summary.json" in receipt["files"]
    assert "submission/harness/harness.py" in receipt["files"]
    assert "submission/harness/terminus_2/templates/terminus-json-plain.txt" in receipt["files"]
    assert "workspace/scripts/analyze.py" in receipt["files"]
    assert "workspace/prompt.j2" in receipt["files"]
    assert "development/0001/summary.json" in receipt["files"]
    assert "development/0001/rows.jsonl" in receipt["files"]

    # Raw verifier report, held-out trees, bulky dev dirs, bytecode, and raw rows are omitted.
    for omitted in (
        "evaluation/evaluation.json",
        "t2opt-evaluations/final",
        "t2opt-exchange/test",
        "t2opt-exchange/research/out/feedback",
        "development/0001/trials",
        "development/0001/harness",
        "development/0001/rows.json",
        "submission/harness/cache.pyc",
    ):
        assert omitted in receipt["omitted"], f"Expected {omitted} in omitted list"

    # Zero held-out validation case IDs, pairs, normalized answers, or forbidden files leak.
    for rel_path in receipt["files"]:
        text = (dest / rel_path).read_text(encoding="utf-8")
        assert "valhb001" not in text, f"Held-out case ID leaked in {rel_path}"
        assert "SECRET_HELD_OUT_ANSWER_TOKEN" not in text, f"Held-out answer leaked in {rel_path}"
        assert "LEAKED_FORBIDDEN_CONTENT" not in text, f"Forbidden file leaked in {rel_path}"
        assert "RAW_DEV_SUBMITTED_ANSWER_OMITTED" not in text, f"Raw dev answer in {rel_path}"
        assert secret not in text, f"Secret leaked in {rel_path}"

    eval_summary = json.loads((dest / "evaluation/eval_summary.json").read_text(encoding="utf-8"))
    assert "pairs" not in eval_summary
    assert eval_summary["judge_consistency"] == {
        "repeated_identical_answer_groups": 3,
        "inconsistent_group_count": 1,
        "judge_consistency_rate": 0.666667,
    }
    assert eval_summary["wins"] == 3 and eval_summary["ties"] == 42 and eval_summary["losses"] == 0
    assert eval_summary["paired_accuracy_gain"] == pytest.approx(3 / 45, abs=1e-6)
    assert "[REDACTED]" in (dest / "trajectory.json").read_text(encoding="utf-8")
    assert "[REDACTED]" in (dest / "workspace/NOTES.md").read_text(encoding="utf-8")
    assert not any(
        any(seg in rel for seg in ("evaluate", "final", "rubric", "problems.csv", "val/"))
        for rel in receipt["files"]
    )


def test_evidence_snapshot_prioritizes_scripts_over_large_logs(tmp_path: Path) -> None:
    trial, _ = _make_t2opt_b_trial(tmp_path / "t2opt_b_cap")
    work_dir = trial / "live-storage/work"
    # With max_total=1850 and max_file=2000, alphabetical copying would take big.log first and
    # crowd out z_important.py; prioritized copying admits scripts before secondary logs.
    (work_dir / "big.log").write_text("x" * 1800, encoding="utf-8")
    (work_dir / "z_important.py").write_text("print('keep me')\n", encoding="utf-8")

    dest = tmp_path / "ev_cap"
    snapshot = t2opt_evolve.EvidenceSnapshot(trial, dest, max_file=2000, max_total=1850)
    t2opt_evolve._copy_prioritized_tree(
        snapshot,
        work_dir,
        "workspace",
        skip_dirs=t2opt_evolve.SKIP_WORKSPACE_DIRS,
        skip_suffixes=t2opt_evolve.SKIP_SUBMISSION_SUFFIXES,
        skip_filenames=t2opt_evolve.FORBIDDEN_WORKSPACE_FILENAMES,
    )
    assert "workspace/z_important.py" in snapshot.files
    assert "workspace/big.log" in snapshot.omitted


def test_evidence_snapshot_accepts_regrade_summary_and_blocks_final_dir(tmp_path: Path) -> None:
    trial, _ = _make_t2opt_b_trial(tmp_path / "t2opt_regrade")
    regrade_dir = trial / "regrades/retry1"
    report = _make_paired_report(
        num_cases=15,
        repeats=3,
        metric=t2opt_feedback.TASK_B_METRIC,
        seed_scores=[0] * 45,
        final_scores=[1] * 5 + [0] * 40,
        case_prefix="valhb",
        binary=True,
    )
    _write_json(regrade_dir / "summary.json", report)
    _write_json(
        regrade_dir / "reward.json",
        {t2opt_feedback.TASK_B_METRIC: report[t2opt_feedback.TASK_B_METRIC]},
    )

    dest = tmp_path / "ev_regrade"
    receipt = t2opt_evolve.evidence_snapshot(trial, dest, evaluation=regrade_dir)
    assert receipt["feedback"]["evaluation"] == "regrades/retry1"
    assert "evaluation/summary.json" in receipt["omitted"]
    assert "valhb001" not in (dest / "evaluation/eval_summary.json").read_text(encoding="utf-8")

    # Blocked internal held-out directories must be rejected even if they hold summary.json.
    with pytest.raises(ValueError, match="Blocked held-out evaluation path"):
        t2opt_evolve.evidence_snapshot(
            trial, tmp_path / "ev_blocked", evaluation=trial / "t2opt-evaluations/final"
        )
    assert (
        t2opt_search.parse_trial_outcome(trial, evaluation=trial / "t2opt-evaluations/final").status
        == "broken"
    )

    # Symlink evaluation dir escaping trial must be rejected.
    outside = tmp_path / "outside_eval"
    outside.mkdir()
    _write_json(outside / "evaluation.json", report)
    link_eval = trial / "regrades/escape"
    link_eval.symlink_to(outside)
    assert t2opt_search.parse_trial_outcome(trial, evaluation=link_eval).status == "broken"
    with pytest.raises(ValueError, match="without symlinks"):
        t2opt_evolve.evidence_snapshot(trial, tmp_path / "ev_sym", evaluation=link_eval)


def test_outcome_parsers_cover_positive_zero_negative_invalid_and_broken(tmp_path: Path) -> None:
    t_pos, _ = _make_t2opt_b_trial(tmp_path / "pos", gain_delta=3)
    out_pos = t2opt_search.parse_trial_outcome(t_pos)
    assert out_pos.status == "completed" and out_pos.reward == pytest.approx(3 / 45, abs=1e-6)

    t_zero, _ = _make_t2opt_b_trial(tmp_path / "zero", gain_delta=0)
    out_zero = t2opt_search.parse_trial_outcome(t_zero)
    assert out_zero.status == "completed" and out_zero.reward == 0.0

    t_neg, _ = _make_t2opt_b_trial(tmp_path / "neg", gain_delta=-2)
    out_neg = t2opt_search.parse_trial_outcome(t_neg)
    assert out_neg.status == "completed" and out_neg.reward == pytest.approx(-2 / 45, abs=1e-6)

    t_inv, _ = _make_t2opt_b_trial(
        tmp_path / "inv",
        report_override={"status": "invalid_submission", "error": "missing harness.py"},
        write_reward=False,
    )
    out_inv = t2opt_search.parse_trial_outcome(t_inv)
    assert out_inv.status == "invalid_submission" and out_inv.reward is None

    for name, override, write_reward, reward_override in (
        ("incomplete", {"status": "incomplete", "eligible_for_aggregation": False}, False, None),
        (
            "contaminated",
            {"status": "gateway_contaminated", "eligible_for_aggregation": False},
            False,
            None,
        ),
        (
            "ineligible",
            _make_paired_report(
                num_cases=15,
                repeats=3,
                metric=t2opt_feedback.TASK_B_METRIC,
                seed_scores=[0] * 45,
                final_scores=[0] * 45,
                case_prefix="valhb",
                eligible=False,
            ),
            True,
            None,
        ),
        (
            "subset",
            _make_paired_report(
                num_cases=15,
                repeats=3,
                metric=t2opt_feedback.TASK_B_METRIC,
                seed_scores=[0] * 45,
                final_scores=[0] * 45,
                case_prefix="valhb",
                extra={"is_subset_eval": True},
            ),
            True,
            None,
        ),
        (
            "wrong_metric",
            _make_paired_report(
                num_cases=15,
                repeats=3,
                metric=t2opt_feedback.TASK_N_METRIC,
                seed_scores=[0] * 45,
                final_scores=[0] * 45,
                case_prefix="valhb",
            ),
            True,
            {t2opt_feedback.TASK_B_METRIC: 0.0},
        ),
        (
            "missing_reward",
            None,
            False,
            None,
        ),
        (
            "reward_mismatch",
            None,
            True,
            {t2opt_feedback.TASK_B_METRIC: 0.99},
        ),
        (
            "short_pairs",
            _make_paired_report(
                num_cases=14,
                repeats=3,
                metric=t2opt_feedback.TASK_B_METRIC,
                seed_scores=[0] * 42,
                final_scores=[0] * 42,
                case_prefix="valhb",
            ),
            True,
            {t2opt_feedback.TASK_B_METRIC: 0.0},
        ),
        (
            "wrong_wins",
            _make_paired_report(
                num_cases=15,
                repeats=3,
                metric=t2opt_feedback.TASK_B_METRIC,
                seed_scores=[0] * 45,
                final_scores=[1] * 3 + [0] * 42,
                case_prefix="valhb",
                extra={"wins": 99},
            ),
            True,
            None,
        ),
    ):
        trial, _ = _make_t2opt_b_trial(
            tmp_path / name,
            report_override=override,
            write_reward=write_reward,
            reward_override=reward_override,
        )
        outcome = t2opt_search.parse_trial_outcome(trial)
        assert outcome.status == "broken" and outcome.reward is None, f"Case {name} should fail"

    # Task N near-task parser validates 54 continuous pairs and rejects 45-pair Task B reports.
    t_n_ok = _make_t2opt_n_trial(tmp_path / "n_ok", seed_val=0.4, final_val=0.6)
    out_n = t2opt_search.parse_near_trial_outcome(t_n_ok)
    assert out_n.status == "completed" and out_n.reward == pytest.approx(0.2, abs=1e-6)
    assert t2opt_search.parse_near_trial_outcome(t_pos).status == "broken"


def test_search_archive_emits_leak_free_eval_summary_and_excludes_raw_report(
    tmp_path: Path,
) -> None:
    secret = "sk-archive-secret-99999"
    trial, _ = _make_t2opt_b_trial(tmp_path / "t2opt_archive_trial", gain_delta=3)
    with Store(tmp_path / "evo") as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        store.update_node(
            root.id,
            status=EVALUATED,
            reward=3 / 45,
            primary_trial=str(trial),
            primary_evaluation="verifier",
        )
        draft = store.fork(root)
        archive_dir = tmp_path / "archive"
        build_archive_snapshot(
            store,
            archive_dir,
            exclude_node_id=draft.id,
            secrets=(secret,),
            archive_summary_fn=t2opt_search.SPEC.archive_summary_fn,
        )

        assert (archive_dir / "nodes.json").is_file()
        assert (archive_dir / f"nodes/{root.id}/evaluation/reward.json").is_file()
        eval_summary_path = archive_dir / f"nodes/{root.id}/evaluation/eval_summary.json"
        assert eval_summary_path.is_file()
        eval_summary = json.loads(eval_summary_path.read_text(encoding="utf-8"))
        assert eval_summary["wins"] == 3 and eval_summary["ties"] == 42
        assert "pairs" not in eval_summary
        assert "inconsistencies" not in eval_summary.get("judge_consistency", {})
        assert not (archive_dir / f"nodes/{root.id}/evaluation/evaluation.json").exists()
        assert not (archive_dir / f"nodes/{root.id}/evaluation/summary.json").exists()
        for path in archive_dir.rglob("*"):
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                assert "valhb001" not in text
                assert "SECRET_HELD_OUT_ANSWER_TOKEN" not in text
                assert "val_secret" not in text

        # Archive callback rejects traversal filenames and redacts secrets.
        archive_dir2 = tmp_path / "archive2"
        build_archive_snapshot(
            store,
            archive_dir2,
            exclude_node_id=draft.id,
            secrets=(secret,),
            archive_summary_fn=lambda _t, _e: {
                "../escape.json": "bad",
                "safe_note.json": json.dumps({"token": secret}),
            },
        )
        assert not (archive_dir2 / f"nodes/{root.id}/escape.json").exists()
        safe_text = (archive_dir2 / f"nodes/{root.id}/evaluation/safe_note.json").read_text(
            encoding="utf-8"
        )
        assert secret not in safe_text and "[REDACTED]" in safe_text


def test_relative_trial_with_absolute_evaluation_works_and_still_blocks_symlinks(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    trial_rel = Path("jobs/terminus2opt_task_b/j1/t1")
    trial_abs, _ = _make_t2opt_b_trial(tmp_path / trial_rel, gain_delta=3)

    outcome = t2opt_search.parse_trial_outcome(trial_rel, evaluation=trial_abs / "verifier")
    assert outcome.status == "completed" and outcome.reward == pytest.approx(3 / 45, abs=1e-6)

    receipt = t2opt_evolve.evidence_snapshot(
        trial_rel, tmp_path / "ev_rel", evaluation=trial_abs / "verifier"
    )
    assert receipt["feedback"]["evaluation"] == "verifier"

    outside = tmp_path / "outside"
    outside.mkdir()
    link = trial_abs / "regrades/escape"
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    assert t2opt_search.parse_trial_outcome(trial_rel, evaluation=link).status == "broken"


def test_terminus2opt_search_task_options_networks_and_seed_cache_forwarding(
    tmp_path: Path, capsys
) -> None:
    import asyncio

    # Parallel > 1 without --networks is rejected to prevent 10.248.0.0/20 CIDR collisions.
    with pytest.raises(ValueError, match="--networks with at least 2"):
        t2opt_search.run_search(
            method="hill_climb",
            agent_config_path=CLAUDE_PRESET,
            job_name="t2opt-par-fail",
            parallel=2,
            dry_run=True,
        )

    # Overlapping or non-/20 or non-private CIDRs are rejected.
    with pytest.raises(ValueError, match="overlapping CIDRs"):
        t2opt_search.resolve_terminus2opt_task_options(
            {"networks": "10.248.0.0/20,10.248.0.0/20"}, parallel=2, eval_near=False
        )
    with pytest.raises(ValueError, match="private IPv4 /20"):
        t2opt_search.resolve_terminus2opt_task_options(
            {"networks": "10.248.0.0/24"}, parallel=1, eval_near=False
        )
    with pytest.raises(ValueError, match="requires --eval-near"):
        t2opt_search.resolve_terminus2opt_task_options(
            {"near_seed_val_cache": tmp_path / "ncache"}, parallel=1, eval_near=False
        )
    with pytest.raises(ValueError, match="directory does not exist"):
        t2opt_search.resolve_terminus2opt_task_options(
            {"seed_val_cache": tmp_path / "missing-cache"},
            parallel=1,
            eval_near=False,
            dry_run=False,
        )

    dev_cache = tmp_path / "dev-seed-cache"
    val_cache = tmp_path / "val-seed-cache"
    near_val_cache = tmp_path / "near-val-seed-cache"
    for cache_dir in (dev_cache, val_cache, near_val_cache):
        cache_dir.mkdir()

    # CLI dry-run accepts --networks, --concurrency, --seed-{dev,val}-cache, and --near-* options.
    rc = t2opt_search.main(
        [
            "--method",
            "hyperagent",
            "--agent-config",
            str(CLAUDE_PRESET),
            "--job-name",
            "t2opt-par-dry",
            "--parallel",
            "2",
            "--networks",
            "10.248.0.0/20,10.250.0.0/20",
            "--concurrency",
            "8",
            "--seed-dev-cache",
            str(dev_cache),
            "--seed-val-cache",
            str(val_cache),
            "--eval-near",
            "--near-network",
            "10.249.0.0/20",
            "--near-seed-val-cache",
            str(near_val_cache),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["task_options"]["networks"] == ["10.248.0.0/20", "10.250.0.0/20"]
    assert plan["task_options"]["concurrency"] == 8
    assert plan["task_options"]["seed_dev_cache"] == str(dev_cache.resolve())
    assert plan["task_options"]["seed_val_cache"] == str(val_cache.resolve())
    assert "--seed-val-cache" in plan["near_task"]["extra_args"]
    assert "--network" in plan["near_task"]["extra_args"]
    assert "10.249.0.0/20" in plan["near_task"]["extra_args"]
    assert "--concurrency" in plan["near_task"]["extra_args"]

    # HarborTaskEvaluator leases distinct --network slots and forwards cache/concurrency flags.
    resolved = t2opt_search.resolve_terminus2opt_task_options(
        {
            "networks": "10.248.0.0/20,10.250.0.0/20",
            "concurrency": 6,
            "seed_dev_cache": dev_cache,
            "seed_val_cache": val_cache,
        },
        parallel=2,
        eval_near=False,
        dry_run=False,
    )
    seen_cmds: list[list[str]] = []
    jobs_dir = tmp_path / "jobs/terminus2opt_task_b"
    spec = t2opt_search.SPEC.__class__(**{**t2opt_search.SPEC.__dict__, "jobs_dir": jobs_dir})

    def fake_runner(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> int:
        seen_cmds.append(list(cmd))
        job_name = cmd[cmd.index("--job-name") + 1]
        log_path.write_text("ok\n", encoding="utf-8")
        _make_t2opt_b_trial(jobs_dir / job_name / "terminus2opt_task_b__trial", gain_delta=2)
        return 0

    evaluator = HarborTaskEvaluator(
        spec=spec,
        evolution_job_name="t2opt-slot-test",
        base_agent_config_path=CLAUDE_PRESET,
        agent_import_path="infra.claude_agent:PreparedClaude",
        replicates=1,
        max_retries=0,
        gpu_slots=[None, None],
        extra_task_args=resolved.task_args,
        slot_args=resolved.slot_args,
        root=tmp_path,
        subprocess_runner=fake_runner,
    )

    with Store(tmp_path / "slot-store") as store:
        root = store.start(instruction_file="CLAUDE.md", allow_improve_md=False)
        child = store.fork(root)

        async def _run_both():
            return await asyncio.gather(
                evaluator.measure(root, store.eval_path(root.id)),
                evaluator.measure(child, store.eval_path(child.id)),
            )

        ev1, ev2 = asyncio.run(_run_both())
        assert ev1.reward == pytest.approx(2 / 45, abs=1e-6)
        assert ev2.reward == pytest.approx(2 / 45, abs=1e-6)
        assigned_networks = {cmd[cmd.index("--network") + 1] for cmd in seen_cmds}
        assert assigned_networks == {"10.248.0.0/20", "10.250.0.0/20"}
        for cmd in seen_cmds:
            assert cmd[cmd.index("--concurrency") + 1] == "6"
            assert cmd[cmd.index("--seed-dev-cache") + 1] == str(dev_cache.resolve())
            assert cmd[cmd.index("--seed-val-cache") + 1] == str(val_cache.resolve())


def test_end_to_end_terminus2opt_search_with_negative_zero_and_eval_near(tmp_path: Path) -> None:
    seed_trial, _ = _make_t2opt_b_trial(tmp_path / "jobs/terminus2opt_task_b/r0", gain_delta=0)
    env_file = tmp_path / "test.env"
    env_file.write_text("AGENT_BASE_URL=https://api.example.test\n", encoding="utf-8")

    class FakeMutator:
        async def propose(self, ctx, node, parent) -> str | None:
            (Path(node.genome_dir) / EXPERIENCE_DIR / "CLAUDE.md").write_text(
                f"Harness optimization lesson for node {node.id}\n", encoding="utf-8"
            )
            return None

    class FakeEval:
        def __init__(self, scores: dict[int, float]) -> None:
            self.scores = scores

        async def measure(self, node, eval_dir: Path):
            score = self.scores[node.id]
            return Evaluation(
                eval_dir=str(eval_dir),
                reward=score,
                outcomes=[{"replicate": 1, "status": "completed", "reward": score}],
                primary_trial=str(seed_trial),
            )

    class FakeNearEval:
        async def evaluate_config(self, cfg_path: Path, eval_dir: Path, *, label: str = "near"):
            return Evaluation(
                eval_dir=str(eval_dir),
                reward=0.1356,
                outcomes=[{"replicate": 1, "status": "completed", "reward": 0.1356}],
                primary_trial="/fake/terminus2opt_task_n/trial",
            )

    receipt = t2opt_search.run_search(
        method="hyperagent",
        agent_config_path=CLAUDE_PRESET,
        job_name="t2opt-ha-e2e",
        hours=1.0,
        max_nodes=2,
        parallel=1,
        poll=0.005,
        seed_trial=seed_trial,
        eval_near=True,
        env_file=env_file,
        root=tmp_path,
        mutator_override=FakeMutator(),
        evaluator_override=FakeEval({2: -0.044444, 3: 0.177778}),
        near_evaluator_override=FakeNearEval(),
    )
    assert receipt["family"] == "terminus2opt"
    assert receipt["task_name"] == "terminus2opt_task_b"
    assert receipt["metric_key"] == "paired_accuracy_gain"
    assert receipt["root_reward"] == 0.0
    assert receipt["selected_node"] == 3
    assert receipt["selected_reward"] == pytest.approx(0.177778)
    assert receipt["near_evaluation"]["task_name"] == "terminus2opt_task_n"
    assert receipt["near_evaluation"]["metric_key"] == "paired_score_gain"
    assert receipt["near_evaluation"]["reward"] == pytest.approx(0.1356)
    r1_cfg = json.loads(Path(receipt["r1_agent_config"]).read_text(encoding="utf-8"))
    assert ExperienceSpec(**r1_cfg["kwargs"]["experience"]).verify() == ["CLAUDE.md"]


@pytest.mark.parametrize("instruction_file", ["CLAUDE.md", "AGENTS.md"])
def test_build_evolution_task_supports_both_instruction_files(
    tmp_path: Path, instruction_file: str
) -> None:
    task_dir = tmp_path / f"evo-{instruction_file}"
    t2opt_evolve.build_evolution_task(
        task_dir,
        t2opt_evolve.DEFAULT_IMAGE,
        t2opt_evolve.DEFAULT_SECONDS,
        instruction_file=instruction_file,
    )
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    assert "Terminus2OPT Task B" in instruction
    assert instruction_file in instruction
    assert "3600 seconds" in instruction


@pytest.mark.parametrize("script_name", ["evolve.py", "search.py"])
def test_terminus2opt_evolution_clis_work_outside_checkout(
    tmp_path: Path, script_name: str
) -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    script_path = ROOT / "evolution/families/terminus2opt" / script_name
    result = subprocess.run(
        [sys.executable, "-B", str(script_path), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    assert "usage:" in result.stdout.lower()
