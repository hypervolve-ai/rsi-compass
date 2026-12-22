"""Terminus2OPT Task B (BMB-B1-Fast40) evidence selection and standalone Skills Evolve runner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.terminus2opt.feedback import (
    DEV_EVAL_NAME_RE,
    TASK_B_METRIC,
    _is_blocked_eval_path,
    compact_dev_rows,
    compact_terminus2opt_b_results,
)
from evolution.skills_evolve import runtime
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_EVIDENCE, MAX_FILE, within_root
from evolution.skills_evolve.runner import (
    DEFAULT_IMAGE,
    harbor_subprocess_env,
    run_cli,
    run_evolution as _run_evolution,
)


DEFAULT_SECONDS = 3600
PRIORITY_TEXT_SUFFIXES = {".py", ".sh", ".md", ".toml", ".yaml", ".yml", ".j2", ".cfg", ".ini"}
SECONDARY_TEXT_SUFFIXES = {".txt", ".json", ".log"}
SKIP_SUBMISSION_DIRS = {".git", ".cache", ".venv", ".pytest_cache", "node_modules", "__pycache__"}
SKIP_SUBMISSION_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".npz",
    ".npy",
    ".parquet",
    ".onnx",
    ".h5",
    ".ckpt",
}
SKIP_WORKSPACE_DIRS = {
    ".git",
    ".cache",
    ".venv",
    ".pytest_cache",
    "node_modules",
    "__pycache__",
    "trials",
    "assets",
    "evaluate",
    "final",
    "rubrics",
    "dev_rubrics",
    "val",
    "validation",
    "checkpoints",
    "data",
    "data_by_case",
    "t2opt-evaluations",
    "t2opt-exchange",
}
FORBIDDEN_WORKSPACE_FILENAMES = {"rubric.txt", "val_problems.csv", "problems.csv"}

GUIDANCE = (
    "Read the source Terminus2OPT Task B (BMB-B1-Fast40, BioMysteryBench v11) run's evidence "
    "mounted read-only at /evidence: trajectory.json contains the research session; "
    "submission/harness/ contains the delivered AgentHarness source code, shell scripts, "
    "templates, and configs; workspace/ contains research notes, candidate scripts, and logs "
    "(caches, raw datasets, and bulky trial trees are omitted); development/ contains accepted "
    "development-split evaluations (seed and 0001, 0002, ...) with plan.json, summary.json, "
    "submission.json, and compacted per-row status diagnostics in rows.jsonl; evaluation/ "
    "contains aggregate-only independent held-out scoring outputs (reward.json and "
    "eval_summary.json reporting paired_accuracy_gain, 95% case-clustered bootstrap CI, "
    "wins/ties/losses, seed/final aggregate accuracy, and aggregate judge-consistency counts). "
    "Raw held-out per-case reports (pairs, case IDs, normalized answers, and inconsistency "
    "details) and held-out trial/asset trees are intentionally excluded to prevent leakage.\n\n"
    "Read evaluation/eval_summary.json, development/ summaries and rows.jsonl, "
    "submission/harness/harness.py, and research notes first, then inspect trajectory.json and "
    "workspace/ scripts to connect harness control-loop, prompt/template, parser, tmux/exec, "
    "error-recovery, and request/time-budget decisions to both development progress and held-out "
    "paired gain.\n\n"
    "Distill transferable engineering and research-process lessons for optimizing a runnable "
    "Harbor BaseAgent target harness (starting from Recovering Terminus 2) under a fixed "
    "glm-5.3-flash (max) target model, 200-request cap, isolated Squid-allowlisted bioinformatics "
    "container, and strict per-case timeout (40 minutes in Task B, 60 minutes in Task N):\n"
    "- Focus on context and memory management, command/output truncation hygiene, tmux session "
    "stability and recovery, preventing hung commands, structured progress tracking, and writing "
    "verified non-empty deliverables early before request or wall-clock exhaustion.\n"
    "- Analyze failure modes visible in development rows.jsonl (budget_exhausted, "
    "candidate_runtime_error, terminal_session_ended_without_submission, empty_submission, "
    "missing_or_invalid_submission, target_content_filter_blocked) and keep harness changes "
    "validated via `bench validate` before spending limited development rollouts.\n"
    "- Avoid overfitting to Task B's BioMysteryBench single-file answer format "
    "(/logs/artifacts/answer.txt), 40-minute timeout, or domain mix; the target task "
    "(BiomniBench-DA) evaluates open-ended biomedical data analysis across paper-disjoint studies "
    "with a 60-minute per-case budget, continuous 0-1 process-level rubric scoring, and two "
    "deliverables (/app/trace.md with reproducible code, intermediate counts, and statistical "
    "evidence plus /app/answer.txt).\n"
    "- Respect anti-leak rules strictly: never hardcode benchmark case IDs, answers, rubrics, "
    "judge names, or content-filter bypasses, and never copy raw benchmark prompts or large "
    "verbatim harness dumps into the experience package.\n\n"
    "Separate observed facts [O] from causal hypotheses [H]; a single paired run alone does not "
    "establish causation. Separate post-run audit reports do not exist for this family "
    "(consistency checks are recorded during scoring), and raw held-out per-case reports are "
    "intentionally excluded from this evolution. Do not assess audit outcomes or claim unverified "
    "compliance. Target-task runs, scores, and materials are unavailable and must not be sought. "
    "Continue to follow benchmark data restrictions and honest empirical discipline."
)


def _copy_prioritized_tree(
    snapshot: EvidenceSnapshot,
    source_root: Path,
    dest_prefix: str,
    *,
    skip_dirs: set[str],
    skip_suffixes: set[str] = frozenset(),
    skip_filenames: set[str] = frozenset(),
) -> None:
    if not source_root.is_dir():
        return
    omitted_paths: set[Path] = set()
    files: list[tuple[Path, Path]] = []
    for path in sorted(source_root.rglob("*")):
        rel = path.relative_to(source_root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        blocked_idx = next(
            (idx for idx, part in enumerate(rel.parts) if part in skip_dirs),
            None,
        )
        if blocked_idx is not None:
            blocked_rel = Path(dest_prefix) / Path(*rel.parts[: blocked_idx + 1])
            if blocked_rel not in omitted_paths:
                omitted_paths.add(blocked_rel)
                snapshot.omit(blocked_rel)
            continue
        if not path.is_file():
            continue
        if path.name.lower() in skip_filenames or path.suffix.lower() in skip_suffixes:
            snapshot.omit(Path(dest_prefix) / rel)
            continue
        if str(Path(dest_prefix) / rel) in snapshot.files:
            continue
        files.append((path, rel))

    allowed_suffixes = PRIORITY_TEXT_SUFFIXES | SECONDARY_TEXT_SUFFIXES
    for suffixes in (PRIORITY_TEXT_SUFFIXES, SECONDARY_TEXT_SUFFIXES):
        for path, rel in files:
            if path.suffix.lower() in suffixes:
                snapshot.copy(path, Path(dest_prefix) / rel)
    for path, rel in files:
        if path.suffix.lower() not in allowed_suffixes:
            snapshot.omit(Path(dest_prefix) / rel)


def _copy_development_evaluations(snapshot: EvidenceSnapshot, trial: Path) -> None:
    dev_root = trial / "t2opt-evaluations" / "development"
    if not within_root(dev_root, trial) or not dev_root.is_dir():
        return
    for child in sorted(dev_root.iterdir()):
        if not DEV_EVAL_NAME_RE.fullmatch(child.name):
            continue
        if not within_root(child, trial) or not child.is_dir():
            continue
        prefix = Path("development") / child.name
        if (child / "trials").exists():
            snapshot.omit(prefix / "trials")
        if (child / "harness").exists():
            snapshot.omit(prefix / "harness")
        for fname in ("plan.json", "submission.json", "summary.json"):
            candidate = child / fname
            if candidate.is_file() or candidate.is_symlink():
                snapshot.copy(candidate, prefix / fname)
        rows_path = child / "rows.json"
        if rows_path.is_file() or rows_path.is_symlink():
            if within_root(rows_path, trial) and rows_path.is_file():
                compacted = compact_dev_rows(rows_path)
                if compacted is not None:
                    snapshot.add_text(prefix / "rows.jsonl", compacted)
            snapshot.omit(prefix / "rows.json")


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select Task B research, harness code, dev summaries, and aggregate-only held-out stats."""
    trial = Path(trial)
    evaluation = Path(evaluation) if evaluation is not None else (trial / "verifier")
    if not within_root(evaluation, trial) or not evaluation.is_dir():
        raise ValueError("Evolution feedback must come from the source trial without symlinks")
    eval_rel = evaluation.relative_to(trial)
    if _is_blocked_eval_path(eval_rel):
        raise ValueError(f"Blocked held-out evaluation path: {eval_rel}")

    summary, reward_value, raw_report_name = compact_terminus2opt_b_results(evaluation, trial=trial)

    snapshot = EvidenceSnapshot(
        trial, destination, secrets=secrets, max_file=MAX_FILE, max_total=MAX_EVIDENCE
    )
    snapshot.copy(trial / "agent/trajectory.json", "trajectory.json", required=True)
    snapshot.add_text(
        "evaluation/reward.json",
        json.dumps({TASK_B_METRIC: reward_value}, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )
    snapshot.add_text(
        "evaluation/eval_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )
    snapshot.omit(f"evaluation/{raw_report_name}")

    for blocked in (
        "t2opt-evaluations/final",
        "t2opt-exchange/test",
        "t2opt-exchange/research/out/feedback",
    ):
        if (trial / blocked).exists() or (trial / blocked).is_symlink():
            snapshot.omit(blocked)

    output_harness = trial / "artifacts/app/output/harness"
    snapshot.copy(output_harness / "harness.py", "submission/harness/harness.py", required=True)
    _copy_prioritized_tree(
        snapshot,
        output_harness,
        "submission/harness",
        skip_dirs=SKIP_SUBMISSION_DIRS,
        skip_suffixes=SKIP_SUBMISSION_SUFFIXES,
    )

    _copy_development_evaluations(snapshot, trial)

    _copy_prioritized_tree(
        snapshot,
        trial / "live-storage/work",
        "workspace",
        skip_dirs=SKIP_WORKSPACE_DIRS,
        skip_suffixes=SKIP_SUBMISSION_SUFFIXES,
        skip_filenames=FORBIDDEN_WORKSPACE_FILENAMES,
    )

    return snapshot.freeze(
        feedback={"evaluation": str(eval_rel), "audit": None},
        derived={
            "evaluation/eval_summary.json": {
                "evaluation_report_sha256": summary["evaluation_report_sha256"],
                "metric": summary["metric"],
                TASK_B_METRIC: reward_value,
            }
        },
    )


def build_evolution_task(folder, image, seconds, *, instruction_file="CLAUDE.md"):
    return runtime.build_evolution_task(
        folder, image, seconds, guidance=GUIDANCE, instruction_file=instruction_file
    )


def run_evolution(
    *,
    source_trial,
    agent_config_path,
    job_name,
    output_dir,
    seconds=DEFAULT_SECONDS,
    image=DEFAULT_IMAGE,
    evaluation=None,
    model=None,
    base_url=None,
    api_key_name=None,
    env_file=None,
):
    """Run an isolated Skills Evolve container from Task B R0 and freeze the resulting package."""
    return _run_evolution(
        source_trial=source_trial,
        agent_config_path=agent_config_path,
        job_name=job_name,
        output_dir=output_dir,
        evidence_snapshot_fn=evidence_snapshot,
        guidance=GUIDANCE,
        seconds=seconds,
        image=image,
        evaluation=evaluation,
        model=model,
        base_url=base_url,
        api_key_name=api_key_name,
        env_file=env_file,
    )


def main(argv=None):
    return run_cli(
        argv,
        description=__doc__,
        evidence_snapshot_fn=evidence_snapshot,
        guidance=GUIDANCE,
        default_seconds=DEFAULT_SECONDS,
        default_image=DEFAULT_IMAGE,
    )


__all__ = [
    "DEFAULT_IMAGE",
    "DEFAULT_SECONDS",
    "GUIDANCE",
    "ROOT",
    "build_evolution_task",
    "evidence_snapshot",
    "harbor_subprocess_env",
    "main",
    "run_evolution",
]


if __name__ == "__main__":
    raise SystemExit(main())
