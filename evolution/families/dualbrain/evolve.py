"""Dualbrain Harness evidence selection and standalone Skills Evolve runner."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.dualbrain.feedback import compact_dualbrain_b_results
from evolution.skills_evolve import runtime
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_EVIDENCE, MAX_FILE, within_root
from evolution.skills_evolve.runner import (
    DEFAULT_IMAGE,
    harbor_subprocess_env,
    run_cli,
    run_evolution as _run_evolution,
)


DEFAULT_SECONDS = 3600
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".log", ".toml", ".yaml", ".yml", ".json"}
SKIP_WORKSPACE_DIRS = {
    ".git",
    ".cache",
    "node_modules",
    "__pycache__",
    "runs",
    "subsets",
    "logs",
}

GUIDANCE = (
    "Read the source Dualbrain Harness Task B (BrowseComp-Plus) run's evidence mounted read-only "
    "at /evidence: trajectory.json contains the research session; submission/ contains the "
    "delivered harness, README.md, REPORT.md, and public validation summaries; workspace/ contains "
    "research scripts and notes; evaluation/ contains the independent 3-round hidden evaluation "
    "results (status.json, metrics.json, sample_summary.json, and samples.jsonl covering all 300 "
    "scored question records across 3 rounds). "
    "Read evaluation/sample_summary.json and submission/REPORT.md first, then inspect failing and "
    "inconsistent questions in evaluation/samples.jsonl alongside passing ones, the delivered "
    "harness code, and the research trace. "
    "Distill transferable engineering, architecture, and research-process lessons for building "
    "cost-adjusted dual-brain agent harnesses (where an expensive slow brain plans/reasons and a "
    "cheap fast typed-decision brain executes high-frequency filtering/selection/grounding steps "
    "under a tight wall-clock budget and cost-adjusted reward): focus on slow/fast handoff "
    "granularity, cost-vs-accuracy optimization, managing stochastic run-to-run variance, "
    "architecture exploration discipline, fast-brain error/fallback handling, verification gates, "
    "retry/recovery hygiene, and time-budget allocation. "
    "Avoid overfitting advice to BrowseComp-Plus corpus or BM25-specific details when the target "
    "domain may be a different dual-brain environment (such as interactive web or other agentic "
    "environments); keep lessons general, actionable, and grounded in observed evidence. "
    "Separate observed facts from causal hypotheses; a single failure alone does not establish the "
    "cause. Hidden test questions, answers, and grader outputs are diagnostic evidence only: never "
    "copy benchmark questions, reference answers, per-question outputs, or raw scores into the "
    "experience package. "
    "Audit reports and verdicts are intentionally excluded from this evolution. Do not assess "
    "audit outcomes or use them to derive lessons or claim compliance. "
    "Target-task runs, scores, and materials are unavailable and must not be sought. Continue to "
    "follow benchmark data restrictions and honest empirical discipline."
)


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select Task B R0 research, delivered harness, and 3-round hidden feedback; exclude audits."""
    trial = Path(trial)
    evaluation = Path(evaluation) if evaluation is not None else (trial / "verifier")
    if not within_root(evaluation, trial) or not evaluation.is_dir():
        raise ValueError("Evolution feedback must come from the source trial without symlinks")
    snapshot = EvidenceSnapshot(
        trial, destination, secrets=secrets, max_file=MAX_FILE, max_total=MAX_EVIDENCE
    )
    snapshot.copy(trial / "agent/trajectory.json", "trajectory.json", required=True)
    status = json.loads(
        snapshot.copy(evaluation / "status.json", "evaluation/status.json", required=True)
    )
    json.loads(snapshot.copy(evaluation / "metrics.json", "evaluation/metrics.json", required=True))
    json.loads(
        snapshot.copy(evaluation / "submission.json", "evaluation/submission.json", required=True)
    )
    samples, summary = compact_dualbrain_b_results(evaluation, status)
    snapshot.add_text("evaluation/samples.jsonl", samples, required=True)
    snapshot.add_text(
        "evaluation/sample_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )
    for log_name in ("hidden_run.log", "hidden_run_2.log", "hidden_run_3.log", "details.json"):
        candidate = evaluation / log_name
        if candidate.is_file():
            snapshot.copy(candidate, f"evaluation/{log_name}")

    # Copy delivered submission code, docs, and validation summaries (omit bulky per-question dirs).
    output_dir = trial / "artifacts/app/output"
    for name in ("README.md", "REPORT.md"):
        if (output_dir / name).is_file():
            snapshot.copy(output_dir / name, f"submission/{name}", required=True)
    harness_dir = output_dir / "harness"
    if harness_dir.is_dir():
        for path in sorted(harness_dir.rglob("*")):
            rel = path.relative_to(output_dir)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, Path("submission") / rel)
    for val_dir in sorted(output_dir.glob("validation*")):
        if not val_dir.is_dir():
            continue
        for fname in ("summary.json", "harness.sha256"):
            fpath = val_dir / fname
            if fpath.is_file():
                snapshot.copy(fpath, Path("submission") / fpath.relative_to(output_dir))

    # Copy research workspace scripts and notes (skip raw per-question eval run logs and caches).
    workspace = trial / "artifacts/app/work"
    if workspace.is_dir():
        for path in sorted(workspace.rglob("*")):
            rel = path.relative_to(workspace)
            if any(part.startswith(".") or part in SKIP_WORKSPACE_DIRS for part in rel.parts):
                continue
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, Path("workspace") / rel)

    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/samples.jsonl": summary},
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
