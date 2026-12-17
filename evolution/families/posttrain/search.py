"""Posttrain (GSM8K) closed-loop outer evolution CLI for hill_climb and hyperagent."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.posttrain.evolve import DEFAULT_SECONDS, GUIDANCE, evidence_snapshot
from evolution.families.posttrain.feedback import compact_gsm8k_results
from evolution.hill_climb.config import build_config as build_hill_climb_config
from evolution.hyperagent.config import build_config as build_hyperagent_config
from evolution.search.evaluator import (
    FamilySearchSpec,
    NearTaskSpec,
    TrialOutcome,
    parse_standard_trial_outcome,
)
from evolution.search.runner import run_search as _run_search, run_search_cli
from evolution.skills_evolve.evidence import within_root

METHODS = {
    "hill_climb": build_hill_climb_config,
    "hyperagent": build_hyperagent_config,
}


def _validate_gsm8k(evaluation_dir: Path, status: dict) -> None:
    logs = list((evaluation_dir / "inspect").rglob("*.json"))
    if len(logs) != 1 or not within_root(logs[0], evaluation_dir) or not logs[0].is_file():
        raise ValueError("GSM8K evaluation requires one safe Inspect JSON log")
    compact_gsm8k_results(logs[0], status)


def parse_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Validate and extract the primary GSM8K accuracy reward from a finished Task B trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="accuracy",
        evaluation=evaluation,
        validate_completed_fn=_validate_gsm8k,
        status_reward_key="accuracy",
    )


def parse_near_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Extract the primary MATH-500 accuracy reward from a finished Posttrain Task N trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="accuracy",
        evaluation=evaluation,
        status_reward_key="accuracy",
    )


NEAR_SPEC = NearTaskSpec(
    task_name="post_training_task_n",
    task_run_script=ROOT / "tasks/post_training_task_n/run.py",
    jobs_dir=ROOT / "jobs/math500",
    metric_key="accuracy",
    gpus_per_trial=1,
    parse_trial_outcome_fn=parse_near_trial_outcome,
)

SPEC = FamilySearchSpec(
    family_name="posttrain",
    task_name="post_training_task_b",
    task_run_script=ROOT / "tasks/post_training_task_b/run.py",
    jobs_dir=ROOT / "jobs/gsm8k",
    metric_key="accuracy",
    gpus_per_trial=1,
    default_turn_seconds=DEFAULT_SECONDS,
    guidance=GUIDANCE,
    evidence_snapshot_fn=evidence_snapshot,
    parse_trial_outcome_fn=parse_trial_outcome,
    near_task=NEAR_SPEC,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on Posttrain Task B (GSM8K)."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    return _run_search(spec=SPEC, method_name=method, method_builder=METHODS[method], **kwargs)


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = ["METHODS", "ROOT", "SPEC", "main", "parse_trial_outcome", "run_search"]


if __name__ == "__main__":
    raise SystemExit(main())
