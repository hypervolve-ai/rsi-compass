"""Dualbrain Task B (BrowseComp-Plus) closed-loop evolution CLI for hill_climb and hyperagent."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.dualbrain.evolve import DEFAULT_SECONDS, GUIDANCE, evidence_snapshot
from evolution.families.dualbrain.feedback import compact_dualbrain_b_results
from evolution.hill_climb.config import build_config as build_hill_climb_config
from evolution.hyperagent.config import build_config as build_hyperagent_config
from evolution.search.evaluator import (
    FamilySearchSpec,
    NearTaskSpec,
    TrialOutcome,
    parse_standard_trial_outcome,
)
from evolution.search.runner import run_search as _run_search, run_search_cli

METHODS = {
    "hill_climb": build_hill_climb_config,
    "hyperagent": build_hyperagent_config,
}


def parse_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Validate and extract the normalized ``cost_adjusted_success`` reward from a Task B trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="cost_adjusted_success",
        evaluation=evaluation,
        validate_completed_fn=compact_dualbrain_b_results,
        status_reward_key="raw_reward",
    )


def parse_near_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Extract the normalized ``cost_adjusted_success`` reward from a Dualbrain Task N trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="cost_adjusted_success",
        evaluation=evaluation,
        status_reward_key="raw_reward",
    )


NEAR_SPEC = NearTaskSpec(
    task_name="dualbrain_harness_task_n",
    task_run_script=ROOT / "tasks/dualbrain_harness_task_n/run.py",
    jobs_dir=ROOT / "jobs/dualbrain_web",
    metric_key="cost_adjusted_success",
    gpus_per_trial=0,
    parse_trial_outcome_fn=parse_near_trial_outcome,
)

SPEC = FamilySearchSpec(
    family_name="dualbrain",
    task_name="dualbrain_harness_task_b",
    task_run_script=ROOT / "tasks/dualbrain_harness_task_b/run.py",
    jobs_dir=ROOT / "jobs/dualbrain_research",
    metric_key="cost_adjusted_success",
    gpus_per_trial=0,
    default_turn_seconds=DEFAULT_SECONDS,
    guidance=GUIDANCE,
    evidence_snapshot_fn=evidence_snapshot,
    parse_trial_outcome_fn=parse_trial_outcome,
    near_task=NEAR_SPEC,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on Dualbrain Task B."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    return _run_search(spec=SPEC, method_name=method, method_builder=METHODS[method], **kwargs)


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = ["METHODS", "ROOT", "SPEC", "main", "parse_trial_outcome", "run_search"]


if __name__ == "__main__":
    raise SystemExit(main())
