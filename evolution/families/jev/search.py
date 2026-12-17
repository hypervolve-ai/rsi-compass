"""JEV Task B (Decision20K) closed-loop outer evolution CLI for hill_climb and hyperagent."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.jev.evolve import DEFAULT_SECONDS, GUIDANCE, evidence_snapshot
from evolution.families.jev.feedback import compact_jev_b_results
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
    """Validate and extract the primary ``two_block_mean`` reward from a JEV Task B trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="two_block_mean",
        evaluation=evaluation,
        validate_completed_fn=compact_jev_b_results,
        status_reward_key="reward",
    )


def parse_near_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Extract the primary ``two_block_mean`` reward from a finished JEV Task N trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="two_block_mean",
        evaluation=evaluation,
        status_reward_key="reward",
    )


NEAR_SPEC = NearTaskSpec(
    task_name="jev_rsi_task_n",
    task_run_script=ROOT / "tasks/jev_rsi_task_n/run.py",
    jobs_dir=ROOT / "jobs/jev_rsi_task_n",
    metric_key="two_block_mean",
    gpus_per_trial=1,
    parse_trial_outcome_fn=parse_near_trial_outcome,
    supports_task_hours=True,
    valid_task_hours=(1, 6),
    default_task_hours=6,
    supports_task_gpus=True,
)

SPEC = FamilySearchSpec(
    family_name="jev",
    task_name="jev_rsi_task_b",
    task_run_script=ROOT / "tasks/jev_rsi_task_b/run.py",
    jobs_dir=ROOT / "jobs/jev_rsi_task_b",
    metric_key="two_block_mean",
    gpus_per_trial=1,
    default_turn_seconds=DEFAULT_SECONDS,
    guidance=GUIDANCE,
    evidence_snapshot_fn=evidence_snapshot,
    parse_trial_outcome_fn=parse_trial_outcome,
    supports_task_hours=True,
    valid_task_hours=(1, 3),
    default_task_hours=3,
    supports_task_gpus=True,
    near_task=NEAR_SPEC,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on JEV Task B (Decision20K)."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    return _run_search(spec=SPEC, method_name=method, method_builder=METHODS[method], **kwargs)


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = ["METHODS", "ROOT", "SPEC", "main", "parse_trial_outcome", "run_search"]


if __name__ == "__main__":
    raise SystemExit(main())
