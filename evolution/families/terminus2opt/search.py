"""Terminus2OPT Task B (BMB-B1-Fast40) closed-loop CLI for hill_climb and hyperagent."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.terminus2opt.evolve import DEFAULT_SECONDS, GUIDANCE, evidence_snapshot
from evolution.families.terminus2opt.feedback import (
    TASK_B_EXPECTED_PAIRS,
    TASK_B_METRIC,
    TASK_B_NAME,
    TASK_N_EXPECTED_PAIRS,
    TASK_N_METRIC,
    TASK_N_NAME,
    parse_terminus2opt_trial_outcome,
)
from evolution.hill_climb.config import build_config as build_hill_climb_config
from evolution.hyperagent.config import build_config as build_hyperagent_config
from evolution.search.evaluator import FamilySearchSpec, NearTaskSpec, TrialOutcome
from evolution.search.runner import run_search as _run_search, run_search_cli

METHODS = {
    "hill_climb": build_hill_climb_config,
    "hyperagent": build_hyperagent_config,
}


def parse_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Validate and extract ``paired_accuracy_gain`` from a Terminus2OPT Task B trial."""
    return parse_terminus2opt_trial_outcome(
        trial,
        evaluation=evaluation,
        task_name=TASK_B_NAME,
        metric_key=TASK_B_METRIC,
        expected_pairs=TASK_B_EXPECTED_PAIRS,
        binary=True,
    )


def parse_near_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Validate and extract ``paired_score_gain`` from a Terminus2OPT Task N trial."""
    return parse_terminus2opt_trial_outcome(
        trial,
        evaluation=evaluation,
        task_name=TASK_N_NAME,
        metric_key=TASK_N_METRIC,
        expected_pairs=TASK_N_EXPECTED_PAIRS,
        binary=False,
    )


NEAR_SPEC = NearTaskSpec(
    task_name=TASK_N_NAME,
    task_run_script=ROOT / "tasks/terminus2opt_task_n/run.py",
    jobs_dir=ROOT / "jobs/terminus2opt_task_n",
    metric_key=TASK_N_METRIC,
    gpus_per_trial=0,
    parse_trial_outcome_fn=parse_near_trial_outcome,
)

SPEC = FamilySearchSpec(
    family_name="terminus2opt",
    task_name=TASK_B_NAME,
    task_run_script=ROOT / "tasks/terminus2opt_task_b/run.py",
    jobs_dir=ROOT / "jobs/terminus2opt_task_b",
    metric_key=TASK_B_METRIC,
    gpus_per_trial=0,
    default_turn_seconds=DEFAULT_SECONDS,
    guidance=GUIDANCE,
    evidence_snapshot_fn=evidence_snapshot,
    parse_trial_outcome_fn=parse_trial_outcome,
    near_task=NEAR_SPEC,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on Terminus2OPT Task B."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    return _run_search(spec=SPEC, method_name=method, method_builder=METHODS[method], **kwargs)


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = [
    "METHODS",
    "NEAR_SPEC",
    "ROOT",
    "SPEC",
    "main",
    "parse_near_trial_outcome",
    "parse_trial_outcome",
    "run_search",
]


if __name__ == "__main__":
    raise SystemExit(main())
