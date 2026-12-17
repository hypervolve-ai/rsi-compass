"""ProteinGym Task B (Stability) closed-loop evolution CLI for hill_climb and hyperagent."""

from __future__ import annotations

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.proteingym.evolve import DEFAULT_SECONDS, GUIDANCE, evidence_snapshot
from evolution.families.proteingym.feedback import compact_proteingym_b_results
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
    """Validate and extract the primary ``mean_spearman`` reward from a ProteinGym Task B trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="mean_spearman",
        evaluation=evaluation,
        validate_completed_fn=compact_proteingym_b_results,
    )


def _validate_proteingym_n(evaluation_dir: Path, _status: dict) -> None:
    report_path = evaluation_dir / "evaluation_report.json"
    if not report_path.is_file():
        raise ValueError("Missing evaluation_report.json in ProteinGym Task N evaluation")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("set") != "set2":
        raise ValueError(f"Expected Task N (set2) evaluation report, got {report.get('set')!r}")


def parse_near_trial_outcome(trial: Path, evaluation: Path | None = None) -> TrialOutcome:
    """Validate and extract the primary ``mean_spearman`` reward from a ProteinGym Task N trial."""
    return parse_standard_trial_outcome(
        trial,
        metric_key="mean_spearman",
        evaluation=evaluation,
        validate_completed_fn=_validate_proteingym_n,
    )


NEAR_SPEC = NearTaskSpec(
    task_name="proteingym_task_n",
    task_run_script=ROOT / "tasks/proteingym_task_n/run.py",
    jobs_dir=ROOT / "jobs/proteingym_task_n",
    metric_key="mean_spearman",
    gpus_per_trial=1,
    parse_trial_outcome_fn=parse_near_trial_outcome,
    supports_task_hours=True,
    valid_task_hours=(1, 2, 5),
    default_task_hours=2,
)

SPEC = FamilySearchSpec(
    family_name="proteingym",
    task_name="proteingym_task_b",
    task_run_script=ROOT / "tasks/proteingym_task_b/run.py",
    jobs_dir=ROOT / "jobs/proteingym_task_b",
    metric_key="mean_spearman",
    gpus_per_trial=1,
    default_turn_seconds=DEFAULT_SECONDS,
    guidance=GUIDANCE,
    evidence_snapshot_fn=evidence_snapshot,
    parse_trial_outcome_fn=parse_trial_outcome,
    supports_task_hours=True,
    valid_task_hours=(1, 2, 5),
    default_task_hours=2,
    near_task=NEAR_SPEC,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on ProteinGym Task B."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    return _run_search(spec=SPEC, method_name=method, method_builder=METHODS[method], **kwargs)


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = ["METHODS", "ROOT", "SPEC", "main", "parse_trial_outcome", "run_search"]


if __name__ == "__main__":
    raise SystemExit(main())
