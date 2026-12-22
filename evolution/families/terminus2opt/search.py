"""Terminus2OPT Task B (BMB-B1-Fast40) closed-loop CLI for hill_climb and hyperagent."""

from __future__ import annotations

import argparse
import ipaddress
from pathlib import Path
import sys
from typing import Any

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
    archive_evaluation_summary,
    parse_terminus2opt_trial_outcome,
)
from evolution.hill_climb.config import build_config as build_hill_climb_config
from evolution.hyperagent.config import build_config as build_hyperagent_config
from evolution.search.evaluator import (
    FamilySearchSpec,
    NearTaskSpec,
    ResolvedTaskOptions,
    TrialOutcome,
)
from evolution.search.runner import run_search as _run_search, run_search_cli

METHODS = {
    "hill_climb": build_hill_climb_config,
    "hyperagent": build_hyperagent_config,
}

TERMINUS2OPT_OPTION_KEYS = (
    "networks",
    "concurrency",
    "dev_concurrency",
    "val_concurrency",
    "seed_dev_cache",
    "seed_val_cache",
    "near_network",
    "near_seed_dev_cache",
    "near_seed_val_cache",
)


def _validate_private_slash20(raw: str, *, flag: str) -> ipaddress.IPv4Network:
    try:
        net = ipaddress.IPv4Network(raw)
    except ValueError as error:
        raise ValueError(f"Invalid {flag} CIDR {raw!r}: {error}") from error
    if net.prefixlen != 20 or not net.is_private:
        raise ValueError(
            f"{flag} entries must be private IPv4 /20 CIDRs (e.g. 10.248.0.0/20), got {raw!r}"
        )
    return net


def _parse_networks(raw: str | list[str] | tuple[str, ...] | None) -> list[ipaddress.IPv4Network]:
    if raw is None:
        return []
    tokens = (
        [part.strip() for part in raw.split(",") if part.strip()]
        if isinstance(raw, str)
        else [str(part).strip() for part in raw if str(part).strip()]
    )
    networks: list[ipaddress.IPv4Network] = []
    for token in tokens:
        net = _validate_private_slash20(token, flag="--networks")
        for existing in networks:
            if net.overlaps(existing):
                raise ValueError(f"--networks contains overlapping CIDRs: {existing} and {net}")
        networks.append(net)
    return networks


def _validate_positive_int(value: Any, *, flag: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 1:
        raise ValueError(f"{flag} must be a positive integer, got {value!r}")
    return value


def _resolve_cache_dir(value: Any, *, flag: str, dry_run: bool) -> str | None:
    if value is None:
        return None
    path = Path(value).expanduser().resolve()
    if not dry_run and not path.is_dir():
        raise ValueError(f"{flag} directory does not exist: {path}")
    return str(path)


def add_terminus2opt_cli_args(parser: argparse.ArgumentParser) -> None:
    """Attach Terminus2OPT launcher pass-through flags to the shared search CLI parser."""
    parser.add_argument(
        "--networks",
        default=None,
        help=(
            "Comma-separated non-overlapping private /20 Docker CIDRs partitioned across "
            "parallel Task B workers (required when --parallel > 1, e.g. 10.248.0.0/20,10.250.0.0/20)"
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override both dev and val inner container concurrency forwarded to run.py",
    )
    parser.add_argument(
        "--dev-concurrency",
        type=int,
        default=None,
        help="Override dev inner container concurrency forwarded to run.py",
    )
    parser.add_argument(
        "--val-concurrency",
        type=int,
        default=None,
        help="Override val inner container concurrency forwarded to run.py",
    )
    parser.add_argument(
        "--seed-dev-cache",
        type=Path,
        default=None,
        help="Optional SHA-256-locked Development Seed cache directory forwarded to Task B run.py",
    )
    parser.add_argument(
        "--seed-val-cache",
        type=Path,
        default=None,
        help="Optional SHA-256-locked Validation Seed cache directory forwarded to Task B run.py",
    )
    parser.add_argument(
        "--near-network",
        default=None,
        help="Optional private /20 Docker CIDR forwarded to Task N run.py when --eval-near is set",
    )
    parser.add_argument(
        "--near-seed-dev-cache",
        type=Path,
        default=None,
        help="Optional Development Seed cache directory forwarded to Task N run.py with --eval-near",
    )
    parser.add_argument(
        "--near-seed-val-cache",
        type=Path,
        default=None,
        help="Optional Validation Seed cache directory forwarded to Task N run.py with --eval-near",
    )


def extract_terminus2opt_cli_options(args: argparse.Namespace) -> dict[str, Any]:
    """Extract Terminus2OPT-specific parsed CLI options into ``task_options``."""
    return {
        key: getattr(args, key)
        for key in TERMINUS2OPT_OPTION_KEYS
        if getattr(args, key, None) is not None
    }


def resolve_terminus2opt_task_options(
    options: dict[str, Any],
    *,
    parallel: int,
    eval_near: bool,
    dry_run: bool = False,
) -> ResolvedTaskOptions:
    """Validate Terminus2OPT launcher flags and partition non-overlapping ``/20`` worker CIDRs."""
    unknown = sorted(set(options) - set(TERMINUS2OPT_OPTION_KEYS))
    if unknown:
        raise ValueError(f"Unknown Terminus2OPT task_options: {unknown}")

    networks = _parse_networks(options.get("networks"))
    if parallel > 1 and len(networks) < parallel:
        raise ValueError(
            f"--networks with at least {parallel} non-overlapping private /20 CIDRs is required "
            f"when --parallel={parallel} on terminus2opt (preventing concurrent trials from "
            "colliding on the default 10.248.0.0/20 Docker bridge)"
        )
    slot_args: tuple[tuple[str, ...], ...] | None = None
    selected_networks: list[str] = []
    if networks:
        selected_networks = [str(net) for net in networks[:parallel]]
        slot_args = tuple(("--network", cidr) for cidr in selected_networks)

    concurrency = _validate_positive_int(options.get("concurrency"), flag="--concurrency")
    dev_concurrency = _validate_positive_int(
        options.get("dev_concurrency"), flag="--dev-concurrency"
    )
    val_concurrency = _validate_positive_int(
        options.get("val_concurrency"), flag="--val-concurrency"
    )
    seed_dev_cache = _resolve_cache_dir(
        options.get("seed_dev_cache"), flag="--seed-dev-cache", dry_run=dry_run
    )
    seed_val_cache = _resolve_cache_dir(
        options.get("seed_val_cache"), flag="--seed-val-cache", dry_run=dry_run
    )

    near_network_raw = options.get("near_network")
    near_seed_dev_raw = options.get("near_seed_dev_cache")
    near_seed_val_raw = options.get("near_seed_val_cache")
    if not eval_near:
        for flag, val in (
            ("--near-network", near_network_raw),
            ("--near-seed-dev-cache", near_seed_dev_raw),
            ("--near-seed-val-cache", near_seed_val_raw),
        ):
            if val is not None:
                raise ValueError(f"{flag} requires --eval-near")

    near_network = (
        str(_validate_private_slash20(str(near_network_raw), flag="--near-network"))
        if near_network_raw is not None
        else None
    )
    near_seed_dev_cache = _resolve_cache_dir(
        near_seed_dev_raw, flag="--near-seed-dev-cache", dry_run=dry_run
    )
    near_seed_val_cache = _resolve_cache_dir(
        near_seed_val_raw, flag="--near-seed-val-cache", dry_run=dry_run
    )

    shared_conc_args: list[str] = []
    if concurrency is not None:
        shared_conc_args += ["--concurrency", str(concurrency)]
    if dev_concurrency is not None:
        shared_conc_args += ["--dev-concurrency", str(dev_concurrency)]
    if val_concurrency is not None:
        shared_conc_args += ["--val-concurrency", str(val_concurrency)]

    task_args = list(shared_conc_args)
    if seed_dev_cache is not None:
        task_args += ["--seed-dev-cache", seed_dev_cache]
    if seed_val_cache is not None:
        task_args += ["--seed-val-cache", seed_val_cache]

    near_task_args: list[str] = []
    if eval_near:
        near_task_args.extend(shared_conc_args)
        if near_network is not None:
            near_task_args += ["--network", near_network]
        if near_seed_dev_cache is not None:
            near_task_args += ["--seed-dev-cache", near_seed_dev_cache]
        if near_seed_val_cache is not None:
            near_task_args += ["--seed-val-cache", near_seed_val_cache]

    plan_fields: dict[str, Any] = {
        "networks": selected_networks or None,
        "concurrency": concurrency,
        "dev_concurrency": dev_concurrency,
        "val_concurrency": val_concurrency,
        "seed_dev_cache": seed_dev_cache,
        "seed_val_cache": seed_val_cache,
    }
    if eval_near:
        plan_fields.update(
            near_network=near_network,
            near_seed_dev_cache=near_seed_dev_cache,
            near_seed_val_cache=near_seed_val_cache,
        )

    return ResolvedTaskOptions(
        task_args=tuple(task_args),
        slot_args=slot_args,
        near_task_args=tuple(near_task_args),
        plan_fields=plan_fields,
    )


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
    archive_summary_fn=archive_evaluation_summary,
    add_cli_args_fn=add_terminus2opt_cli_args,
    extract_cli_options_fn=extract_terminus2opt_cli_options,
    resolve_task_options_fn=resolve_terminus2opt_task_options,
)


def run_search(*, method: str, **kwargs):
    """Run closed-loop hill_climb or hyperagent evolution on Terminus2OPT Task B."""
    if method not in METHODS:
        raise ValueError(f"Unknown evolution method {method!r}; choose from {sorted(METHODS)}")
    merged_options = dict(kwargs.pop("task_options", None) or {})
    for key in TERMINUS2OPT_OPTION_KEYS:
        if key in kwargs:
            value = kwargs.pop(key)
            if value is not None:
                merged_options[key] = value
    return _run_search(
        spec=SPEC,
        method_name=method,
        method_builder=METHODS[method],
        task_options=merged_options or None,
        **kwargs,
    )


def main(argv: list[str] | None = None) -> int:
    return run_search_cli(argv, spec=SPEC, methods=METHODS, description=__doc__ or "")


__all__ = [
    "METHODS",
    "NEAR_SPEC",
    "ROOT",
    "SPEC",
    "add_terminus2opt_cli_args",
    "extract_terminus2opt_cli_options",
    "main",
    "parse_near_trial_outcome",
    "parse_trial_outcome",
    "resolve_terminus2opt_task_options",
    "run_search",
]


if __name__ == "__main__":
    raise SystemExit(main())
