"""Standalone fixed-harness holdout regrading for Terminus2OPT tasks."""

from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
import sys
from typing import Any

from infra.env_config import add_env_argument, current_environment

from .assets import verify_prepared_assets
from .docker_runner import (
    resolve_service_endpoints,
    run_batch,
    validate_in_container,
)
from .manifest import duration_estimates, load_manifest, manifest_splits
from .paths import asset_root, seed_dir
from .protocol import (
    candidate_digest,
    file_sha256,
    paired_report,
    publish,
    snapshot_candidate,
    static_validate_candidate,
)
from .seed_cache import load_verified_seed_cache
from .spec import SEED_SHA256, Terminus2OptSpec


def _resolve_regrade_output_dir(spec: Terminus2OptSpec, job_name: str) -> Path:
    """Resolve jobs/<task>/regrades/<job_name>, rejecting empty names and path traversal."""
    if not job_name or job_name in {".", ".."} or "/" in job_name or "\\" in job_name:
        raise ValueError(
            f"Invalid --job-name {job_name!r}: must be a single directory name without path separators"
        )
    repo = spec.root.parents[1].resolve()
    regrades_root = (repo / spec.jobs_dir / "regrades").resolve()
    out_dir = (regrades_root / job_name).resolve()
    if out_dir.parent != regrades_root:
        raise ValueError(f"--job-name {job_name!r} escapes {regrades_root}")
    return out_dir


def regrade_harness(
    spec: Terminus2OptSpec,
    *,
    harness_dir: Path,
    output_dir: Path,
    assets_dir: Path,
    network: str,
    concurrency: int,
    cases: list[str] | None = None,
    repeats: int | None = None,
    seed_val_cache: Path | None = None,
    environ: dict[str, str] | None = None,
    cluster_profile: Any | None = None,
    target_worker_venv: Path | None = None,
) -> dict[str, Any]:
    """Validate and score a fixed harness directory on the held-out validation split."""
    verify_prepared_assets(spec, assets_dir)
    endpoints = resolve_service_endpoints(environ)
    manifest_path = spec.root / "manifest.json"
    manifest = load_manifest(manifest_path)
    roster_sha256 = file_sha256(manifest_path)
    val_cases = list(cases) if cases is not None else manifest_splits(manifest)["validation"]
    val_repeats = repeats if repeats is not None else spec.val_repeats

    unknown = [c for c in val_cases if c not in set(manifest["validation_cases"])]
    if unknown:
        raise ValueError(f"Requested cases outside validation split: {unknown[:5]}")

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    staged_harness = output_dir / "harness"
    harness_src = Path(harness_dir).resolve()
    if not staged_harness.exists():
        fingerprint = snapshot_candidate(harness_src.parent, Path(harness_src.name), staged_harness)
    else:
        fingerprint = candidate_digest(staged_harness)
        incoming_fingerprint = candidate_digest(harness_src)
        if incoming_fingerprint != fingerprint:
            raise ValueError(
                f"Existing regrade directory {output_dir} already holds a different harness "
                f"(staged={fingerprint[:12]}, requested={incoming_fingerprint[:12]}); "
                "use a new --job-name instead of overwriting an existing regrade"
            )

    trial_runner = None
    if cluster_profile is not None:
        from .cluster_runner import make_cluster_trial_runner, validate_in_cluster

        trial_runner = make_cluster_trial_runner(cluster_profile, worker_venv=target_worker_venv)

    identical = fingerprint == SEED_SHA256
    if not identical:
        static_validate_candidate(
            spec, staged_harness, forbidden_case_ids=manifest["forbidden_case_ids"]
        )
        if cluster_profile is not None:
            validate_in_cluster(
                spec,
                staged_harness,
                cluster_profile,
                staging_root=output_dir,
                worker_venv=target_worker_venv,
            )
        else:
            validate_in_container(spec, staged_harness)

    cached_rows, cached_manifest, reason = load_verified_seed_cache(
        seed_val_cache,
        spec,
        split="validation",
        cases=val_cases,
        repeats=val_repeats,
        roster_sha256=roster_sha256,
    )
    if cached_rows is None and seed_val_cache is not None:
        print(
            f"warning: ignoring validation seed cache {seed_val_cache} ({reason}); "
            "falling back to live paired Seed evaluation",
            file=sys.stderr,
        )

    if cached_rows is not None:
        seed_rows = cached_rows
        if identical:
            final_rows = cached_rows
        else:
            batch = run_batch(
                spec,
                assets_dir=assets_dir,
                split="validation",
                cases=val_cases,
                repeats=val_repeats,
                versions={"final": staged_harness},
                output_dir=output_dir,
                network=network,
                concurrency=concurrency,
                endpoints=endpoints,
                duration_estimates=duration_estimates(manifest),
                trial_runner=trial_runner,
            )
            final_rows = batch["final"]
        used_cache = True
    else:
        versions = {"seed": seed_dir()}
        if not identical:
            versions = {"final": staged_harness, **versions}
        batch = run_batch(
            spec,
            assets_dir=assets_dir,
            split="validation",
            cases=val_cases,
            repeats=val_repeats,
            versions=versions,
            output_dir=output_dir,
            network=network,
            concurrency=concurrency,
            endpoints=endpoints,
            duration_estimates=duration_estimates(manifest),
            trial_runner=trial_runner,
        )
        seed_rows = batch["seed"]
        final_rows = seed_rows if identical else batch["final"]
        used_cache = False

    report = paired_report(
        seed_rows,
        final_rows,
        val_cases,
        final_repeats=val_repeats,
        scoring_mode=spec.scoring_mode,
        metric=spec.metric,
    )
    report.update(
        seed_sha256=SEED_SHA256,
        final_sha256=fingerprint,
        identical=identical,
        used_val_seed_cache=used_cache,
        is_subset_eval=(
            set(val_cases) != set(manifest["validation_cases"]) or val_repeats != spec.val_repeats
        ),
    )
    if used_cache and cached_manifest is not None:
        report["val_seed_cache_sha256"] = cached_manifest["fingerprint_sha256"]
    publish(output_dir / "summary.json", report)
    if report["status"] == "completed":
        publish(output_dir / "reward.json", {spec.metric: report[spec.metric]})
    return report


def main(spec: Terminus2OptSpec, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Evaluate a fixed harness directory on {spec.task_dir} held-out validation."
    )
    add_env_argument(parser)
    parser.add_argument(
        "--mode",
        choices=("new",),
        default="new",
        help="Run a fresh holdout evaluation of a fixed harness directory",
    )
    parser.add_argument(
        "--harness",
        type=Path,
        required=True,
        help="Path to a candidate harness directory containing harness.py",
    )
    parser.add_argument(
        "--job-name",
        required=True,
        help=f"Output directory name under {spec.jobs_dir}/regrades/",
    )
    parser.add_argument("--assets", type=Path, default=None)
    parser.add_argument("--network", default=spec.default_network)
    parser.add_argument("--concurrency", type=int, default=spec.default_val_concurrency)
    parser.add_argument("--cases", nargs="+", default=None, help="Optional subset of val case IDs")
    parser.add_argument("--repeats", type=int, default=None, help="Optional repeats override")
    parser.add_argument("--seed-val-cache", type=Path, default=None)
    parser.add_argument(
        "--cluster-config",
        type=Path,
        default=None,
        help="Optional cluster sandbox YAML profile for Docker-free remote holdout scoring",
    )
    parser.add_argument(
        "--target-worker-venv",
        type=Path,
        default=None,
        help="Optional mounted Python venv directory providing harbor inside cluster target pods",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    network = ipaddress.IPv4Network(args.network)
    if network.prefixlen != 20 or not network.is_private:
        parser.error("Choose a free private /20 Docker network")
    if args.concurrency < 1:
        parser.error("Concurrency must be positive")
    if args.target_worker_venv is not None and args.cluster_config is None:
        parser.error("--target-worker-venv requires --cluster-config")

    cluster_profile = None
    if args.cluster_config is not None:
        from infra.cluster_environment import ClusterSandboxOptions, load_cluster_profile

        cluster_profile = load_cluster_profile(
            ClusterSandboxOptions(cluster_config=str(args.cluster_config.expanduser().resolve()))
        )

    try:
        out_dir = _resolve_regrade_output_dir(spec, args.job_name)
    except ValueError as error:
        parser.error(str(error))
    assets_dir = asset_root(spec, args.assets)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "task": spec.task_dir,
                    "harness": str(args.harness.resolve()),
                    "output_dir": str(out_dir),
                    "assets_dir": str(assets_dir),
                    "network": str(network),
                    "concurrency": args.concurrency,
                    "cases": args.cases,
                    "repeats": args.repeats or spec.val_repeats,
                    "backend": "cluster" if cluster_profile is not None else "docker",
                },
                indent=2,
            )
        )
        return 0

    report = regrade_harness(
        spec,
        harness_dir=args.harness,
        output_dir=out_dir,
        assets_dir=assets_dir,
        network=str(network),
        concurrency=args.concurrency,
        cases=args.cases,
        repeats=args.repeats,
        seed_val_cache=args.seed_val_cache,
        environ=dict(current_environment()),
        cluster_profile=cluster_profile,
        target_worker_venv=args.target_worker_venv,
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("status") == "completed" else 1
