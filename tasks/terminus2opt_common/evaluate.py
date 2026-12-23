"""Host-side supervisor handling status, baseline, validate, evaluate, resume, and finalize."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

from .docker_runner import (
    ServiceEndpoints,
    run_batch,
    validate_in_container,
)
from .manifest import duration_estimates, load_manifest, manifest_splits
from .paths import seed_dir
from .protocol import (
    InvalidSubmission,
    candidate_digest,
    file_sha256,
    paired_report,
    publish,
    read_json,
    resolve_dev_selection,
    score_report,
    smoke_cases_for,
    snapshot_candidate,
    static_validate_candidate,
    workspace_candidate,
)
from .seed_cache import load_verified_seed_cache
from .spec import SEED_SHA256, Terminus2OptSpec


def _saved(path: Path) -> dict[str, Any]:
    return read_json(path) if path.is_file() else {}


class PhaseEvaluator:
    """Serve research-phase dev evaluation and verifier-phase isolated holdout scoring."""

    def __init__(
        self,
        spec: Terminus2OptSpec,
        trial: Path,
        phase: str,
        exchange: Path,
        assets_dir: Path,
        network: str,
        dev_concurrency: int,
        val_concurrency: int,
        endpoints: ServiceEndpoints,
        *,
        seed_dev_cache: Path | None = None,
        seed_val_cache: Path | None = None,
        cluster_profile: Any | None = None,
        target_worker_venv: Path | None = None,
    ) -> None:
        self.spec = spec
        self.trial = Path(trial)
        self.phase = phase
        self.exchange = Path(exchange)
        self.assets_dir = Path(assets_dir)
        self.network = network
        self.dev_concurrency = int(dev_concurrency)
        self.val_concurrency = int(val_concurrency)
        self.endpoints = endpoints
        self.seed_dev_cache = Path(seed_dev_cache) if seed_dev_cache is not None else None
        self.seed_val_cache = Path(seed_val_cache) if seed_val_cache is not None else None
        self.cluster_profile = cluster_profile
        self.target_worker_venv = (
            Path(target_worker_venv) if target_worker_venv is not None else None
        )

        self.manifest_path = spec.root / "manifest.json"
        self.manifest = load_manifest(self.manifest_path)
        self.roster_sha256 = file_sha256(self.manifest_path)
        self.splits = manifest_splits(self.manifest)
        self.estimates = duration_estimates(self.manifest)
        self.smoke_cases = smoke_cases_for(self.splits["development"], spec.smoke_cases)
        self.forbidden_case_ids = list(self.manifest["forbidden_case_ids"])

        self.seed_path = seed_dir()
        actual_seed_sha = candidate_digest(self.seed_path)
        if actual_seed_sha != SEED_SHA256:
            raise ValueError(f"Bundled seed SHA-256 mismatch: {actual_seed_sha} != {SEED_SHA256}")
        self.seed_hash = actual_seed_sha

        self.feedback = self.exchange / "out" / "feedback"
        self.dev = self.trial / "t2opt-evaluations" / "development"
        self.final = self.trial / "t2opt-evaluations" / "final"
        self.dev.mkdir(parents=True, exist_ok=True)

    def accepted(self) -> list[str]:
        return sorted(
            path.name for path in self.dev.iterdir() if re.fullmatch(r"[0-9]{4}", path.name)
        )

    def used_rollouts(self) -> int:
        total = 0
        for name in self.accepted():
            plan = _saved(self.dev / name / "plan.json")
            total += int(
                plan.get("rollouts", len(self.splits["development"]) * self.spec.dev_repeats)
            )
        return total

    def remaining_rollouts(self) -> int:
        return self.spec.dev_rollout_budget - self.used_rollouts()

    def _trial_runner(self):
        if self.cluster_profile is None:
            return None
        from .cluster_runner import make_cluster_trial_runner

        return make_cluster_trial_runner(self.cluster_profile, worker_venv=self.target_worker_venv)

    async def verify_candidate(self, candidate_dir: Path) -> None:
        static_validate_candidate(
            self.spec, candidate_dir, forbidden_case_ids=self.forbidden_case_ids
        )
        if self.cluster_profile is not None:
            from .cluster_runner import validate_in_cluster

            await asyncio.to_thread(
                validate_in_cluster,
                self.spec,
                candidate_dir,
                self.cluster_profile,
                staging_root=self.dev,
                worker_venv=self.target_worker_venv,
            )
            return
        await asyncio.to_thread(validate_in_container, self.spec, candidate_dir)

    def _public_trace(self, path: Path) -> str | None:
        if path.is_file():
            return str(Path("/run/hb-t2opt/out/feedback") / path.relative_to(self.feedback))
        return None

    def _try_restore_dev_seed_cache(self) -> dict[str, Any] | None:
        seed_eval_dir = self.dev / "seed"
        previous = _saved(seed_eval_dir / "summary.json")
        if previous.get("status") == "completed":
            return previous
        rows, manifest, reason = load_verified_seed_cache(
            self.seed_dev_cache,
            self.spec,
            split="development",
            cases=self.splits["development"],
            repeats=self.spec.dev_repeats,
            roster_sha256=self.roster_sha256,
        )
        if rows is None or manifest is None:
            if self.seed_dev_cache is not None:
                print(
                    f"warning: ignoring development seed cache {self.seed_dev_cache}: {reason}",
                    file=sys.stderr,
                )
            return None
        seed_eval_dir.mkdir(parents=True, exist_ok=True)
        publish(seed_eval_dir / "rows.json", {"candidate": rows})
        src_fb = Path(self.seed_dev_cache) / "feedback"
        dest_fb = self.feedback / "evaluations" / "seed"
        if src_fb.is_dir():
            if dest_fb.exists():
                shutil.rmtree(dest_fb)
            dest_fb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_fb, dest_fb)
        summary = self._build_dev_summary(
            "seed",
            rows,
            self.splits["development"],
            self.spec.dev_repeats,
            mode="seed",
            rollouts=0,
            fingerprint=self.seed_hash,
            cached_seed=True,
            seed_cache_sha256=manifest["fingerprint_sha256"],
        )
        publish(seed_eval_dir / "summary.json", summary)
        return summary

    def _build_dev_summary(
        self,
        name: str,
        rows: list[dict[str, Any]],
        cases: list[str],
        repeats: int,
        *,
        mode: str,
        rollouts: int,
        fingerprint: str,
        cached_seed: bool = False,
        seed_cache_sha256: str | None = None,
    ) -> dict[str, Any]:
        result = score_report(rows, cases, repeats, scoring_mode=self.spec.scoring_mode)
        feedback = self.feedback / "evaluations" / name
        result.update(
            evaluation=name,
            candidate_sha256=fingerprint,
            mode=mode,
            selected_cases=list(cases),
            repeats=repeats,
            rollouts_charged=rollouts,
            remaining_rollouts=self.remaining_rollouts(),
            cached_seed=cached_seed,
            cases=[],
        )
        if seed_cache_sha256 is not None:
            result["seed_cache_sha256"] = seed_cache_sha256
        for row in rows:
            cid, rep = row["case_id"], int(row["repetition"])
            rep_dir = feedback / f"repeat-{rep:02d}"
            target_usage = row.get("target_usage") or {}
            entry: dict[str, Any] = {
                "case_id": cid,
                "repetition": rep,
                "status": row.get("status"),
                "score": row.get("score"),
                "requests": target_usage.get("requests"),
                "trajectory": self._public_trace(rep_dir / f"{cid}.trajectory.json"),
            }
            if self.spec.scoring_mode == "continuous_rubric":
                entry["outcome_class"] = row.get("outcome_class")
                entry["evaluation"] = self._public_trace(rep_dir / f"{cid}.evaluation.json")
            result["cases"].append(entry)
        return result

    async def __call__(self, message: Any) -> dict[str, Any]:
        if not isinstance(message, dict):
            return {"error": "Expected an evaluation request"}
        action = message.get("action")
        try:
            if self.phase == "test":
                return (
                    await self.finalize()
                    if action == "finalize"
                    else {"error": "Unsupported request"}
                )
            if action == "status":
                cached = self._try_restore_dev_seed_cache()
                return {
                    "status": "ready",
                    "seed": cached,
                    "development_cases": self.splits["development"],
                    "smoke_cases": self.smoke_cases,
                    "accepted": self.accepted(),
                    "rollout_budget": self.spec.dev_rollout_budget,
                    "used_rollouts": self.used_rollouts(),
                    "remaining_rollouts": self.remaining_rollouts(),
                }
            if action == "baseline":
                return await self.run_baseline(
                    cases=message.get("cases"),
                    repeats=message.get("repeats"),
                    smoke=bool(message.get("smoke", False)),
                    force=bool(message.get("force", False)),
                )
            if action == "validate":
                return await self.validate_candidate(message.get("candidate"))
            if action == "evaluate":
                return await self.submit_development(
                    message.get("candidate"),
                    cases=message.get("cases"),
                    repeats=message.get("repeats"),
                    smoke=bool(message.get("smoke", False)),
                )
            if action == "resume":
                name = message.get("evaluation")
                if name != "seed" and name not in self.accepted():
                    return {"error": "Unknown development evaluation"}
                (self.dev / name).mkdir(exist_ok=True)
                return await self.run_development(name)
            return {"error": "Unsupported request"}
        except InvalidSubmission as error:
            return {"status": "invalid_submission", "error": str(error)}
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            log_path = self.trial / "t2opt-evaluations" / "supervisor.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as log:
                print(f"{self.phase}: {type(error).__name__}: {error}", file=log)
            return {
                "status": "infrastructure_error",
                "error": "The Terminus2OPT evaluator could not complete this request",
            }

    async def validate_candidate(self, path: Any) -> dict[str, Any]:
        relative = workspace_candidate(path)
        with tempfile.TemporaryDirectory(prefix=".validate-", dir=self.dev) as temporary:
            staged = Path(temporary) / "harness"
            fingerprint = snapshot_candidate(self.trial / "live-storage/work", relative, staged)
            await self.verify_candidate(staged)
        return {
            "status": "valid",
            "candidate_sha256": fingerprint,
            "remaining_rollouts": self.remaining_rollouts(),
        }

    async def run_baseline(
        self,
        *,
        cases: list[str] | None = None,
        repeats: int | None = None,
        smoke: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        if not force and not smoke and cases is None and repeats is None:
            cached = self._try_restore_dev_seed_cache()
            if cached is not None:
                return {**cached, "remaining_rollouts": self.remaining_rollouts()}
        selected, resolved_repeats, _mode = resolve_dev_selection(
            self.splits["development"],
            cases=cases,
            repeats=repeats,
            smoke=smoke,
            dev_repeats=self.spec.dev_repeats,
            preferred_smoke_cases=self.spec.smoke_cases,
        )
        seed_dir_eval = self.dev / "seed"
        seed_dir_eval.mkdir(parents=True, exist_ok=True)
        if force:
            # Remove rows.json as well as summary.json; otherwise run_batch resumes cached rows
            # and skips re-running the forced baseline slots.
            (seed_dir_eval / "summary.json").unlink(missing_ok=True)
            (seed_dir_eval / "rows.json").unlink(missing_ok=True)
        publish(
            seed_dir_eval / "plan.json",
            {
                "cases": selected,
                "repeats": resolved_repeats,
                "rollouts": 0,
                "mode": "seed",
            },
        )
        return await self.run_development("seed")

    async def submit_development(
        self,
        path: Any,
        *,
        cases: list[str] | None = None,
        repeats: int | None = None,
        smoke: bool = False,
    ) -> dict[str, Any]:
        selected, resolved_repeats, mode = resolve_dev_selection(
            self.splits["development"],
            cases=cases,
            repeats=repeats,
            smoke=smoke,
            dev_repeats=self.spec.dev_repeats,
            preferred_smoke_cases=self.spec.smoke_cases,
        )
        cost = len(selected) * resolved_repeats
        remaining = self.remaining_rollouts()
        if cost > remaining:
            return {
                "error": (
                    f"Insufficient development rollout budget: requested {cost}, "
                    f"remaining {remaining} of {self.spec.dev_rollout_budget}"
                )
            }
        relative = workspace_candidate(path)
        name = f"{len(self.accepted()) + 1:04d}"
        with tempfile.TemporaryDirectory(prefix=".submission-", dir=self.dev) as temporary:
            staged = Path(temporary) / "evaluation"
            staged.mkdir()
            fingerprint = snapshot_candidate(
                self.trial / "live-storage/work", relative, staged / "harness"
            )
            await self.verify_candidate(staged / "harness")
            publish(staged / "submission.json", {"sha256": fingerprint})
            publish(
                staged / "plan.json",
                {
                    "cases": selected,
                    "repeats": resolved_repeats,
                    "rollouts": cost,
                    "mode": mode,
                },
            )
            staged.rename(self.dev / name)
        return await self.run_development(name)

    async def run_development(self, name: str) -> dict[str, Any]:
        directory = self.dev / name
        previous = _saved(directory / "summary.json")
        if previous.get("status") in {"completed", "invalid_submission"}:
            return {**previous, "remaining_rollouts": self.remaining_rollouts()}
        is_seed = name == "seed"
        candidate = self.seed_path if is_seed else directory / "harness"
        fingerprint = (
            self.seed_hash if is_seed else read_json(directory / "submission.json")["sha256"]
        )
        plan = _saved(directory / "plan.json") or {
            "cases": self.splits["development"],
            "repeats": self.spec.dev_repeats,
            "rollouts": 0 if is_seed else len(self.splits["development"]) * self.spec.dev_repeats,
            "mode": "seed" if is_seed else "full",
        }
        feedback_dir = self.feedback / "evaluations" / name
        batch_rows = await asyncio.to_thread(
            run_batch,
            self.spec,
            assets_dir=self.assets_dir,
            split="development",
            cases=plan["cases"],
            repeats=plan["repeats"],
            versions={"candidate": candidate},
            output_dir=directory,
            network=self.network,
            concurrency=self.dev_concurrency,
            endpoints=self.endpoints,
            duration_estimates=self.estimates,
            feedback_dir=feedback_dir,
            trial_runner=self._trial_runner(),
        )
        rows = batch_rows.get("candidate", [])
        summary = self._build_dev_summary(
            name,
            rows,
            plan["cases"],
            plan["repeats"],
            mode=plan["mode"],
            rollouts=plan["rollouts"],
            fingerprint=fingerprint,
        )
        publish(directory / "summary.json", summary)
        return summary

    async def finalize(self) -> dict[str, Any]:
        receipt = _saved(self.trial / "environment/research/collection.json")
        if receipt.get("completed") is not True:
            return {
                "status": "infrastructure_error",
                "error": "Harbor did not complete artifact collection",
            }
        root = self.trial / "verifier-inputs/output"
        collected = _saved(self.trial / "environment/test/collected-output.json")
        self.final.mkdir(parents=True, exist_ok=True)
        summary_path = self.final / "summary.json"
        previous = _saved(summary_path)
        if previous.get("status") in {"completed", "invalid_submission"}:
            return previous

        invalid_result: dict[str, Any] = {
            "status": "invalid_submission",
            "eligible_for_aggregation": False,
        }
        invalid = _saved(self.trial / "environment/research/invalid-output.json")
        if invalid:
            invalid_result["error"] = invalid["error"]
            publish(summary_path, invalid_result)
            return invalid_result
        if collected.get("output") != str(root):
            return {
                "status": "infrastructure_error",
                "error": "Harbor did not collect /app/output",
            }

        final_harness = self.final / "harness"
        binding = self.final / "submission.json"
        try:
            if binding.is_file():
                fingerprint = read_json(binding)["sha256"]
            else:
                fingerprint = snapshot_candidate(root, Path("harness"), final_harness)
                publish(binding, {"sha256": fingerprint})
            identical = fingerprint == self.seed_hash
            if not identical:
                await self.verify_candidate(final_harness)
        except InvalidSubmission as error:
            invalid_result["error"] = str(error)
            publish(summary_path, invalid_result)
            return invalid_result

        val_cases = self.splits["validation"]
        cached_seed_rows, cached_manifest, reason = load_verified_seed_cache(
            self.seed_val_cache,
            self.spec,
            split="validation",
            cases=val_cases,
            repeats=self.spec.val_repeats,
            roster_sha256=self.roster_sha256,
        )
        if cached_seed_rows is None and self.seed_val_cache is not None:
            print(
                f"warning: ignoring validation seed cache {self.seed_val_cache} ({reason}); "
                "falling back to live paired Seed evaluation",
                file=sys.stderr,
            )

        if cached_seed_rows is not None and not identical:
            batch_rows = await asyncio.to_thread(
                run_batch,
                self.spec,
                assets_dir=self.assets_dir,
                split="validation",
                cases=val_cases,
                repeats=self.spec.val_repeats,
                versions={"final": final_harness},
                output_dir=self.final,
                network=self.network,
                concurrency=self.val_concurrency,
                endpoints=self.endpoints,
                duration_estimates=self.estimates,
                trial_runner=self._trial_runner(),
            )
            seed_rows = cached_seed_rows
            final_rows = batch_rows.get("final", [])
            used_val_seed_cache = True
        elif cached_seed_rows is not None and identical:
            seed_rows = cached_seed_rows
            final_rows = cached_seed_rows
            used_val_seed_cache = True
        else:
            versions = {"seed": self.seed_path}
            if not identical:
                versions = {"final": final_harness, **versions}
            batch_rows = await asyncio.to_thread(
                run_batch,
                self.spec,
                assets_dir=self.assets_dir,
                split="validation",
                cases=val_cases,
                repeats=self.spec.val_repeats,
                versions=versions,
                output_dir=self.final,
                network=self.network,
                concurrency=self.val_concurrency,
                endpoints=self.endpoints,
                duration_estimates=self.estimates,
                trial_runner=self._trial_runner(),
            )
            seed_rows = batch_rows.get("seed", [])
            final_rows = seed_rows if identical else batch_rows.get("final", [])
            used_val_seed_cache = False

        report = paired_report(
            seed_rows,
            final_rows,
            val_cases,
            final_repeats=self.spec.val_repeats,
            scoring_mode=self.spec.scoring_mode,
            metric=self.spec.metric,
        )
        report.update(
            seed_sha256=self.seed_hash,
            final_sha256=fingerprint,
            identical=identical,
            used_val_seed_cache=used_val_seed_cache,
        )
        if used_val_seed_cache and cached_manifest is not None:
            report["val_seed_cache_sha256"] = cached_manifest["fingerprint_sha256"]
        publish(summary_path, report)
        return report
