"""Validation, eligibility gating, family-local ranking, SI deltas and RSI DiD computation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from leaderboard.schema import (
    EvolutionEntry,
    MeasurementRecord,
    Registry,
    ResearchEntry,
    TaskSpec,
)

LEADERBOARD_ROOT = Path(__file__).resolve().parent
DEFAULT_REGISTRY = LEADERBOARD_ROOT / "registry.json"
DEFAULT_ENTRIES_DIR = LEADERBOARD_ROOT / "entries"


@dataclass(frozen=True)
class LoadedLeaderboard:
    registry: Registry
    research_entries: list[ResearchEntry]
    evolution_entries: list[EvolutionEntry]


def format_score(value: float | None, task: TaskSpec, std: float | None = None) -> str:
    """Format a task score using the task's native decimals and optional suffix."""
    if value is None:
        return "—"
    base = f"{value:.{task.decimals}f}{task.suffix}"
    if std is not None:
        return f"{value:.{task.decimals}f} ± {std:.{task.decimals}f}{task.suffix}"
    return base


def format_delta(delta: float | None, task: TaskSpec) -> str:
    """Format a signed score gain on the task's native scale."""
    if delta is None:
        return "—"
    return f"{delta:+.{task.decimals}f}{task.suffix}"


def _validate_measurement_against_task(
    measurement: MeasurementRecord,
    task: TaskSpec,
    context: str,
) -> None:
    allowed_versions = {task.task_version, *task.compatible_versions}
    if measurement.task_version not in allowed_versions:
        raise ValueError(
            f"{context}: task_version {measurement.task_version!r} does not match "
            f"registry version {task.task_version!r} (or compatible_versions {task.compatible_versions!r}) "
            f"for {task.id}"
        )
    if measurement.score is not None and not (
        task.scale_min <= measurement.score <= task.scale_max
    ):
        raise ValueError(
            f"{context}: score {measurement.score} outside [{task.scale_min}, {task.scale_max}] "
            f"for {task.id}"
        )
    # Enforce audit eligibility strictly on verified artifacts and repo-reported results.
    # Preliminary paper records explicitly disclose their verification level while preserving
    # any recorded policy flags or non-completed status.
    if measurement.eligible_for_aggregation:
        if measurement.evaluation_status != "completed":
            raise ValueError(
                f"{context}: eligible_for_aggregation requires evaluation_status='completed'"
            )
        if task.audit_policy == "gate":
            if measurement.audit_status in ("flagged", "incomplete"):
                raise ValueError(
                    f"{context}: gate task {task.id} cannot be eligible with "
                    f"audit_status={measurement.audit_status!r}"
                )
            if (
                measurement.verification_level == "verified_artifact"
                and measurement.audit_status != "passed"
            ):
                raise ValueError(
                    f"{context}: verified_artifact on gate task {task.id} requires "
                    f"audit_status='passed' (got {measurement.audit_status!r})"
                )


def load_leaderboard(
    registry_path: Path = DEFAULT_REGISTRY,
    entries_dir: Path = DEFAULT_ENTRIES_DIR,
) -> LoadedLeaderboard:
    """Load and cross-validate registry, Tier 0 research entries and Tier 1/2 evolution entries."""
    registry = Registry.model_validate(json.loads(registry_path.read_text(encoding="utf-8")))
    tasks = registry.task_map()
    families = registry.family_map()

    research_dir = entries_dir / "research"
    evolution_dir = entries_dir / "evolution"
    research_entries: list[ResearchEntry] = []
    seen_systems: set[str] = set()
    if research_dir.is_dir():
        for path in sorted(research_dir.glob("*.json")):
            entry = ResearchEntry.model_validate(json.loads(path.read_text(encoding="utf-8")))
            if entry.system_id in seen_systems:
                raise ValueError(f"Duplicate system_id: {entry.system_id}")
            seen_systems.add(entry.system_id)
            for task_id, record in entry.results.items():
                if task_id not in tasks:
                    raise ValueError(f"{path.name}: unknown task_id {task_id!r}")
                _validate_measurement_against_task(record, tasks[task_id], f"{path.name}:{task_id}")
            research_entries.append(entry)
    research_entries.sort(key=lambda item: (item.order, item.system_id))

    evolution_entries: list[EvolutionEntry] = []
    seen_evo: set[str] = set()
    if evolution_dir.is_dir():
        for path in sorted(evolution_dir.glob("*.json")):
            entry = EvolutionEntry.model_validate(json.loads(path.read_text(encoding="utf-8")))
            if entry.entry_id in seen_evo:
                raise ValueError(f"Duplicate evolution entry_id: {entry.entry_id}")
            seen_evo.add(entry.entry_id)
            if entry.base_system_id not in seen_systems:
                raise ValueError(
                    f"{path.name}: base_system_id {entry.base_system_id!r} not found in research entries"
                )
            for bucket_name, expected_tier, bucket in (
                ("in_task_si", "base", entry.in_task_si),
                ("near_transfer_si", "near", entry.near_transfer_si),
                ("cross_gap_si", "gap", entry.cross_gap_si),
            ):
                for task_id, record in bucket.items():
                    if task_id not in tasks:
                        raise ValueError(f"{path.name}:{bucket_name}: unknown task_id {task_id!r}")
                    task = tasks[task_id]
                    if task.tier != expected_tier:
                        raise ValueError(
                            f"{path.name}:{bucket_name}: task {task_id!r} has tier "
                            f"{task.tier!r}, expected {expected_tier!r}"
                        )
                    _validate_measurement_against_task(
                        record, task, f"{path.name}:{bucket_name}:{task_id}"
                    )
            for scope_id, branch in entry.rsi.items():
                if scope_id != "overall" and scope_id not in families:
                    raise ValueError(
                        f"{path.name}:rsi: unknown family/scope {scope_id!r} "
                        "(expected 'overall' or a registered family_id)"
                    )
                if branch.task_id is not None and branch.task_id not in tasks:
                    raise ValueError(
                        f"{path.name}:rsi:{scope_id}: unknown task_id {branch.task_id!r}"
                    )
            evolution_entries.append(entry)
    evolution_entries.sort(key=lambda item: (item.order, item.base_system_id, item.entry_id))

    return LoadedLeaderboard(
        registry=registry,
        research_entries=research_entries,
        evolution_entries=evolution_entries,
    )


def _rank_key(score: float, higher_is_better: bool) -> float:
    return score if higher_is_better else -score


def _record_payload(record: MeasurementRecord | None, task: TaskSpec) -> dict[str, Any]:
    if record is None:
        return {
            "score": None,
            "std": None,
            "raw_score": None,
            "n_runs": task.default_runs,
            "task_version": task.task_version,
            "evaluation_status": "pending",
            "audit_status": "optional" if task.audit_policy == "optional" else "not_run",
            "audit_flags": [],
            "eligible_for_aggregation": False,
            "verification_level": None,
            "budget_note": None,
            "cost_usd": None,
            "gpu_hours": None,
            "submission_sha256": None,
            "source_ref": None,
            "notes": None,
            "formatted": "—",
            "formatted_mean": "—",
        }
    return {
        **record.model_dump(),
        "formatted": format_score(record.score, task, record.std),
        "formatted_mean": format_score(record.score, task),
    }


def build_snapshot(loaded: LoadedLeaderboard) -> dict[str, Any]:
    """Build the complete, pre-computed view model consumed by Markdown, LaTeX and Web UI."""
    registry = loaded.registry
    base_tasks = [task for task in registry.tasks if task.tier == "base"]
    near_tasks = [task for task in registry.tasks if task.tier == "near"]
    gap_tasks = [task for task in registry.tasks if task.tier == "gap"]
    research_by_id = {entry.system_id: entry for entry in loaded.research_entries}

    # Determine per-task best eligible score and tie-aware native ranks (no cross-family composite).
    task_rankings: dict[str, list[dict[str, Any]]] = {}
    task_best_systems: dict[str, set[str]] = {}
    task_rank_by_sys: dict[str, dict[str, int]] = {}
    for task in registry.tasks:
        eligible_items: list[tuple[str, MeasurementRecord]] = []
        for entry in loaded.research_entries:
            rec = entry.results.get(task.id)
            if rec is not None and rec.eligible_for_aggregation and rec.score is not None:
                eligible_items.append((entry.system_id, rec))
        eligible_items.sort(
            key=lambda pair: (
                -_rank_key(pair[1].score or 0.0, task.higher_is_better),
                pair[0],
            )
        )
        ranking: list[dict[str, Any]] = []
        best_val: float | None = None
        prev_val: float | None = None
        comp_rank = 0
        best_ids: set[str] = set()
        ranks_map: dict[str, int] = {}
        for idx, (system_id, rec) in enumerate(eligible_items, start=1):
            assert rec.score is not None
            if best_val is None:
                best_val = rec.score
            if prev_val is None or abs(rec.score - prev_val) > 1e-9:
                comp_rank = idx
                prev_val = rec.score
            if abs(rec.score - best_val) <= 1e-9:
                best_ids.add(system_id)
            ranks_map[system_id] = comp_rank
            ranking.append(
                {
                    "rank": comp_rank,
                    "system_id": system_id,
                    "display_name": research_by_id[system_id].display_name,
                    "harness": research_by_id[system_id].harness,
                    "score": rec.score,
                    "std": rec.std,
                    "formatted": format_score(rec.score, task, rec.std),
                    "formatted_mean": format_score(rec.score, task),
                    "verification_level": rec.verification_level,
                }
            )
        task_rankings[task.id] = ranking
        task_best_systems[task.id] = best_ids
        task_rank_by_sys[task.id] = ranks_map

    research_systems: list[dict[str, Any]] = []
    for entry in loaded.research_entries:
        cells: dict[str, dict[str, Any]] = {}
        completed_base = 0
        completed_near = 0
        completed_gap = 0
        completed_total = 0
        first_places = 0
        for task in registry.tasks:
            rec = entry.results.get(task.id)
            payload = _record_payload(rec, task)
            is_best = entry.system_id in task_best_systems[task.id]
            task_rank = task_rank_by_sys[task.id].get(entry.system_id)
            payload["is_best"] = is_best
            payload["rank"] = task_rank
            if is_best:
                first_places += 1
            if rec is not None and rec.eligible_for_aggregation and rec.score is not None:
                completed_total += 1
                if task.tier == "base":
                    completed_base += 1
                elif task.tier == "near":
                    completed_near += 1
                else:
                    completed_gap += 1
            cells[task.id] = payload
        is_full_cov = completed_total == len(registry.tasks) and len(registry.tasks) > 0
        research_systems.append(
            {
                "system_id": entry.system_id,
                "display_name": entry.display_name,
                "harness": entry.harness,
                "harness_version": entry.harness_version,
                "model": entry.model,
                "agent_config_path": entry.agent_config_path,
                "order": entry.order,
                "notes": entry.notes,
                "footnote": entry.footnote,
                "coverage": {
                    "completed": completed_total,
                    "total": len(registry.tasks),
                    "base_completed": completed_base,
                    "base_total": len(base_tasks),
                    "near_completed": completed_near,
                    "near_total": len(near_tasks),
                    "gap_completed": completed_gap,
                    "gap_total": len(gap_tasks),
                },
                "is_full_coverage": is_full_cov,
                "first_places": first_places,
                "results": cells,
            }
        )

    # Family-level summaries for intra-family comparison cards.
    family_summaries: list[dict[str, Any]] = []
    for family in registry.families:
        family_tasks = [task for task in registry.tasks if task.family_id == family.id]
        family_summaries.append(
            {
                **family.model_dump(),
                "tasks": [
                    {
                        **task.model_dump(),
                        "rankings": task_rankings[task.id],
                    }
                    for task in family_tasks
                ],
            }
        )

    # Tier 1 (SI) and Tier 2 (RSI) records with automatic delta and DiD calculations.
    evolution_records: list[dict[str, Any]] = []
    for evo in loaded.evolution_entries:
        base_entry = research_by_id[evo.base_system_id]

        def _build_si_bucket(
            bucket: dict[str, MeasurementRecord], tier_tasks: list[TaskSpec]
        ) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for task in tier_tasks:
                rec = bucket.get(task.id)
                base_rec = base_entry.results.get(task.id)
                payload = _record_payload(rec, task)
                base_score = (
                    base_rec.score
                    if base_rec is not None and base_rec.eligible_for_aggregation
                    else None
                )
                delta = (
                    rec.score - base_score
                    if (
                        rec is not None
                        and rec.eligible_for_aggregation
                        and rec.score is not None
                        and base_score is not None
                    )
                    else None
                )
                payload["base_r0_score"] = base_score
                payload["base_r0_formatted"] = format_score(
                    base_score, task, base_rec.std if base_rec else None
                )
                payload["delta"] = round(delta, 6) if delta is not None else None
                payload["delta_formatted"] = format_delta(delta, task)
                payload["is_best"] = False
                result[task.id] = payload
            return result

        in_task_cells = _build_si_bucket(evo.in_task_si, base_tasks)
        near_cells = _build_si_bucket(evo.near_transfer_si, near_tasks)
        gap_cells = _build_si_bucket(evo.cross_gap_si, gap_tasks)

        rsi_rows: dict[str, dict[str, Any]] = {}
        for scope_id, branch in evo.rsi.items():
            if branch.status == "completed":
                assert branch.p3_r0 is not None
                assert branch.p3_r2_control is not None
                assert branch.p3_r1 is not None
                assert branch.p3_r2_evolved is not None
                delta_0 = round(branch.p3_r2_control - branch.p3_r0, 6)
                delta_1 = round(branch.p3_r2_evolved - branch.p3_r1, 6)
                delta_rsi = round(delta_1 - delta_0, 6)
                monotonic = branch.p3_r2_evolved > branch.p3_r1 > branch.p3_r0
            else:
                delta_0 = delta_1 = delta_rsi = None
                monotonic = None
            rsi_rows[scope_id] = {
                **branch.model_dump(),
                "delta_0": delta_0,
                "delta_1": delta_1,
                "delta_rsi": delta_rsi,
                "monotonic_progression": monotonic,
            }

        evolution_records.append(
            {
                "entry_id": evo.entry_id,
                "base_system_id": evo.base_system_id,
                "base_system_name": base_entry.display_name,
                "base_harness": base_entry.harness,
                "base_model": base_entry.model,
                "method_id": evo.method_id,
                "method_name": evo.method_name,
                "order": evo.order,
                "featured_in_paper": evo.featured_in_paper,
                "evolution_budget_note": evo.evolution_budget_note,
                "notes": evo.notes,
                "in_task_si": in_task_cells,
                "near_transfer_si": near_cells,
                "cross_gap_si": gap_cells,
                "rsi": rsi_rows,
            }
        )

    # Mark best eligible evolved score per (base_system_id, bucket, task_id) when improving over R0.
    evos_by_base: dict[str, list[dict[str, Any]]] = {}
    for evo_rec in evolution_records:
        evos_by_base.setdefault(evo_rec["base_system_id"], []).append(evo_rec)
    for group in evos_by_base.values():
        for bucket_key, tier_tasks in (
            ("in_task_si", base_tasks),
            ("near_transfer_si", near_tasks),
            ("cross_gap_si", gap_tasks),
        ):
            for task in tier_tasks:
                candidates: list[dict[str, Any]] = []
                for evo_rec in group:
                    cell = evo_rec[bucket_key][task.id]
                    if not cell["eligible_for_aggregation"] or cell["score"] is None:
                        continue
                    base_score = cell["base_r0_score"]
                    if base_score is not None and _rank_key(
                        cell["score"], task.higher_is_better
                    ) <= _rank_key(base_score, task.higher_is_better):
                        continue
                    candidates.append(cell)
                if not candidates:
                    continue
                best_key = max(_rank_key(c["score"], task.higher_is_better) for c in candidates)
                for cell in candidates:
                    if abs(_rank_key(cell["score"], task.higher_is_better) - best_key) <= 1e-9:
                        cell["is_best"] = True

    return {
        "schema_version": registry.schema_version,
        "benchmark_name": registry.benchmark_name,
        "scoring_mode": registry.scoring_mode,
        "scoring_policy_note": registry.scoring_policy_note,
        "stats": {
            "family_count": len(registry.families),
            "task_count": len(registry.tasks),
            "harbor_task_count": sum(t.source_kind == "harbor_repo" for t in registry.tasks),
            "research_system_count": len(research_systems),
            "evolution_entry_count": len(evolution_records),
            "evolution_method_count": len({evo.method_id for evo in loaded.evolution_entries}),
        },
        "families": [family.model_dump() for family in registry.families],
        "tasks": [task.model_dump() for task in registry.tasks],
        "family_summaries": family_summaries,
        "research_systems": research_systems,
        "evolution_entries": evolution_records,
    }
