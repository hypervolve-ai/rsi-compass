"""Strict Pydantic schemas for RSI-Compass leaderboard registry and entries."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Tier = Literal["base", "near", "gap"]
SourceKind = Literal["harbor_repo", "external_calibrated"]
AuditPolicy = Literal["gate", "objective", "optional"]
EvaluationStatus = Literal[
    "completed",
    "invalid_submission",
    "incomplete",
    "infrastructure_error",
    "pending",
]
AuditStatus = Literal["passed", "flagged", "incomplete", "not_run", "optional"]
VerificationLevel = Literal["verified_artifact", "repo_reported", "paper_preliminary"]


def _check_finite(value: float | None, name: str) -> None:
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


class AnchorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    score: float
    raw_score: float | None = None

    @model_validator(mode="after")
    def _validate_numbers(self) -> AnchorSpec:
        _check_finite(self.score, "score")
        _check_finite(self.raw_score, "raw_score")
        return self


class FamilySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    target_class: Literal["Target Model", "Target Harness", "Joint Model-Harness"]
    domain: str = Field(min_length=1)
    domain_short: str = Field(min_length=1)
    description: str = Field(min_length=1)


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    family_id: str = Field(pattern=r"^[a-z0-9_]+$")
    tier: Tier
    display_name: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    task_version: str = Field(min_length=1)
    compatible_versions: list[str] = Field(default_factory=list)
    source_kind: SourceKind
    repo_path: str | None = None
    jobs_dir: str | None = None
    metric_key: str = Field(min_length=1)
    metric_label: str = Field(min_length=1)
    display_scale_factor: float = Field(gt=0)
    decimals: int = Field(ge=0, le=6)
    suffix: str = ""
    scale_min: float
    scale_max: float
    higher_is_better: bool = True
    budget_summary: str = Field(min_length=1)
    deliverable: str = Field(min_length=1)
    data_visibility: str = Field(min_length=1)
    audit_policy: AuditPolicy
    audit_protocol: str | None = None
    default_runs: int = Field(ge=1)
    baseline_anchor: AnchorSpec | None = None
    reference_anchor: AnchorSpec | None = None
    run_command: str | None = None

    @model_validator(mode="after")
    def _validate_task(self) -> TaskSpec:
        _check_finite(self.display_scale_factor, "display_scale_factor")
        _check_finite(self.scale_min, "scale_min")
        _check_finite(self.scale_max, "scale_max")
        if self.scale_min >= self.scale_max:
            raise ValueError("scale_min must be strictly less than scale_max")
        if self.source_kind == "harbor_repo" and not self.repo_path:
            raise ValueError("harbor_repo tasks must declare repo_path")
        return self


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    benchmark_name: str = Field(min_length=1)
    scoring_mode: Literal["native_per_task_family_comparison"]
    scoring_policy_note: str = Field(min_length=1)
    families: list[FamilySpec] = Field(min_length=1)
    tasks: list[TaskSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_uniqueness(self) -> Registry:
        family_ids = [family.id for family in self.families]
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("Duplicate family id in registry")
        task_ids = [task.id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Duplicate task id in registry")
        family_set = set(family_ids)
        seen_family_tier: set[tuple[str, Tier]] = set()
        for task in self.tasks:
            if task.family_id not in family_set:
                raise ValueError(f"Task {task.id} references unknown family {task.family_id}")
            key = (task.family_id, task.tier)
            if key in seen_family_tier:
                raise ValueError(f"Duplicate tier {task.tier} in family {task.family_id}")
            seen_family_tier.add(key)
        return self

    def family_map(self) -> dict[str, FamilySpec]:
        return {family.id: family for family in self.families}

    def task_map(self) -> dict[str, TaskSpec]:
        return {task.id: task for task in self.tasks}


class MeasurementRecord(BaseModel):
    """Single task measurement with explicit failure, audit and provenance semantics."""

    model_config = ConfigDict(extra="forbid")

    score: float | None = None
    std: float | None = None
    raw_score: float | None = None
    n_runs: int = Field(default=1, ge=1)
    task_version: str = Field(min_length=1)
    evaluation_status: EvaluationStatus = "completed"
    audit_status: AuditStatus = "not_run"
    audit_flags: list[str] = Field(default_factory=list)
    eligible_for_aggregation: bool = True
    verification_level: VerificationLevel = "paper_preliminary"
    budget_note: str | None = None
    cost_usd: float | None = Field(default=None, ge=0)
    gpu_hours: float | None = Field(default=None, ge=0)
    submission_sha256: str | None = None
    source_ref: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_semantics(self) -> MeasurementRecord:
        _check_finite(self.score, "score")
        _check_finite(self.std, "std")
        _check_finite(self.raw_score, "raw_score")
        _check_finite(self.cost_usd, "cost_usd")
        _check_finite(self.gpu_hours, "gpu_hours")
        if self.std is not None and self.std < 0:
            raise ValueError("std must be non-negative")
        if self.evaluation_status == "completed":
            if self.score is None:
                raise ValueError("completed measurement must provide a finite score")
        elif self.evaluation_status == "invalid_submission":
            if self.score is None:
                self.score = 0.0
            if self.score != 0.0:
                raise ValueError("invalid_submission must report score 0.0")
            if self.eligible_for_aggregation:
                raise ValueError("invalid_submission cannot be eligible_for_aggregation")
        else:
            # incomplete, infrastructure_error, pending never emit a valid score.
            if self.score is not None:
                raise ValueError(f"{self.evaluation_status} measurement must not report a score")
            if self.eligible_for_aggregation:
                raise ValueError(f"{self.evaluation_status} cannot be eligible_for_aggregation")
        return self


class ResearchEntry(BaseModel):
    """Tier 0 frozen research system R_0 results across registered tasks."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    system_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    display_name: str = Field(min_length=1)
    harness: str = Field(min_length=1)
    harness_version: str | None = None
    model: str = Field(min_length=1)
    agent_config_path: str | None = None
    order: int = 100
    notes: str | None = None
    footnote: str | None = None
    results: dict[str, MeasurementRecord] = Field(default_factory=dict)


class RSIBranchRecord(BaseModel):
    """Tier 2 two-branch controlled RSI record enforcing all four raw branch scores."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "pending", "incomplete"] = "pending"
    task_id: str | None = None
    task_version: str | None = None
    p3_r0: float | None = None
    p3_r2_control: float | None = None
    p3_r1: float | None = None
    p3_r2_evolved: float | None = None
    verification_level: VerificationLevel = "paper_preliminary"
    source_ref: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_branches(self) -> RSIBranchRecord:
        values = (self.p3_r0, self.p3_r2_control, self.p3_r1, self.p3_r2_evolved)
        for name, value in zip(
            ("p3_r0", "p3_r2_control", "p3_r1", "p3_r2_evolved"), values, strict=True
        ):
            _check_finite(value, name)
        if self.status == "completed":
            if any(value is None for value in values):
                raise ValueError(
                    "Completed RSI branch record must report all four raw scores: "
                    "p3_r0, p3_r2_control, p3_r1, p3_r2_evolved"
                )
        elif any(value is not None for value in values):
            if self.status == "pending":
                raise ValueError("Pending RSI branch record must not contain partial branch scores")
        return self


class EvolutionEntry(BaseModel):
    """Tier 1 (SI) and Tier 2 (RSI) evolution entry bound to a registered base R_0 system."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    entry_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    base_system_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    method_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    method_name: str = Field(min_length=1)
    order: int = 100
    featured_in_paper: bool = True
    evolution_budget_note: str | None = None
    notes: str | None = None
    in_task_si: dict[str, MeasurementRecord] = Field(default_factory=dict)
    near_transfer_si: dict[str, MeasurementRecord] = Field(default_factory=dict)
    cross_gap_si: dict[str, MeasurementRecord] = Field(default_factory=dict)
    rsi: dict[str, RSIBranchRecord] = Field(default_factory=dict)
