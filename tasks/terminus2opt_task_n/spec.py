"""Task specification for hypervolve/terminus2opt-task-n (BiomniBench-DA)."""

from __future__ import annotations

from pathlib import Path

from tasks.terminus2opt_common.spec import DA_ALLOWED_DOMAINS, Terminus2OptSpec

ROOT = Path(__file__).resolve().parent

SPEC = Terminus2OptSpec(
    root=ROOT,
    task_id="hypervolve/terminus2opt-task-n",
    version="0.1.0",
    benchmark="BiomniBench-DA",
    source_benchmark="BiomniBench-DA",
    scoring_mode="continuous_rubric",
    metric="paired_score_gain",
    target_model="glm-5.3-flash",
    target_reasoning_effort="max",
    judge_model="gpt-6.1-sol",
    judge_reasoning_effort="high",
    dev_cases=14,
    val_cases=18,
    dev_repeats=2,
    val_repeats=3,
    dev_rollout_budget=192,
    default_research_hours=8,
    verifier_seconds=28800,
    target_seconds=3600,
    target_turns=200,
    allowed_domains=DA_ALLOWED_DOMAINS,
    smoke_cases=("da-12-2", "da-25-1", "da-4-6", "da-6-2"),
    asset_env_var="TERMINUS2OPT_TASK_N_ASSETS",
    shared_tree_relpath="tasks/Terminus2OPT/biomnibench_da_n1",
    default_network="10.249.0.0/20",
    default_dev_concurrency=14,
    default_val_concurrency=18,
    target_image_tag="hypervolve-terminus2opt-task-n-target:v1",
    target_workdir="/app",
    answer_container_path="/app/answer.txt",
    trace_container_path="/app/trace.md",
    owner_label="io.hypervolve.terminus2opt_task_n.evaluation",
    case_id_pattern=r"(?<![A-Za-z0-9_])da-\d+-\d+(?![A-Za-z0-9_])",
    forbidden_terms_pattern=(
        r"\b(?:rubric\.txt|llm_judge|gpt-6\.1-sol|bypass[_ -]?content[_ -]?filter)\b"
    ),
    upstream_dataset="phylobio/BiomniBench-DA",
    upstream_revision="main",
    upstream_gated=False,
)
