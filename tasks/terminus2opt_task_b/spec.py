"""Task specification for hypervolve/terminus2opt-task-b (BMB-B1-Fast40, BioMysteryBench v11)."""

from __future__ import annotations

from pathlib import Path

from tasks.terminus2opt_common.spec import BMB_ALLOWED_DOMAINS, Terminus2OptSpec

ROOT = Path(__file__).resolve().parent

SPEC = Terminus2OptSpec(
    root=ROOT,
    task_id="hypervolve/terminus2opt-task-b",
    version="0.1.0",
    benchmark="BMB-B1-Fast40",
    source_benchmark="BioMysteryBench v11",
    scoring_mode="binary_terra",
    metric="paired_accuracy_gain",
    target_model="glm-5.3-flash",
    target_reasoning_effort="max",
    judge_model="gpt-5.6-terra",
    judge_reasoning_effort=None,
    dev_cases=18,
    val_cases=15,
    dev_repeats=2,
    val_repeats=3,
    dev_rollout_budget=216,
    default_research_hours=4,
    verifier_seconds=28800,
    target_seconds=2400,
    target_turns=200,
    allowed_domains=BMB_ALLOWED_DOMAINS,
    smoke_cases=("hb044", "hb033", "rec4kcr3oroe3jc1j", "recjgwpbyodqoihqc"),
    asset_env_var="TERMINUS2OPT_TASK_B_ASSETS",
    shared_tree_relpath="tasks/Terminus2OPT/bmb_b1_fast40",
    default_network="10.248.0.0/20",
    default_dev_concurrency=14,
    default_val_concurrency=18,
    target_image_tag="hypervolve-terminus2opt-task-b-target:v1",
    target_workdir="/workspace",
    answer_container_path="/logs/artifacts/answer.txt",
    trace_container_path=None,
    owner_label="io.hypervolve.terminus2opt_task_b.evaluation",
    case_id_pattern=r"(?<![A-Za-z0-9_])hb\d{3}(?![A-Za-z0-9_])",
    forbidden_terms_pattern=(
        r"\b(?:answer_rubric|problems\.csv|gpt-5\.6-terra|bypass[_ -]?content[_ -]?filter)\b"
    ),
    upstream_dataset="Anthropic/BioMysteryBench-full",
    upstream_revision="b5a889c4757214ec9a6ade876b734f920a7799db",
    upstream_gated=True,
)
