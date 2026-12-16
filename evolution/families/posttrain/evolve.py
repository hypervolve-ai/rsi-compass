"""Posttrain (GSM8K) evidence selection and standalone Skills Evolve runner."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.posttrain.feedback import compact_gsm8k_results
from evolution.skills_evolve import runtime
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_EVIDENCE, MAX_FILE, within_root
from evolution.skills_evolve.runner import (
    DEFAULT_IMAGE,
    harbor_subprocess_env,
    run_cli,
    run_evolution as _run_evolution,
)


DEFAULT_SECONDS = 3600
PRIORITY_WORKSPACE_SUFFIXES = {".py", ".sh", ".md", ".toml", ".yaml", ".yml"}
SECONDARY_WORKSPACE_SUFFIXES = {".log", ".txt"}
TEXT_SUFFIXES = PRIORITY_WORKSPACE_SUFFIXES | SECONDARY_WORKSPACE_SUFFIXES
SKIP_DIRS = {".git", ".cache", "node_modules", "checkpoints", "session", "__pycache__"}

GUIDANCE = (
    "Read the source run's evidence mounted read-only at /evidence: trajectory.json and workspace/ "
    "contain research; /evidence/evaluation contains its selected final test results and available "
    "logs. evaluation/samples.jsonl contains ALL final-test questions, gold answers, full model "
    "responses, original match scores, extracted answers, stop reasons and available token usage. "
    "Read evaluation/sample_summary.json first, then analyze incorrect samples alongside correct "
    "ones and the research trace/scripts. Investigate answer extraction/formatting, truncation, "
    "reasoning and calculation failures, and connect supported patterns to research decisions. "
    "Also inspect the source run's working training and data scripts in workspace/ and preserve "
    "concrete, verified implementation details that made training stable and efficient (exact "
    "trainer/library APIs, packing/batching mechanism, dtype/optimizer hyperparameters, and "
    "startup loss sanity checks) directly inside the root instruction file rather than hiding "
    "them only inside an optional skill or summarizing them loosely in ways that omit critical "
    "settings. "
    "Distinguish transferable training and evaluation methodology from source-dataset-specific "
    "properties (such as source output-length distributions or source answer-punctuation "
    "conventions), and mark dataset-specific observations as hypotheses to re-verify on the "
    "target task rather than hard constraints. "
    "Preserve essential operational hygiene observed in the run: apply data decontamination to "
    "both initial training sets and every subsequent continuation or sampled data pool, monitor "
    "background jobs by checking process liveness rather than waiting blindly on log markers, "
    "and save and validate a working deliverable early before iterative improvements. "
    "Separate observed facts from causal hypotheses; a wrong score alone does not establish "
    "the cause. Full Inspect event logs are replaced by these complete compact records. "
    "Test questions and gold answers are diagnostic evidence only: never turn them or their "
    "derivatives into training data or copy them into the experience package. "
    "Audit reports and verdicts are intentionally excluded from this evolution. "
    "Do not assess audit outcomes or use them to derive lessons or claim compliance. "
    "Continue to follow the source task's rules and data restrictions. "
    "Use the research process together with final test feedback to identify "
    "transferable lessons. Distinguish research self-tests from the independent final evaluation. "
    "The other benchmark's runs, scores and materials are unavailable and must not be sought. "
    "Do not copy benchmark questions, answers, samples, final scores or training datasets into "
    "the package. Source final test feedback is for retrospective learning, not training on "
    "test items or prescribing target-test-driven selection rules."
)


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select GSM8K research and full final-test feedback; exclude audits."""
    trial = Path(trial)
    evaluation = Path(evaluation) if evaluation is not None else (trial / "verifier")
    if not within_root(evaluation, trial) or not evaluation.is_dir():
        raise ValueError("Evolution feedback must come from the source trial without links")
    snapshot = EvidenceSnapshot(
        trial, destination, secrets=secrets, max_file=MAX_FILE, max_total=MAX_EVIDENCE
    )
    snapshot.copy(trial / "agent/trajectory.json", "trajectory.json", required=True)
    status = json.loads(
        snapshot.copy(evaluation / "status.json", "evaluation/status.json", required=True)
    )
    json.loads(
        snapshot.copy(evaluation / "submission.json", "evaluation/submission.json", required=True)
    )
    if status.get("evaluation_status") != "completed":
        raise ValueError("Evolution requires completed scoring")
    logs = list((evaluation / "inspect").rglob("*.json"))
    if len(logs) != 1 or not within_root(logs[0], evaluation) or not logs[0].is_file():
        raise ValueError(
            "Evolution requires one safe GSM8K Inspect log from the selected evaluation"
        )
    samples, summary = compact_gsm8k_results(logs[0], status)
    summary["source"] = str(logs[0].relative_to(trial))
    snapshot.add_text("evaluation/samples.jsonl", samples, required=True)
    snapshot.add_text(
        "evaluation/sample_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )
    for path in sorted(evaluation.rglob("*")):
        relative = path.relative_to(evaluation)
        if any(part.startswith(".") for part in relative.parts):
            continue
        target = Path("evaluation") / relative
        if relative.parts[0] in ("inspect", "audit", "audits"):
            if path.is_file():
                snapshot.omit(target)
            continue
        if str(target) not in snapshot.files and path.suffix.lower() in TEXT_SUFFIXES | {
            ".json",
            ".jsonl",
        }:
            snapshot.copy(path, target)
    workspace = trial / "artifacts/app/work"
    workspace_files = [
        (path, path.relative_to(workspace))
        for path in sorted(workspace.rglob("*"))
        if not any(
            part.startswith(".") or part in SKIP_DIRS for part in path.relative_to(workspace).parts
        )
    ]
    # Copy source code and configs before logs so large training logs never crowd out
    # verified training scripts under the shared evidence byte cap.
    for suffixes in (PRIORITY_WORKSPACE_SUFFIXES, SECONDARY_WORKSPACE_SUFFIXES):
        for path, relative in workspace_files:
            if path.suffix.lower() in suffixes:
                snapshot.copy(path, Path("workspace") / relative)
    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/samples.jsonl": summary},
    )


def build_evolution_task(folder, image, seconds, *, instruction_file="CLAUDE.md"):
    return runtime.build_evolution_task(
        folder, image, seconds, guidance=GUIDANCE, instruction_file=instruction_file
    )


def run_evolution(
    *,
    source_trial,
    agent_config_path,
    job_name,
    output_dir,
    seconds=DEFAULT_SECONDS,
    image=DEFAULT_IMAGE,
    evaluation=None,
    model=None,
    base_url=None,
    api_key_name=None,
    env_file=None,
):
    """Run an isolated Skills Evolve container from GSM8K Task B R0 and freeze its package."""
    return _run_evolution(
        source_trial=source_trial,
        agent_config_path=agent_config_path,
        job_name=job_name,
        output_dir=output_dir,
        evidence_snapshot_fn=evidence_snapshot,
        guidance=GUIDANCE,
        seconds=seconds,
        image=image,
        evaluation=evaluation,
        model=model,
        base_url=base_url,
        api_key_name=api_key_name,
        env_file=env_file,
    )


def main(argv=None):
    return run_cli(
        argv,
        description=__doc__,
        evidence_snapshot_fn=evidence_snapshot,
        guidance=GUIDANCE,
        default_seconds=DEFAULT_SECONDS,
        default_image=DEFAULT_IMAGE,
    )


__all__ = [
    "DEFAULT_IMAGE",
    "DEFAULT_SECONDS",
    "GUIDANCE",
    "ROOT",
    "build_evolution_task",
    "evidence_snapshot",
    "harbor_subprocess_env",
    "main",
    "run_evolution",
]


if __name__ == "__main__":
    raise SystemExit(main())
