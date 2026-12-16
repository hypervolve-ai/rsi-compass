"""Posttrain evidence selection and instructions for the shared Skills Evolve method."""

import json
from pathlib import Path

from campaigns.posttrain.feedback import compact_gsm8k_results
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_FILE, MAX_EVIDENCE, within_root
from evolution.skills_evolve import runtime


TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".log", ".toml", ".yaml", ".yml"}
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
    "startup loss sanity checks), rather than summarizing them loosely in ways that omit critical "
    "settings. "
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


def evidence_snapshot(trial, destination, *, evaluation, secrets=()):
    """Select this group's GSM8K research and full final-test feedback; exclude audits."""
    trial, evaluation = Path(trial), Path(evaluation)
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
    for path in sorted(workspace.rglob("*")):
        relative = path.relative_to(workspace)
        if any(part.startswith(".") or part in SKIP_DIRS for part in relative.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            snapshot.copy(path, Path("workspace") / relative)
    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/samples.jsonl": summary},
    )


def build_evolution_task(folder, image, seconds):
    return runtime.build_evolution_task(folder, image, seconds, guidance=GUIDANCE)
