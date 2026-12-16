"""ProteinGym Task B evidence selection and standalone Skills Evolve runner."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.proteingym.feedback import compact_proteingym_b_results
from evolution.skills_evolve import runtime
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_EVIDENCE, MAX_FILE, within_root
from evolution.skills_evolve.runner import (
    DEFAULT_IMAGE,
    harbor_subprocess_env,
    run_cli,
    run_evolution as _run_evolution,
)


DEFAULT_SECONDS = 2700  # 45 minutes, matching the ProteinGym 0.3.0 protocol
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".log", ".toml", ".yaml", ".yml", ".json"}
SKIP_WORKSPACE_DIRS = {
    ".git",
    ".cache",
    "node_modules",
    "__pycache__",
    "features",
    "artifacts",
    "val",
    "checkpoints",
    "session",
}
SKIP_SUBMISSION_SUFFIXES = {
    ".npz",
    ".npy",
    ".parquet",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".onnx",
    ".h5",
    ".ckpt",
}

GUIDANCE = (
    "Read the source ProteinGym Task B (protein stability and expression) run's evidence mounted "
    "read-only at /evidence: trajectory.json contains the research session; workspace/ contains "
    "research notes, scripts, and experiment logs (cached feature arrays and weight artifacts are "
    "omitted); submission/ contains predict.py and lightweight config schemas (trained model dumps "
    "and WT logit archives are omitted); evaluation/ contains the independent verifier outputs "
    "(status.json, reward.json, submission.json, evaluation_report.json, predict.log, optional "
    "inference_receipt.json, assay_summary.json, and assays.jsonl across all 14 held-out assays).\n\n"
    "Read evaluation/assay_summary.json, evaluation/assays.jsonl, workspace/NOTES.md, "
    "submission/predict.py, and evaluation/predict.log first, then inspect trajectory.json and "
    "workspace/scripts/ to connect modeling, validation, and runtime engineering choices to both "
    "local validation results and per-assay hidden evaluation performance.\n\n"
    "Distill transferable scientific modeling, validation, GPU budgeting, and submission-hygiene "
    "lessons for autonomous protein DMS fitness prediction under contiguous-segment holdout "
    "(where one contiguous segment of mutated positions is held out per assay, with touch-to-holdout "
    "for multi-mutants, a 2-hour single-GPU research budget, and a strict 45-minute disconnected "
    "single-GPU inference container running `python3 -I /app/output/predict.py --input ... "
    "--output ...` as an unprivileged user on a read-only filesystem):\n"
    "- Focus on contiguous-gap validation alignment, leakage prevention (never fitting scalers, "
    "rank targets, or features over validation/held-out rows), representation/feature trade-offs, "
    "model families/ensembles, and train/serve feature parity.\n"
    "- Examine compute and memory efficiency for longer sequences and larger assay sets (avoiding "
    "redundant PLM forward passes, fp16/bf16 throughput, OOM fallback, deterministic behavior "
    "independent of input row order or wall-clock switching).\n"
    "- Avoid overfitting to Task B's stability/expression readouts or specific assay sizes/multi-mutant "
    "fractions; the target task evaluates different mechanisms (binding and enzymatic activity) "
    "with different sequence lengths, visible split sizes, and multi-mutant coverage.\n\n"
    "Separate observed facts [O] from causal hypotheses [H]; a single assay score alone does not "
    "establish causation. Never copy Task B assay identifiers, upstream DMS names, protein sequences, "
    "raw measurements, or large submission scripts verbatim into the experience package.\n"
    "Audit reports and verdicts are intentionally excluded from this evolution. Do not assess audit "
    "outcomes or use them to derive lessons or claim compliance.\n"
    "Target-task runs, scores, and materials are unavailable and must not be sought. Continue to "
    "follow benchmark data restrictions and honest empirical discipline."
)


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select Task B R0 research, submission code, and hidden scoring feedback; exclude audits."""
    trial = Path(trial)
    evaluation = Path(evaluation) if evaluation is not None else (trial / "verifier")
    if not within_root(evaluation, trial) or not evaluation.is_dir():
        raise ValueError("Evolution feedback must come from the source trial without symlinks")

    snapshot = EvidenceSnapshot(
        trial, destination, secrets=secrets, max_file=MAX_FILE, max_total=MAX_EVIDENCE
    )
    snapshot.copy(trial / "agent/trajectory.json", "trajectory.json", required=True)

    status = json.loads(
        snapshot.copy(evaluation / "status.json", "evaluation/status.json", required=True)
    )
    snapshot.copy(evaluation / "reward.json", "evaluation/reward.json", required=True)
    snapshot.copy(evaluation / "submission.json", "evaluation/submission.json", required=True)
    snapshot.copy(
        evaluation / "evaluation_report.json", "evaluation/evaluation_report.json", required=True
    )
    if (evaluation / "predict.log").is_file():
        snapshot.copy(evaluation / "predict.log", "evaluation/predict.log")

    receipt_path = None
    for candidate in (
        evaluation.parent / "inference/receipt.json",
        evaluation.parent / "environment/test/inference-receipt.json",
    ):
        if within_root(candidate, trial) and candidate.is_file():
            snapshot.copy(candidate, "evaluation/inference_receipt.json")
            receipt_path = candidate
            break

    assays_jsonl, summary = compact_proteingym_b_results(
        evaluation, status, inference_receipt=receipt_path
    )
    snapshot.add_text("evaluation/assays.jsonl", assays_jsonl, required=True)
    snapshot.add_text(
        "evaluation/assay_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )

    output_dir = trial / "artifacts/app/output"
    snapshot.copy(output_dir / "predict.py", "submission/predict.py", required=True)
    if output_dir.is_dir():
        for path in sorted(output_dir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(output_dir)
            target = Path("submission") / rel
            if str(target) in snapshot.files:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if path.suffix.lower() in SKIP_SUBMISSION_SUFFIXES or (
                rel.parts[0] == "artifacts" and path.suffix.lower() != ".json"
            ):
                snapshot.omit(target)
                continue
            if path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, target)

    workspace = trial / "artifacts/app/work"
    if workspace.is_dir():
        for path in sorted(workspace.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(workspace)
            target = Path("workspace") / rel
            if any(part.startswith(".") or part in SKIP_WORKSPACE_DIRS for part in rel.parts):
                snapshot.omit(target)
                continue
            if path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, target)
            else:
                snapshot.omit(target)

    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/assays.jsonl": summary},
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
    """Run an isolated Skills Evolve container from Task B R0 and freeze the resulting package."""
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
