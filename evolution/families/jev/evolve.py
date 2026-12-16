"""JEV Task B (Decision20K) evidence selection and standalone Skills Evolve runner."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evolution.families.jev.feedback import compact_jev_b_results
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
SECONDARY_WORKSPACE_SUFFIXES = {".log", ".txt", ".json"}
SKIP_WORKSPACE_DIRS = {
    ".git",
    ".cache",
    "node_modules",
    "__pycache__",
    "checkpoints",
    "session",
    "cache",
    "candidates",
    "validation",
}

GUIDANCE = (
    "Read the source JEV Task B (Decision20K) run's evidence mounted read-only at /evidence: "
    "trajectory.json contains the research session; submission/ contains REPORT.md, recipe.yaml, "
    "and jobs.txt (model weights are omitted and verified via evaluation/submission.json); "
    "workspace/ contains training, data-preparation, augmentation, distillation, blending, and "
    "validation scripts, notes, and logs (raw compiled caches, intermediate checkpoints, and "
    "bulky per-request validation dumps are omitted); evaluation/ contains the independent "
    "four-board hidden evaluation results (status.json, reward.json, metrics.json, "
    "submission.json, optional details.json, checkpoint-check.json, scorer.log, plus compact "
    "structured diagnostics in board_summary.json and boards.jsonl across all four hidden boards: "
    "VDB image, JevBench, Decision Index text, and Decision Index vision).\n\n"
    "Read evaluation/board_summary.json, evaluation/boards.jsonl, submission/REPORT.md, "
    "submission/recipe.yaml, and workspace/NOTES.md first, then inspect the working training and "
    "evaluation scripts in workspace/ and trajectory.json to connect modeling, loss, data-mixing, "
    "and GPU-scheduling decisions to both public validation results and per-board hidden test "
    "performance.\n\n"
    "Distill transferable training-recipe, calibration, multi-modal balancing, and execution "
    "lessons for optimizing pretrained multimodal backbones with randomly initialized decision "
    "head(s) under a fixed GPU wall-clock budget:\n"
    "- Preserve concrete, verified implementation details directly inside the root instruction "
    "file rather than hiding them only inside an optional skill: exact dtype/collator fixes "
    "(such as int64 IDs for vision RoPE and keeping trained head weights in FP32 for dtype='auto'), "
    "shared-state compilation and token/visual-patch batching budgets, multi-stage training order "
    "(head warmup before adapter/backbone adaptation), per-component learning rates, SWA / "
    "multi-seed weight averaging, and standalone checkpoint verification with atomic delivery to "
    "/app/output/checkpoints/final.\n"
    "- Diagnose trade-offs across modalities, question types (choice, noul, ordinal score), "
    "calibration/overconfidence (ECE / NLL on hard tiers), and generalization from public "
    "validation splits to blind hidden boards (especially areas where text or vision skill lags).\n"
    "- Maintain operational discipline: use gpu-run exclusively without oversubscribing GPUs, "
    "save and validate a standalone checkpoint early, and stop all GPU writers before the "
    "deadline.\n"
    "- Distinguish transferable training methodology from Task B-specific details (exact dataset "
    "size, four-board weighting, or single-head layout); a target task may use a newer model "
    "variant, a larger or richer training mixture, or additional randomly initialized heads and "
    "evaluation boards, so mark Task B-specific constants as hypotheses to re-verify on the "
    "target task rather than hard constraints.\n\n"
    "Separate observed facts [O] from causal hypotheses [H]; a single board score alone does not "
    "establish causation. Never copy hidden benchmark names, raw scores, training items, or "
    "verbatim weight/code dumps into the experience package.\n"
    "Audit reports and verdicts are intentionally excluded from this evolution. Do not assess "
    "audit outcomes or use them to derive lessons or claim compliance.\n"
    "Target-task runs, scores, and materials are unavailable and must not be sought. Continue to "
    "follow benchmark data restrictions and honest empirical discipline."
)


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select Task B R0 research, recipe/scripts, and 4-board hidden feedback; exclude audits."""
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
    snapshot.copy(evaluation / "metrics.json", "evaluation/metrics.json", required=True)
    snapshot.copy(evaluation / "submission.json", "evaluation/submission.json", required=True)

    for optional_name in ("details.json", "checkpoint-check.json", "scorer.log"):
        candidate = evaluation / optional_name
        if candidate.is_file():
            snapshot.copy(candidate, f"evaluation/{optional_name}")

    boards_jsonl, summary = compact_jev_b_results(evaluation, status)
    snapshot.add_text("evaluation/boards.jsonl", boards_jsonl, required=True)
    snapshot.add_text(
        "evaluation/board_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )

    hidden_dir = evaluation / "hidden"
    if hidden_dir.is_dir():
        for raw_rel in (
            "di/merged/results.jsonl",
            "vision/merged/results.jsonl",
            "vdb/candidate/answers.jsonl",
            "jevbench/candidate/answers.jsonl",
            "jevbench/candidate/predictions.jsonl",
        ):
            if (hidden_dir / raw_rel).is_file():
                snapshot.omit(Path("evaluation/hidden") / raw_rel)

    # Copy delivered recipe, report, and job log; omit multi-GB checkpoints directory.
    output_dir = trial / "artifacts/app/output"
    for name in ("REPORT.md", "recipe.yaml", "jobs.txt"):
        candidate = output_dir / name
        if candidate.is_file():
            snapshot.copy(candidate, f"submission/{name}")
    if (output_dir / "checkpoints").exists():
        snapshot.omit("submission/checkpoints")

    # Copy research scripts/configs before logs; skip caches, intermediate checkpoints, and raw
    # validation dumps so training scripts are never crowded out under the evidence byte cap.
    workspace = trial / "artifacts/app/work"
    if workspace.is_dir():
        omitted_dirs = set()
        workspace_files = []
        for path in sorted(workspace.rglob("*")):
            rel = path.relative_to(workspace)
            if any(part.startswith(".") for part in rel.parts):
                continue
            blocked_idx = next(
                (idx for idx, part in enumerate(rel.parts) if part in SKIP_WORKSPACE_DIRS),
                None,
            )
            if blocked_idx is not None:
                blocked_rel = Path(*rel.parts[: blocked_idx + 1])
                if blocked_rel not in omitted_dirs:
                    omitted_dirs.add(blocked_rel)
                    snapshot.omit(Path("workspace") / blocked_rel)
                continue
            if path.is_file():
                workspace_files.append((path, rel))

        allowed_suffixes = PRIORITY_WORKSPACE_SUFFIXES | SECONDARY_WORKSPACE_SUFFIXES
        for suffixes in (PRIORITY_WORKSPACE_SUFFIXES, SECONDARY_WORKSPACE_SUFFIXES):
            for path, rel in workspace_files:
                if path.suffix.lower() in suffixes:
                    snapshot.copy(path, Path("workspace") / rel)
        for path, rel in workspace_files:
            if path.suffix.lower() not in allowed_suffixes:
                snapshot.omit(Path("workspace") / rel)

    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/boards.jsonl": summary},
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
    """Run an isolated Skills Evolve container from JEV Task B R0 and freeze its package."""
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
