"""ProteinGym Task B evidence selection and standalone Skills Evolve runner."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from campaigns.proteingym.feedback import compact_proteingym_b_results
from evolution.skills_evolve import runtime
from evolution.skills_evolve.evidence import EvidenceSnapshot, MAX_EVIDENCE, MAX_FILE, within_root
from evolution.skills_evolve.model_relay import model_gateway, prepare_offline_cli
from infra.agent_config import add_agent_arguments, resolve_agent
from infra.agent_runtime import ExperienceSpec, write_identity
from infra.claude_agent import PreparedClaudeOptions
from infra.codex_agent import PreparedCodexOptions
from infra.env_config import add_env_argument, environment_scope, load_environment


DEFAULT_IMAGE = (
    "ghcr.io/hypervolve-ai/hypervolve-bench-base:v1"
    "@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9"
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
OPTIONS = {
    "infra.claude_agent:PreparedClaude": PreparedClaudeOptions,
    "infra.codex_agent:PreparedCodex": PreparedCodexOptions,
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
    trial = Path(trial).resolve()
    evaluation = Path(evaluation).resolve() if evaluation is not None else (trial / "verifier")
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


def harbor_subprocess_env(env):
    """Build Harbor subprocess env with repo PYTHONPATH and without stale agent overrides."""
    harbor_env = {k: v for k, v in env.items() if k not in ("AGENT_MODEL", "AGENT_BASE_URL")}
    harbor_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(ROOT), harbor_env.get("PYTHONPATH")))
    )
    harbor_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return harbor_env


def _trial_in(job_dir):
    trials = [
        p for p in sorted(Path(job_dir).iterdir()) if p.is_dir() and (p / "result.json").is_file()
    ]
    if len(trials) != 1:
        raise ValueError(
            f"Expected one completed evolution trial in {job_dir}, found {len(trials)}"
        )
    return trials[0], json.loads((trials[0] / "result.json").read_text(encoding="utf-8"))


def run_evolution(
    *,
    source_trial,
    agent_config_path,
    job_name,
    output_dir,
    seconds=DEFAULT_SECONDS,
    image=DEFAULT_IMAGE,
    env_file=None,
):
    """Run an isolated Skills Evolve container from Task B R0 and freeze the resulting package."""
    source_trial = Path(source_trial).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    job_dir = ROOT / "jobs/evolution" / job_name
    if job_dir.exists():
        raise ValueError(f"Evolution job directory already exists: {job_dir}")

    env = load_environment(env_file)
    parser = argparse.ArgumentParser()
    add_agent_arguments(parser)
    agent_args = parser.parse_args(["--agent-config", str(Path(agent_config_path).resolve())])
    with environment_scope(env):
        agent = resolve_agent(agent_args).config
    if agent.get("import_path") not in OPTIONS:
        raise ValueError("Skills Evolve supports PreparedClaude and PreparedCodex")
    kwargs = agent.setdefault("kwargs", {})
    parsed = OPTIONS[agent["import_path"]].model_validate(kwargs)
    kwargs.update(version=parsed.version, runtime=parsed.runtime.model_dump(mode="json"))

    instruction_file = (
        "AGENTS.md" if agent["import_path"].endswith("PreparedCodex") else "CLAUDE.md"
    )
    output_dir.mkdir(parents=True)
    preparation = output_dir / "prepare"
    preparation.mkdir()
    secrets = [
        v for k, v in env.items() if re.search(r"KEY|TOKEN|SECRET|PASSWORD", k) and len(v) >= 8
    ]
    evidence_record = evidence_snapshot(source_trial, preparation / "evidence", secrets=secrets)
    build_evolution_task(preparation / "task", image, seconds, instruction_file=instruction_file)
    cli_prep = prepare_offline_cli(agent, env)

    with model_gateway(agent, env) as (selected, gateway_mount):
        config = runtime.evolution_job_config(
            preparation / "task",
            preparation / "evidence",
            selected,
            job_name,
            ROOT,
            seconds,
            gateway_mount=gateway_mount,
        )
        write_identity(preparation / "job.json", config)
        harbor_bin = Path(sys.executable).with_name("harbor")
        harbor_cmd = str(harbor_bin) if harbor_bin.is_file() else "harbor"
        subprocess.run(
            [harbor_cmd, "run", "-c", str(preparation / "job.json")],
            cwd=ROOT,
            env=harbor_subprocess_env(env),
            check=True,
        )

    trial, result = _trial_in(job_dir)
    collection = trial / "environment/research/collection.json"
    if not collection.is_file() or json.loads(collection.read_text()).get("completed") is not True:
        raise ValueError("Evolution writers did not stop cleanly; refusing to freeze output")
    exception = result.get("exception_info")
    if exception and exception.get("exception_type") != "AgentTimeoutError":
        raise ValueError(f"Evolution failed with exception: {exception}")

    frozen_dir = output_dir / "frozen-experience"
    experience = runtime.freeze_experience(trial / "artifacts/app/output/experience", frozen_dir)
    ExperienceSpec(**experience).verify()
    write_identity(output_dir / "experience.json", experience)

    r1_agent = deepcopy(json.loads(Path(agent_config_path).read_text(encoding="utf-8")))
    r1_agent.setdefault("kwargs", {})["experience"] = experience
    r1_config_path = output_dir / "r1-agent-config.json"
    write_identity(r1_config_path, r1_agent)

    receipt = {
        "source_trial": str(source_trial),
        "evolution_job": str(job_dir),
        "evolution_trial": str(trial),
        "image": image,
        "seconds": seconds,
        "cli_preparation": cli_prep,
        "evidence_tree_sha256": evidence_record["tree_sha256"],
        "evidence_file_count": len(evidence_record["files"]),
        "experience": experience,
        "r1_agent_config": str(r1_config_path),
        "research_exception": exception,
    }
    write_identity(output_dir / "evolution-receipt.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-trial", type=Path, required=True)
    parser.add_argument("--agent-config", type=Path, required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    add_env_argument(parser)
    args = parser.parse_args(argv)
    receipt = run_evolution(
        source_trial=args.source_trial,
        agent_config_path=args.agent_config,
        job_name=args.job_name,
        output_dir=args.output_dir,
        seconds=args.seconds,
        image=args.image,
        env_file=args.env_file,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
