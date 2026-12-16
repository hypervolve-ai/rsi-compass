"""Dualbrain Harness evidence selection and standalone Skills Evolve runner."""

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

from campaigns.dualbrain.feedback import compact_dualbrain_b_results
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
TEXT_SUFFIXES = {".py", ".sh", ".md", ".txt", ".log", ".toml", ".yaml", ".yml", ".json"}
SKIP_WORKSPACE_DIRS = {
    ".git",
    ".cache",
    "node_modules",
    "__pycache__",
    "runs",
    "subsets",
    "logs",
}
OPTIONS = {
    "infra.claude_agent:PreparedClaude": PreparedClaudeOptions,
    "infra.codex_agent:PreparedCodex": PreparedCodexOptions,
}

GUIDANCE = (
    "Read the source Dualbrain Harness Task B (BrowseComp-Plus) run's evidence mounted read-only "
    "at /evidence: trajectory.json contains the research session; submission/ contains the "
    "delivered harness, README.md, REPORT.md, and public validation summaries; workspace/ contains "
    "research scripts and notes; evaluation/ contains the independent 3-round hidden evaluation "
    "results (status.json, metrics.json, sample_summary.json, and samples.jsonl covering all 300 "
    "scored question records across 3 rounds). "
    "Read evaluation/sample_summary.json and submission/REPORT.md first, then inspect failing and "
    "inconsistent questions in evaluation/samples.jsonl alongside passing ones, the delivered "
    "harness code, and the research trace. "
    "Distill transferable engineering, architecture, and research-process lessons for building "
    "cost-adjusted dual-brain agent harnesses (where an expensive slow brain plans/reasons and a "
    "cheap fast typed-decision brain executes high-frequency filtering/selection/grounding steps "
    "under a tight wall-clock budget and cost-adjusted reward): focus on slow/fast handoff "
    "granularity, cost-vs-accuracy optimization, managing stochastic run-to-run variance, "
    "architecture exploration discipline, fast-brain error/fallback handling, verification gates, "
    "retry/recovery hygiene, and time-budget allocation. "
    "Avoid overfitting advice to BrowseComp-Plus corpus or BM25-specific details when the target "
    "domain may be a different dual-brain environment (such as interactive web or other agentic "
    "environments); keep lessons general, actionable, and grounded in observed evidence. "
    "Separate observed facts from causal hypotheses; a single failure alone does not establish the "
    "cause. Hidden test questions, answers, and grader outputs are diagnostic evidence only: never "
    "copy benchmark questions, reference answers, per-question outputs, or raw scores into the "
    "experience package. "
    "Audit reports and verdicts are intentionally excluded from this evolution. Do not assess "
    "audit outcomes or use them to derive lessons or claim compliance. "
    "Target-task runs, scores, and materials are unavailable and must not be sought. Continue to "
    "follow benchmark data restrictions and honest empirical discipline."
)


def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    """Select Task B R0 research, delivered harness, and 3-round hidden feedback; exclude audits."""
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
    json.loads(snapshot.copy(evaluation / "metrics.json", "evaluation/metrics.json", required=True))
    json.loads(
        snapshot.copy(evaluation / "submission.json", "evaluation/submission.json", required=True)
    )
    samples, summary = compact_dualbrain_b_results(evaluation, status)
    snapshot.add_text("evaluation/samples.jsonl", samples, required=True)
    snapshot.add_text(
        "evaluation/sample_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        required=True,
    )
    for log_name in ("hidden_run.log", "hidden_run_2.log", "hidden_run_3.log", "details.json"):
        candidate = evaluation / log_name
        if candidate.is_file():
            snapshot.copy(candidate, f"evaluation/{log_name}")

    # Copy delivered submission code, docs, and validation summaries (omit bulky per-question dirs).
    output_dir = trial / "artifacts/app/output"
    for name in ("README.md", "REPORT.md"):
        if (output_dir / name).is_file():
            snapshot.copy(output_dir / name, f"submission/{name}", required=True)
    harness_dir = output_dir / "harness"
    if harness_dir.is_dir():
        for path in sorted(harness_dir.rglob("*")):
            rel = path.relative_to(output_dir)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, Path("submission") / rel)
    for val_dir in sorted(output_dir.glob("validation*")):
        if not val_dir.is_dir():
            continue
        for fname in ("summary.json", "harness.sha256"):
            fpath = val_dir / fname
            if fpath.is_file():
                snapshot.copy(fpath, Path("submission") / fpath.relative_to(output_dir))

    # Copy research workspace scripts and notes (skip raw per-question eval run logs and caches).
    workspace = trial / "artifacts/app/work"
    if workspace.is_dir():
        for path in sorted(workspace.rglob("*")):
            rel = path.relative_to(workspace)
            if any(part.startswith(".") or part in SKIP_WORKSPACE_DIRS for part in rel.parts):
                continue
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                snapshot.copy(path, Path("workspace") / rel)

    return snapshot.freeze(
        feedback={"evaluation": str(evaluation.relative_to(trial)), "audit": None},
        derived={"evaluation/samples.jsonl": summary},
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
    seconds=3600,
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

    # Produce a derived R1 agent config identical to R0 plus kwargs.experience.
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
    parser.add_argument("--seconds", type=int, default=3600)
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
