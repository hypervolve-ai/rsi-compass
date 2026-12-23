"""Shared standalone runner and CLI factory for isolated Skills Evolve runs."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from evolution.skills_evolve import runtime
from evolution.skills_evolve.model_relay import model_gateway, prepare_offline_cli
from infra.agent_config import add_agent_arguments, resolve_agent
from infra.agent_runtime import ExperienceSpec, write_identity
from infra.claude_agent import PreparedClaudeOptions
from infra.codex_agent import PreparedCodexOptions
from infra.env_config import add_env_argument, environment_scope, load_environment
from infra.task_launcher import add_environment_arguments, validate_environment_args


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE = (
    "ghcr.io/hypervolve-ai/hypervolve-bench-base:v1"
    "@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9"
)
SAFE_JOB_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SUPPORTED_AGENT_OPTIONS = {
    "infra.claude_agent:PreparedClaude": PreparedClaudeOptions,
    "infra.codex_agent:PreparedCodex": PreparedCodexOptions,
}
CLAUDE_MODEL_ALIAS_KEYS = (
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)


def harbor_subprocess_env(env, *, root=ROOT):
    """Build Harbor subprocess env with repo PYTHONPATH and without stale agent overrides."""
    harbor_env = {k: v for k, v in env.items() if k not in ("AGENT_MODEL", "AGENT_BASE_URL")}
    harbor_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(root), harbor_env.get("PYTHONPATH")))
    )
    harbor_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return harbor_env


def extract_secrets(env):
    """Collect secret-like environment values for evidence redaction."""
    return [
        value
        for key, value in env.items()
        if isinstance(value, str)
        and re.search(r"KEY|TOKEN|SECRET|PASSWORD", key)
        and len(value) >= 8
    ]


def resolve_evolution_agent(
    agent_config_path,
    env,
    *,
    model=None,
    base_url=None,
    api_key_name=None,
):
    """Resolve and pin PreparedClaude or PreparedCodex settings for isolated evolution."""
    parser = argparse.ArgumentParser()
    add_agent_arguments(parser)
    argv = ["--agent-config", str(Path(agent_config_path).resolve())]
    if model is not None:
        argv += ["--model", model]
    if base_url is not None:
        argv += ["--base-url", base_url]
    if api_key_name is not None:
        argv += ["--api-key-name", api_key_name]
    agent_args = parser.parse_args(argv)
    with environment_scope(env):
        agent = resolve_agent(agent_args).config
    if agent.get("import_path") not in SUPPORTED_AGENT_OPTIONS:
        raise ValueError("Skills Evolve supports PreparedClaude and PreparedCodex")
    kwargs = agent.setdefault("kwargs", {})
    parsed = SUPPORTED_AGENT_OPTIONS[agent["import_path"]].model_validate(kwargs)
    kwargs.update(version=parsed.version, runtime=parsed.runtime.model_dump(mode="json"))
    instruction_file = (
        "AGENTS.md" if agent["import_path"].endswith("PreparedCodex") else "CLAUDE.md"
    )
    return agent, instruction_file


def _build_r1_agent_config(
    agent_config_path,
    experience,
    *,
    import_path,
    model=None,
    base_url=None,
    api_key_name=None,
):
    """Derive an R1 AgentConfig identical to the source preset plus frozen experience."""
    r1_agent = deepcopy(json.loads(Path(agent_config_path).read_text(encoding="utf-8")))
    if model is not None:
        r1_agent["model_name"] = model
        if import_path == "infra.claude_agent:PreparedClaude":
            env_map = r1_agent.get("env")
            if isinstance(env_map, dict):
                for key in CLAUDE_MODEL_ALIAS_KEYS:
                    if key in env_map:
                        env_map[key] = model
    if base_url is not None:
        r1_agent["base_url"] = base_url
    if api_key_name is not None:
        r1_agent["model_api_key_name"] = api_key_name
    r1_agent.setdefault("kwargs", {})["experience"] = experience
    return r1_agent


def run_evolution(
    *,
    source_trial,
    agent_config_path,
    job_name,
    output_dir,
    evidence_snapshot_fn,
    guidance,
    seconds=3600,
    image=DEFAULT_IMAGE,
    evaluation=None,
    model=None,
    base_url=None,
    api_key_name=None,
    env_file=None,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
    root=ROOT,
):
    """Run an isolated Skills Evolve container from a completed trial and freeze its package."""
    if not SAFE_JOB_NAME_RE.fullmatch(job_name):
        raise ValueError("job_name must be a single safe directory name")
    if type(seconds) is not int or seconds <= 0:
        raise ValueError("seconds must be a positive integer")

    root = Path(root).resolve()
    source_trial = Path(source_trial).resolve()
    if evaluation is not None:
        evaluation = Path(evaluation)
        if not evaluation.is_absolute():
            evaluation = Path.cwd().resolve() / evaluation
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    job_dir = root / "jobs/evolution" / job_name
    if job_dir.exists():
        raise ValueError(f"Evolution job directory already exists: {job_dir}")

    env = load_environment(env_file)
    agent, instruction_file = resolve_evolution_agent(
        agent_config_path,
        env,
        model=model,
        base_url=base_url,
        api_key_name=api_key_name,
    )
    if not agent.get("base_url"):
        raise ValueError("An explicit model base_url is required for isolated evolution")

    output_dir.mkdir(parents=True)
    preparation = output_dir / "prepare"
    preparation.mkdir()
    secrets = extract_secrets(env)
    evidence_record = evidence_snapshot_fn(
        source_trial,
        preparation / "evidence",
        evaluation=evaluation,
        secrets=secrets,
    )
    runtime.build_evolution_task(
        preparation / "task",
        image,
        seconds,
        guidance=guidance,
        instruction_file=instruction_file,
    )
    cli_prep = prepare_offline_cli(agent, env)

    with model_gateway(agent, env) as (selected, gateway_mount):
        config = runtime.evolution_job_config(
            preparation / "task",
            preparation / "evidence",
            selected,
            job_name,
            root,
            seconds,
            gateway_mount=gateway_mount,
            env_import_path=env_import_path,
            env_backend=env_backend,
            env_kwargs=env_kwargs,
        )
        write_identity(preparation / "job.json", config)
        harbor_bin = Path(sys.executable).with_name("harbor")
        harbor_cmd = str(harbor_bin) if harbor_bin.is_file() else "harbor"
        subprocess.run(
            [harbor_cmd, "run", "-c", str(preparation / "job.json")],
            cwd=root,
            env=harbor_subprocess_env(env, root=root),
            check=True,
        )

    trial, result = runtime.trial_in(job_dir)
    collection = trial / "environment/research/collection.json"
    if (
        not collection.is_file()
        or json.loads(collection.read_text(encoding="utf-8")).get("completed") is not True
    ):
        raise ValueError("Evolution writers did not stop cleanly; refusing to freeze output")
    exception = result.get("exception_info")
    if exception and exception.get("exception_type") != "AgentTimeoutError":
        raise ValueError(f"Evolution failed with exception: {exception}")

    frozen_dir = output_dir / "frozen-experience"
    experience = runtime.freeze_experience(trial / "artifacts/app/output/experience", frozen_dir)
    ExperienceSpec(**experience).verify()
    write_identity(output_dir / "experience.json", experience)

    r1_agent = _build_r1_agent_config(
        agent_config_path,
        experience,
        import_path=agent["import_path"],
        model=model,
        base_url=base_url,
        api_key_name=api_key_name,
    )
    r1_config_path = output_dir / "r1-agent-config.json"
    write_identity(r1_config_path, r1_agent)

    receipt = {
        "source_trial": str(source_trial),
        "evaluation": (evidence_record.get("feedback") or {}).get("evaluation"),
        "evolution_job": str(job_dir),
        "evolution_trial": str(trial),
        "instruction_file": instruction_file,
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


def build_cli_parser(*, description, default_seconds=3600, default_image=DEFAULT_IMAGE):
    """Construct the standard standalone Skills Evolve CLI argument parser."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source-trial", type=Path, required=True)
    parser.add_argument(
        "--evaluation",
        type=Path,
        default=None,
        help="Optional evaluation directory inside --source-trial (e.g. regrades/<name>/verifier)",
    )
    parser.add_argument("--agent-config", type=Path, required=True)
    parser.add_argument("-m", "--model", help="Optional research model override")
    parser.add_argument("--base-url", help="Optional research endpoint URL override")
    parser.add_argument("--api-key-name", help="Optional research API key env var override")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=default_seconds)
    parser.add_argument("--image", default=default_image)
    add_env_argument(parser)
    add_environment_arguments(parser)
    return parser


def run_cli(
    argv=None,
    *,
    description,
    evidence_snapshot_fn,
    guidance,
    default_seconds=3600,
    default_image=DEFAULT_IMAGE,
):
    """Parse standard Skills Evolve CLI arguments, execute evolution, and print the receipt."""
    parser = build_cli_parser(
        description=description,
        default_seconds=default_seconds,
        default_image=default_image,
    )
    args = parser.parse_args(argv)
    validate_environment_args(parser, args)
    receipt = run_evolution(
        source_trial=args.source_trial,
        evaluation=args.evaluation,
        agent_config_path=args.agent_config,
        model=args.model,
        base_url=args.base_url,
        api_key_name=args.api_key_name,
        job_name=args.job_name,
        output_dir=args.output_dir,
        evidence_snapshot_fn=evidence_snapshot_fn,
        guidance=guidance,
        seconds=args.seconds,
        image=args.image,
        env_file=args.env_file,
        env_import_path=args.env_import_path,
        env_backend=args.env_backend,
        env_kwargs=args.env_kwarg,
    )
    print(json.dumps(receipt, indent=2))
    return 0
