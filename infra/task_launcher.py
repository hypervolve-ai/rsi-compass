"""Shared host-side launch mechanics; task budgets and policies stay with callers."""

import argparse
import json
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import tempfile
from uuid import uuid4

from harbor.environments.base import BaseEnvironment
from harbor.models.job.config import JobConfig
from infra.agent_config import resolution_report
from infra.task_environment import (
    COMPOSED_ENVIRONMENT_IMPORT_PATH,
    COMPOSED_ENVIRONMENT_KWARGS,
    compose_task_environment,
    import_environment_symbol,
)


PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")
CLUSTER_ENVIRONMENT_PREFIX = "infra.cluster_environment:"
DEFAULT_CLUSTER_TTL_SECONDS = 14400
CLUSTER_TTL_HEADROOM_SECONDS = 3600


def _is_cluster_environment_path(import_path):
    return isinstance(import_path, str) and import_path.startswith(CLUSTER_ENVIRONMENT_PREFIX)


def _max_phase_timeout_sec(config):
    timeouts = []
    for agent in config.get("agents") or ():
        if isinstance(agent, dict):
            raw = agent.get("override_timeout_sec")
            if isinstance(raw, (int, float)) and raw > 0:
                timeouts.append(int(raw))
    verifier = config.get("verifier")
    if isinstance(verifier, dict):
        raw = verifier.get("override_timeout_sec")
        if isinstance(raw, (int, float)) and raw > 0:
            timeouts.append(int(raw))
    return max(timeouts, default=0)


def validate_environment_import_path(import_path, *, flag="--env-import-path"):
    """Validate a Harbor BaseEnvironment `module.path:ClassName` reference."""
    if not isinstance(import_path, str):
        raise ValueError(f"{flag} must be a 'module.path:ClassName' string")
    module, separator, attr = import_path.partition(":")
    if (
        not separator
        or ":" in attr
        or not module
        or not attr
        or not all(part.isidentifier() for part in module.split("."))
        or not all(part.isidentifier() for part in attr.split("."))
    ):
        raise ValueError(f"{flag} must be a valid Python 'module.path:ClassName' reference")
    return import_path


def parse_env_kwarg(value):
    """Parse one `NAME=VALUE` environment kwarg, coercing JSON values when valid."""
    name, separator, raw = value.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError("Use NAME=VALUE for --env-kwarg")
    if name in COMPOSED_ENVIRONMENT_KWARGS:
        raise argparse.ArgumentTypeError(
            f"--env-kwarg cannot set reserved key {name!r}; use --env-backend instead"
        )
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    return name, parsed


def merge_environment_kwargs(env_kwargs):
    """Normalize `--env-kwarg` pairs or dicts into a clean kwargs mapping."""
    if not env_kwargs:
        return {}
    items = env_kwargs.items() if isinstance(env_kwargs, dict) else env_kwargs
    merged = {}
    for key, value in items:
        if not isinstance(key, str) or not key:
            raise ValueError("Environment kwarg keys must be non-empty strings")
        if key in COMPOSED_ENVIRONMENT_KWARGS:
            raise ValueError(
                f"Environment kwargs cannot set reserved key {key!r}; use --env-backend instead"
            )
        merged[key] = value
    return merged


def add_environment_arguments(parser, *, allow_backend=True, prefix=""):
    """Register shared pluggable environment-backend arguments on a task or evolution CLI."""
    opt_import = f"--{prefix}env-import-path"
    opt_backend = f"--{prefix}env-backend"
    opt_kwarg = f"--{prefix}env-kwarg"
    dest_prefix = prefix.replace("-", "_")
    if allow_backend:
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            opt_import,
            dest=f"{dest_prefix}env_import_path",
            default=None,
            help=(
                "Optional Harbor BaseEnvironment 'module:Class' override replacing the task adapter"
            ),
        )
        group.add_argument(
            opt_backend,
            dest=f"{dest_prefix}env_backend",
            default=None,
            help=(
                "Optional Harbor BaseEnvironment backend base 'module:Class' composed with "
                "the task's backend-agnostic TaskMixin"
            ),
        )
    else:
        parser.add_argument(
            opt_import,
            dest=f"{dest_prefix}env_import_path",
            default=None,
            help=(
                "Optional Harbor BaseEnvironment 'module:Class' override replacing the task adapter"
            ),
        )
        parser.set_defaults(**{f"{dest_prefix}env_backend": None})
    parser.add_argument(
        opt_kwarg,
        dest=f"{dest_prefix}env_kwarg",
        type=parse_env_kwarg,
        action="append",
        default=[],
        help="Extra environment kwarg NAME=VALUE (JSON value or string; repeatable)",
    )


def validate_environment_args(parser, args, *, prefix=""):
    """Validate parsed environment CLI arguments and surface argparse errors cleanly."""
    dest_prefix = prefix.replace("-", "_")
    env_import_path = getattr(args, f"{dest_prefix}env_import_path", None)
    env_backend = getattr(args, f"{dest_prefix}env_backend", None)
    env_kwarg = getattr(args, f"{dest_prefix}env_kwarg", None)
    if env_import_path is not None and env_backend is not None:
        parser.error(f"--{prefix}env-import-path cannot be combined with --{prefix}env-backend")
    if env_import_path is not None:
        try:
            validate_environment_import_path(env_import_path, flag=f"--{prefix}env-import-path")
        except ValueError as error:
            parser.error(str(error))
    if env_backend is not None:
        try:
            validate_environment_import_path(env_backend, flag=f"--{prefix}env-backend")
        except ValueError as error:
            parser.error(str(error))
    if env_kwarg:
        try:
            merge_environment_kwargs(env_kwarg)
        except ValueError as error:
            parser.error(str(error))


def apply_environment_override(
    config,
    env_import_path=None,
    *,
    env_backend=None,
    task_mixin=None,
    env_kwargs=None,
):
    """Apply `--env-import-path`, `--env-backend`, and `--env-kwarg` overrides to `config`."""
    if env_import_path is not None and env_backend is not None:
        raise ValueError("Cannot combine --env-import-path with --env-backend")
    extra_kwargs = merge_environment_kwargs(env_kwargs)
    if env_import_path is not None:
        validated = validate_environment_import_path(env_import_path)
        config.setdefault("environment", {})["import_path"] = validated
    elif env_backend is not None:
        validated_backend = validate_environment_import_path(env_backend, flag="--env-backend")
        if not task_mixin:
            raise ValueError("--env-backend requires a declared task_mixin import path")
        validated_mixin = validate_environment_import_path(task_mixin, flag="task_mixin")
        environment_cfg = config.setdefault("environment", {})
        environment_cfg["import_path"] = COMPOSED_ENVIRONMENT_IMPORT_PATH
        kwargs = environment_cfg.setdefault("kwargs", {})
        kwargs["task_mixin"] = validated_mixin
        kwargs["backend_base"] = validated_backend
    if extra_kwargs:
        config.setdefault("environment", {}).setdefault("kwargs", {}).update(extra_kwargs)
    if (
        _is_cluster_environment_path(env_backend) or _is_cluster_environment_path(env_import_path)
    ) and "ttl_seconds" not in extra_kwargs:
        max_phase_timeout = _max_phase_timeout_sec(config)
        if max_phase_timeout > 0:
            kwargs = config.setdefault("environment", {}).setdefault("kwargs", {})
            # Keep remote cluster leases alive past the longest declared phase plus startup headroom.
            kwargs.setdefault(
                "ttl_seconds",
                max(DEFAULT_CLUSTER_TTL_SECONDS, max_phase_timeout + CLUSTER_TTL_HEADROOM_SECONDS),
            )
    return config


def resolve_environment_class(
    default_class,
    *,
    task_mixin=None,
    env_import_path=None,
    env_backend=None,
):
    """Resolve an environment class for direct Python runners (such as standalone regrade)."""
    if env_import_path is not None and env_backend is not None:
        raise ValueError("Cannot combine --env-import-path with --env-backend")
    if env_import_path is not None:
        validated = validate_environment_import_path(env_import_path)
        cls = import_environment_symbol(validated, label="--env-import-path")
        if not isinstance(cls, type) or not issubclass(cls, BaseEnvironment):
            raise TypeError(
                f"--env-import-path must resolve to a Harbor BaseEnvironment subclass, got {cls!r}"
            )
        return cls
    if env_backend is not None:
        validated_backend = validate_environment_import_path(env_backend, flag="--env-backend")
        if task_mixin is None:
            raise ValueError("--env-backend requires a task_mixin class or import path")
        return compose_task_environment(task_mixin, validated_backend)
    return default_class


def format_env_kwarg_cli_args(env_kwargs, *, flag="--env-kwarg"):
    """Format normalized environment kwargs back into repeatable `NAME=VALUE` CLI flags."""
    args = []
    for key, value in merge_environment_kwargs(env_kwargs).items():
        if isinstance(value, str):
            try:
                json.loads(value)
            except json.JSONDecodeError:
                raw = value
            else:
                raw = json.dumps(value)
        else:
            raw = json.dumps(value)
        args.extend([flag, f"{key}={raw}"])
    return args


def repo_root_for_task(root) -> Path:
    """Resolve the repository root for a 1-level (`tasks/<task>`) or nested (`tasks/<suite>/<task>`)
    task directory."""
    base = Path(root)
    if not base.is_absolute():
        base = base.resolve()
    for candidate in base.parents:
        if candidate.name == "tasks":
            return candidate.parent
    for candidate in base.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return base.parents[1] if len(base.parents) > 1 else base.parent


def validate_output_path(root, config, *, jobs_dir=None):
    """Keep formal jobs inside the task's declared repository output directory."""
    jobs_dir = jobs_dir if jobs_dir is not None else "jobs/" + Path(root).name
    repo = repo_root_for_task(root)
    expected = (repo / jobs_dir).resolve()
    actual = Path(config["jobs_dir"])
    if not actual.is_absolute():
        actual = repo / actual
    if actual.resolve() != expected:
        raise ValueError(f"jobs_dir must be {jobs_dir}; use --job-name to name the experiment")
    name = config.get("job_name")
    if name is not None:
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("job_name must be a single directory name, not a path")
        if (expected / name).resolve().parent != expected:
            raise ValueError(f"job_name must stay inside {jobs_dir}")


def forward_proxy_environment(config, environment, *, extra_keys=()):
    """Persist environment references without copying host proxy credentials."""
    for key in (*PROXY_VARIABLES, *extra_keys):
        if environment.get(key):
            config["environment"].setdefault("env", {})[key] = "${" + key + "}"


def launch_environment(root, environment):
    """Prepare an isolated child environment with repository imports available."""
    env = {**environment, "PYTHONDONTWRITEBYTECODE": "1"}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(repo_root_for_task(root)), env.get("PYTHONPATH")))
    )
    return env


def run_harbor(root, config, env, *, harbor="harbor", dry_run=False, agent_resolution=None):
    """Launch Harbor from the repository root and remove the temporary config."""
    config = deepcopy(config)
    repo = repo_root_for_task(root)
    if agent_resolution is not None and not dry_run and not config.get("job_name"):
        config["job_name"] = JobConfig.model_fields["job_name"].get_default(
            call_default_factory=True
        )
    with tempfile.TemporaryDirectory(prefix=Path(root).name + "-run-") as folder:
        path = Path(folder) / "run.json"
        path.write_text(json.dumps(config, indent=2) + "\n")
        command = [harbor, "run", "-c", str(path)]
        if dry_run:
            command.append("--dry-run")
        try:
            return subprocess.run(command, cwd=repo, env=env).returncode
        finally:
            if agent_resolution is not None and not dry_run:
                job = repo / config["jobs_dir"] / config["job_name"]
                # Harbor owns job creation and its canonical config. A root-level
                # file survives Harbor's treatment of child directories as trials.
                if (job / "config.json").is_file():
                    report = resolution_report(agent_resolution, config["agents"][0])
                    receipt = job / "agent-config.json"
                    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
                    if not receipt.exists() or receipt.read_text() != content:
                        if receipt.exists():
                            receipt = job / f"agent-config-{uuid4().hex}.json"
                        with receipt.open("x") as output:
                            output.write(content)
