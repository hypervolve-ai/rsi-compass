"""Repository .env loading and scoped research, audit and service connections."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import wraps
import json
import os
import shlex
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
_CURRENT = ContextVar("bench_environment", default=None)


class Environment(dict):
    def __init__(self, values, path, sources, explicit=False):
        super().__init__(values)
        self.path = path
        self.sources = sources
        self.explicit = explicit


def load_environment(path=None, *, environ=None):
    shell = dict(os.environ if environ is None else environ)
    chosen = path or shell.get("HVB_ENV_FILE")
    file = Path(chosen).expanduser().resolve() if chosen else ROOT / ".env"
    if chosen and not file.is_file():
        raise ValueError(f"Environment file not found: {file}")
    # Interpolation would allow a role's value to depend on another role's secret.
    values = (
        {k: v for k, v in dotenv_values(file, interpolate=False).items() if v is not None}
        if file.is_file()
        else {}
    )
    sources = {k: "file:" + str(file) for k in values}
    values.update(shell)
    sources.update({k: "shell" for k in shell})
    if file.is_file():
        values["HVB_ENV_FILE"] = str(file)
    return Environment(values, file if file.is_file() else None, sources, chosen is not None)


def current_environment():
    configured = _CURRENT.get()
    return configured if configured is not None else load_environment()


@contextmanager
def environment_scope(environment):
    token = _CURRENT.set(environment)
    try:
        yield environment
    finally:
        _CURRENT.reset(token)


def configured_entry(function):
    """Scope configuration to one CLI invocation; never mutate os.environ."""

    @wraps(function)
    def wrapped(argv=None):
        arguments = list(sys.argv[1:] if argv is None else argv)
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--env-file", type=Path)
        options, _ = parser.parse_known_args(arguments)
        if "--help" in arguments or "-h" in arguments:
            return function(arguments)
        existing = _CURRENT.get()
        environment = (
            load_environment(options.env_file) if options.env_file or existing is None else existing
        )
        with environment_scope(environment):
            return function(arguments)

    return wrapped


def add_env_argument(parser):
    parser.add_argument(
        "--env-file",
        type=Path,
        help="Environment file; default: repository .env; shell values take precedence",
    )


def submit_with_environment(pool, function, *args, **kwargs):
    return pool.submit(copy_context().run, function, *args, **kwargs)


def audit_model(value, parser):
    model = value or current_environment().get("AUDIT_MODEL")
    if not model:
        parser.error("Specify --judge-model or set AUDIT_MODEL")
    return model


def require_values(values, keys):
    missing = [key for key in keys if not values.get(key)]
    if missing:
        raise ValueError("Missing environment fields: " + ", ".join(missing))


def normalize_base_url(value, harness):
    """Match known clients' API prefixes, preserving proxy paths and URL parameters."""
    harness = {
        "infra.claude_agent:PreparedClaude": "claude-code",
        "infra.codex_agent:PreparedCodex": "codex",
        "harbor.agents.installed.claude_code:ClaudeCode": "claude-code",
        "harbor.agents.installed.codex:Codex": "codex",
    }.get(harness, harness)
    if not value or harness not in ("claude-code", "codex"):
        return value
    parts = urlsplit(value)
    # Claude appends /v1/messages; Codex appends /responses to its API base.
    # Work on the path so a query value ending in /v1 is never mistaken for it.
    path = parts.path.rstrip("/").removesuffix("/v1")
    if harness == "codex":
        path += "/v1"
    return urlunsplit(parts._replace(path=path))


def audit_environment(harness, values=None):
    values = current_environment() if values is None else values
    # Judge processes receive their own connection, never another role's credentials.
    excluded = ("AGENT_", "AUDIT_", "GATEWAY_", "JEV_", "SLOW_BRAIN_", "TARGET_", "JUDGE_")
    excluded_exact = {
        "HVB_ENV_FILE",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    }
    env = {
        k: v
        for k, v in values.items()
        if not k.startswith(excluded) and "_GATEWAY_" not in k and k not in excluded_exact
    }
    custom = bool(values.get("AUDIT_BASE_URL") or values.get("AUDIT_API_KEY"))
    if custom:
        if harness == "claude-code":
            require_values(values, ("AUDIT_API_KEY",))
        else:
            require_values(values, ("AUDIT_BASE_URL", "AUDIT_API_KEY"))
        for key in list(env):
            if key.startswith(("ANTHROPIC_", "CLAUDE_", "OPENAI_", "CODEX_API_")):
                env.pop(key)
        if harness == "claude-code":
            env["ANTHROPIC_API_KEY"] = values["AUDIT_API_KEY"]
            if values.get("AUDIT_BASE_URL"):
                env["ANTHROPIC_BASE_URL"] = values["AUDIT_BASE_URL"]
        else:
            env["AUDIT_API_KEY"] = values["AUDIT_API_KEY"]
    if harness == "claude-code":
        if not (env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN")):
            require_values(env, ("ANTHROPIC_API_KEY",))
        if env.get("ANTHROPIC_BASE_URL"):
            env["ANTHROPIC_BASE_URL"] = normalize_base_url(env["ANTHROPIC_BASE_URL"], harness)
    return env


def codex_connection_args(values=None):
    values = current_environment() if values is None else values
    if not (values.get("AUDIT_BASE_URL") or values.get("AUDIT_API_KEY")):
        return []  # Native Codex login remains usable when no API connection is selected.
    require_values(values, ("AUDIT_BASE_URL", "AUDIT_API_KEY"))
    settings = {
        "model_provider": "bench_audit",
        "model_providers.bench_audit.name": "Benchmark audit",
        "model_providers.bench_audit.base_url": normalize_base_url(
            values["AUDIT_BASE_URL"], "codex"
        ),
        "model_providers.bench_audit.env_key": "AUDIT_API_KEY",
        "model_providers.bench_audit.wire_api": "responses",
        "model_providers.bench_audit.requires_openai_auth": False,
    }
    return [
        part for key, value in settings.items() for part in ("-c", key + "=" + json.dumps(value))
    ]


def recorded_service_models(trial):
    """Read frozen model choices, including older trials' observed service identities."""
    trial = Path(trial)
    receipt = trial / "runtime-inputs.json"
    if receipt.is_file():
        models = json.loads(receipt.read_text()).get("service_models")
        if models is not None:
            return models
    for phase in ("test", "research"):
        path = trial / "environment" / phase / "runtime.json"
        if path.is_file():
            services = json.loads(path.read_text()).get("services", {})
            if services.get("slow_model") and services.get("fast_model"):
                return {
                    "SLOW_BRAIN_MODEL": services["slow_model"],
                    "JEV_MODEL": services["fast_model"],
                }
    return None


def service_credentials(environment, paths, required, *, model_defaults=None):
    """Mount only task-declared service fields; keep secrets outside run evidence."""
    if getattr(environment, "_connection_credentials", None):
        paths["credentials"] = str(Path(environment._connection_credentials.name) / "services.env")
        return paths
    selected = current_environment()
    recorded = paths.get("connection_env_file")
    # An explicit current selection supports key rotation. Otherwise retain the recorded file.
    if recorded and not selected.explicit:
        selected = load_environment(recorded)
    if model_defaults is not None:
        models = paths.get("service_models")
        if models is None:
            models = recorded_service_models(environment.trial_paths.trial_dir)
        if models is None:
            models = {key: selected.get(key) or default for key, default in model_defaults.items()}
        if not isinstance(models, dict) or set(models) != set(model_defaults):
            raise ValueError("Recorded service model fields do not match the task")
        if any(
            not isinstance(value, str)
            or not value.strip()
            or value != value.strip()
            or any(c in value for c in "\n\r\0\"'")
            for value in models.values()
        ):
            raise ValueError("Service models must be nonempty single-line identifiers")
        # Keys can rotate, but a later .env edit must not change an existing experiment.
        selected_values = {**selected, **models}
        paths["service_models"] = dict(models)
        environment._service_models = dict(models)
    else:
        selected_values = selected
    require_values(selected_values, required)
    values = {key: selected_values[key] for key in required}
    if any(any(c in value for c in "\n\r\0\"'") for value in values.values()):
        raise ValueError("Service fields must be single-line values without quotes")
    folder = ROOT / ".runs/credentials"
    folder.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.TemporaryDirectory(prefix="services-", dir=folder)
    environment._connection_credentials = temporary
    path = Path(temporary.name) / "services.env"
    with open(path, "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        stream.write("".join(f"{key}={shlex.quote(value)}\n" for key, value in values.items()))
    paths["credentials"] = str(path.resolve())
    if selected.path:
        paths["connection_env_file"] = str(selected.path)
    return paths


def cleanup_credentials(environment):
    temporary = getattr(environment, "_connection_credentials", None)
    if temporary:
        temporary.cleanup()
        environment._connection_credentials = None
