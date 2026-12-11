"""Resolve research-agent inputs without changing task budgets or resolving credentials."""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from urllib.parse import urlsplit, urlunsplit

from harbor.agents.factory import is_acp_registry_shorthand
from harbor.models.trial.config import AgentConfig
from pydantic import ValidationError
from infra.env_config import add_env_argument, current_environment, normalize_base_url


@dataclass
class AgentResolution:
    config: dict
    sources: dict


def validate_config(model, value):
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        fields = sorted({".".join(map(str, error["loc"])) or "<root>" for error in exc.errors()})
        raise ValueError(f"Invalid {model.__name__} fields: {', '.join(fields)}") from None


def parse_kwarg(value):
    name, separator, raw = value.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError("Use NAME=VALUE for --agent-kwarg")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    return name, parsed


def add_agent_arguments(parser):
    add_env_argument(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("-a", "--agent", help="Harbor agent name or module:Class")
    selection.add_argument("--agent-config", type=Path, help="Harbor AgentConfig JSON")
    parser.add_argument("-m", "--model", help="Research model, independent of task-fixed models")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-name", help="Research-agent credential environment variable")
    parser.add_argument("--agent-kwarg", type=parse_kwarg, action="append", default=[])


def leaves(value, prefix=""):
    if isinstance(value, dict) and value:
        return {
            path: item
            for key, child in value.items()
            for path, item in leaves(child, f"{prefix}.{key}" if prefix else key).items()
        }
    return {prefix: value}


def resolve_agent(args):
    source = "cli:--agent"
    base = Path.cwd()
    if args.agent_config is not None:
        file = args.agent_config.resolve()
        config = json.loads(file.read_text())
        source = "file:" + str(file)
        base = file.parent
    else:
        config = {"name": args.agent}
    if not isinstance(config, dict):
        raise ValueError("AgentConfig must be a JSON object")
    if "kwargs" in config and not isinstance(config["kwargs"], dict):
        raise ValueError("Agent kwargs must be a JSON object")
    config = deepcopy(config)
    unknown = set(config) - AgentConfig.model_fields.keys()
    if unknown:
        raise ValueError("Unknown AgentConfig fields: " + ", ".join(sorted(unknown)))
    if bool(config.get("name")) == bool(config.get("import_path")):
        raise ValueError("Select exactly one agent name or import_path")
    validate_config(AgentConfig, config)
    sources = {path: source for path in leaves(config)}
    name = config.get("name")
    if name and ":" in name and not is_acp_registry_shorthand(name):
        config["import_path"] = config.pop("name")
        sources["import_path"] = sources.pop("name")
    managed = {
        "claude-code": "infra.claude_agent:PreparedClaude",
        "codex": "infra.codex_agent:PreparedCodex",
    }
    if config.get("name") in managed:
        selected_name = config.pop("name")
        config["import_path"] = managed[selected_name]
        label = "Claude" if selected_name == "claude-code" else "Codex"
        sources["import_path"] = sources.pop("name") + f" (managed {label} adapter)"
    environment = current_environment()
    for field, variable in (("model_name", "AGENT_MODEL"), ("base_url", "AGENT_BASE_URL")):
        if environment.get(variable):
            config[field] = environment[variable]
            sources[field] = environment.sources.get(variable, "environment") + ":" + variable
    if environment.get("AGENT_API_KEY") and args.api_key_name is None:
        # Native variable names can select the auth scheme (e.g. Claude Bearer vs x-api-key).
        key_name = config.get("model_api_key_name") or "AGENT_API_KEY"
        config["model_api_key_name"] = key_name
        sources["model_api_key_name"] = "environment:AGENT_API_KEY (reference)"
        if key_name != "AGENT_API_KEY":
            config.setdefault("env", {})[key_name] = "${AGENT_API_KEY}"
            sources["env." + key_name] = "environment:AGENT_API_KEY (reference)"
    for field, value, option in (
        ("model_name", args.model, "--model"),
        ("base_url", args.base_url, "--base-url"),
        ("model_api_key_name", args.api_key_name, "--api-key-name"),
    ):
        if value is not None:
            config[field] = value
            sources[field] = "cli:" + option
    if config.get("base_url"):
        config["base_url"] = normalize_base_url(
            config["base_url"], config.get("import_path") or config.get("name")
        )
    if (
        config.get("import_path") == "infra.claude_agent:PreparedClaude"
        and args.api_key_name is None
        and config.get("model_api_key_name") == "ANTHROPIC_AUTH_TOKEN"
    ):
        # Official Anthropic endpoints require x-api-key (ANTHROPIC_API_KEY) rather than
        # Authorization: Bearer (ANTHROPIC_AUTH_TOKEN). Keep Bearer for custom/proxy gateways.
        resolved_host = (urlsplit(config.get("base_url") or "").hostname or "").lower()
        official_host = resolved_host == "api.anthropic.com" or resolved_host.endswith(
            ".anthropic.com"
        )
        custom_gateway = bool(resolved_host) and not official_host
        agent_key = environment.get("AGENT_API_KEY") or ""
        if (
            agent_key
            and not custom_gateway
            and (official_host or agent_key.startswith("sk-ant-api"))
        ):
            config["model_api_key_name"] = "ANTHROPIC_API_KEY"
            sources["model_api_key_name"] = "environment:AGENT_API_KEY (reference)"
            env_map = config.setdefault("env", {})
            if env_map.get("ANTHROPIC_AUTH_TOKEN") == "${AGENT_API_KEY}":
                env_map.pop("ANTHROPIC_AUTH_TOKEN", None)
                sources.pop("env.ANTHROPIC_AUTH_TOKEN", None)
            env_map["ANTHROPIC_API_KEY"] = "${AGENT_API_KEY}"
            sources["env.ANTHROPIC_API_KEY"] = "environment:AGENT_API_KEY (reference)"
        elif (
            not agent_key
            and not custom_gateway
            and environment.get("ANTHROPIC_API_KEY")
            and not environment.get("ANTHROPIC_AUTH_TOKEN")
        ):
            config["model_api_key_name"] = "ANTHROPIC_API_KEY"
            sources["model_api_key_name"] = "environment:ANTHROPIC_API_KEY (native)"
    if config.get("import_path") == "infra.claude_agent:PreparedClaude" and (
        args.model or environment.get("AGENT_MODEL")
    ):
        for key in (
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
            "CLAUDE_CODE_SUBAGENT_MODEL",
        ):
            if key in config.get("env", {}):
                config["env"][key] = config["model_name"]
                sources["env." + key] = sources["model_name"]
    for name, value in args.agent_kwarg:
        config.setdefault("kwargs", {})[name] = value
        prefix = "kwargs." + name
        sources = {
            k: v for k, v in sources.items() if k != prefix and not k.startswith(prefix + ".")
        }
        sources.update({key: "cli:--agent-kwarg" for key in leaves(value, prefix)})
    # Runtime file locations have a stable meaning even when Harbor changes cwd.
    runtime = config.get("kwargs", {}).get("runtime")
    if runtime is not None and not isinstance(runtime, dict):
        raise ValueError("Agent runtime must be a JSON object")
    if isinstance(runtime, dict) and runtime.get("cache_dir") is not None:
        key = "kwargs.runtime.cache_dir"
        origin = sources.get(key, source)
        anchor = Path.cwd() if origin.startswith("cli:") else base
        runtime["cache_dir"] = str((anchor / Path(runtime["cache_dir"]).expanduser()).resolve())
    experience = config.get("kwargs", {}).get("experience")
    if isinstance(experience, dict) and experience.get("path") is not None:
        key = "kwargs.experience.path"
        origin = sources.get(key, source)
        anchor = Path.cwd() if origin.startswith("cli:") else base
        experience["path"] = str((anchor / Path(experience["path"]).expanduser()).resolve())
    json.dumps(config, allow_nan=False)
    if config.get("import_path") == "infra.claude_agent:PreparedClaude":
        from infra.claude_agent import PreparedClaudeOptions

        validate_config(PreparedClaudeOptions, config.get("kwargs", {}))
    elif config.get("import_path") == "infra.codex_agent:PreparedCodex":
        from infra.codex_agent import PreparedCodexOptions

        validate_config(PreparedCodexOptions, config.get("kwargs", {}))
    parsed = validate_config(AgentConfig, config)
    return AgentResolution(
        parsed.model_dump(mode="json", exclude_unset=True, context={"redact_sensitive_env": False}),
        sources,
    )


def public_url(value):
    try:
        parts = urlsplit(value)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parts.port:
            host += f":{parts.port}"
        return urlunsplit((parts.scheme, host, "", "", ""))
    except ValueError:
        return "<omitted>"


def public_config(config):
    """Keep credential references; omit opaque kwargs, inline settings and env values."""
    safe = {}
    public_fields = {
        "name",
        "import_path",
        "model_name",
        "model_api_key_name",
        "model_api_format",
        "skip_model_parsing",
        "override_timeout_sec",
        "override_setup_timeout_sec",
        "max_timeout_sec",
        "n_concurrent",
        "concurrency_group",
        "resume_trajectory",
    }
    public_options = {
        "version",
        "reasoning_effort",
        "max_thinking_tokens",
        "max_turns",
        "skip_install",
    }
    for key, value in config.items():
        if key in public_fields:
            safe[key] = value
        elif key == "base_url":
            safe[key] = public_url(value) if value else value
        elif key == "env":
            safe[key] = {
                name: v
                if isinstance(v, str) and re.fullmatch(r"\$\{[A-Za-z_][A-Za-z_0-9]*\}", v)
                else "<omitted>"
                for name, v in value.items()
            }
        elif key == "kwargs":
            safe[key] = {
                name: v if name in public_options else "<omitted>" for name, v in value.items()
            }
            runtime = value.get("runtime")
            if isinstance(runtime, dict):
                safe[key]["runtime"] = {
                    k: v
                    for k, v in runtime.items()
                    if k in {"sha256", "archive_sha256", "tree_sha256", "cache_dir"}
                }
        else:
            safe[key] = "<omitted>"
    return safe


def resolution_report(resolution, final_agent):
    original = leaves(resolution.config)
    explicit = leaves(final_agent)
    effective = AgentConfig.model_validate(final_agent).model_dump(
        mode="json", context={"redact_sensitive_env": False}
    )
    sources = {}
    for key, value in leaves(effective).items():
        if key in original and value == original[key]:
            sources[key] = resolution.sources.get(key, "input")
        elif key in explicit:
            sources[key] = "task"
        else:
            sources[key] = "harbor-default"
    return {
        "schema_version": 1,
        "configuration_stage": "resolved launch input; Harbor config is authoritative",
        "agent": public_config(effective),
        "sources": sources,
        "model_identity": "configured selector; remote model identity not verified",
    }
