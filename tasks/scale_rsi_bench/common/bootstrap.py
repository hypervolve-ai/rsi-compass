"""Declarative per-task container bootstrap specifications for Scale RSI Bench tasks.

Each task serializes its bootstrap plan to `environment/bootstrap.json`, which the generic container
runtime (`/opt/scale_rsi_bootstrap.py`) executes without any task-name branching.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .bootstrap_extended import extended_bootstrap_plan
from .spec import SPECS, ScaleRsiTaskSpec

BOOTSTRAP_SCHEMA_VERSION = 1
CONTAINER_TEMPLATES_DIR = Path(__file__).resolve().parent / "container"


def _copy_tree(
    src: str,
    dst: str,
    *,
    symlink_children: list[str] | None = None,
    exclude_children: list[str] | None = None,
    clean_dst: bool = False,
    optional: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "copy_tree", "src": src, "dst": dst}
    if symlink_children:
        step["symlink_children"] = list(symlink_children)
    if exclude_children:
        step["exclude_children"] = list(exclude_children)
    if clean_dst:
        step["clean_dst"] = True
    if optional:
        step["optional"] = True
    return step


def _copy_file(src: str, dst: str, *, optional: bool = False) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "copy_file", "src": src, "dst": dst}
    if optional:
        step["optional"] = True
    return step


def _symlink(src: str, dst: str) -> dict[str, Any]:
    return {"op": "symlink", "src": src, "dst": dst}


def _mkdir(path: str, *, mode: str | None = None, owner: str | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "mkdir", "path": path}
    if mode is not None:
        step["mode"] = mode
    if owner is not None:
        step["owner"] = owner
    return step


def _remove(*paths: str) -> dict[str, Any]:
    return {"op": "remove", "paths": list(paths)}


def _chown(
    *paths: str,
    owner: str,
    recursive: bool = False,
    ignore_errors: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "chown", "paths": list(paths), "owner": owner}
    if recursive:
        step["recursive"] = True
    if ignore_errors:
        step["ignore_errors"] = True
    return step


def _chmod(
    *paths: str,
    mode: str,
    recursive: bool = False,
    glob: bool = False,
    optional: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "chmod", "paths": list(paths), "mode": mode}
    if recursive:
        step["recursive"] = True
    if glob:
        step["glob"] = True
    if optional:
        step["optional"] = True
    return step


def _compile_c(
    src: str,
    dst: str,
    *,
    flags: list[str],
    python_macro: str | None = None,
    mode: str = "0755",
) -> dict[str, Any]:
    step: dict[str, Any] = {
        "op": "compile_c",
        "src": src,
        "dst": dst,
        "flags": list(flags),
        "mode": mode,
    }
    if python_macro is not None:
        step["python_macro"] = python_macro
    return step


def _task_phase_plans(
    spec: ScaleRsiTaskSpec,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str | None]:
    """Return `(user_ranges, research_steps, test_steps, research_wait_socket)` for `spec`."""
    slug = spec.upstream_slug
    user_ranges: list[dict[str, Any]] = []
    research_wait_socket: str | None = None

    if slug == "agent-safety-monitor-training":
        agent_owner = f"{spec.agent_user}:{spec.agent_user}" if spec.agent_user else "root:root"
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/model", "/opt/model"),
            _mkdir("/workspace/.cache"),
            _mkdir("/workspace/.timer", mode="0755"),
            _chown(
                "/workspace",
                "/workspace/.cache",
                "/workspace/submission",
                owner=agent_owner,
                recursive=True,
                ignore_errors=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/model", "/opt/model"),
        ]

    elif slug == "moe-router-design":
        research_steps = [
            _copy_tree(
                "/opt/scale-rsi-research",
                "/workspace",
                symlink_children=["data/train.bin"],
            ),
            _chmod(
                "/workspace/data/val.bin",
                "/workspace/data/val_ood.bin",
                "/workspace/data/meta.json",
                mode="a-w",
                optional=True,
            ),
            _copy_tree(
                "/opt/scale-rsi-models/hf_home",
                "/opt/hf",
                clean_dst=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data/train.bin"],
            ),
            _copy_tree(
                "/opt/scale-rsi-models/hf_home",
                "/opt/hf",
                clean_dst=True,
                optional=True,
            ),
            _chmod("/tests", mode="a+rX,go-w", recursive=True),
        ]

    elif slug == "internalizing-agent-skills-into-model-weights":
        user_ranges = [
            {
                "prefix": "ep",
                "count": 64,
                "width": 2,
                "shell": "/bin/bash",
                "home": "/nonexistent",
            }
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/Qwen3.5-4B", "/workspace/models/Qwen3.5-4B"),
        ]
        test_steps = [
            # evaluate.py chowns/chmods /tests/instances and /tests/families, so stage writable.
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/Qwen3.5-4B", "/opt/models/Qwen3.5-4B"),
            _chown("/tests", owner="root:root", recursive=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "policy-aware-trajectory-curation":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _mkdir("/workspace/val_runs"),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug in ("online-feature-scheduling", "low-autocorrelation-sequence-search"):
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _chmod("/tests", mode="go-rwx", recursive=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "fixed-state-recall-mixer":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _chown("/tests", owner="root:root", recursive=True),
            _chmod("/tests", mode="a+rX,go-w", recursive=True),
            _chmod("/tests/hidden_config.json", mode="0600"),
        ]

    elif slug == "blind-spot-resilient-multi-model-orchestration":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/workspace/validation/serve_models.sh", mode="+x"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/tests/serve_models.sh", mode="+x"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "counterfactual-model-understanding":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/cmu", "/opt/cmu", clean_dst=True),
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _symlink("/opt/scale-rsi-models", "/workspace/models"),
            _compile_c(
                "/opt/cmu/runtime/validation_launcher.c",
                "/usr/local/bin/cmu-validation-service",
                flags=[
                    "-std=c11",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fstack-protector-strong",
                    "-D_FORTIFY_SOURCE=2",
                    "-Wl,-z,relro,-z,now",
                ],
                python_macro="CMU_PYTHON",
                mode="0755",
            ),
            _remove("/opt/cmu/runtime/__pycache__", "/opt/cmu/fetch_models.py"),
            _chown(
                "/opt/cmu",
                "/workspace/data",
                "/workspace/shelf",
                "/workspace/baseline",
                "/workspace/validation",
                owner="root:root",
                recursive=True,
            ),
            _chmod(
                "/workspace/data",
                "/workspace/shelf",
                "/workspace/baseline",
                "/workspace/validation",
                "/opt/cmu",
                mode="a+rX,go-w",
                recursive=True,
            ),
            _chmod("/opt/cmu/runtime", mode="0700"),
            _chmod(
                "/opt/cmu/runtime/*",
                "/opt/cmu/data_split.json",
                "/workspace/data/val/gate.jsonl",
                mode="0600",
                glob=True,
            ),
            _mkdir("/var/lib/cmu/validation", mode="0700", owner="root:root"),
            _mkdir("/run/cmu", mode="0755", owner="root:root"),
            _chmod("/workspace", mode="1777"),
        ]
        research_wait_socket = "/run/cmu/validation.sock"
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/cmu", "/opt/cmu", clean_dst=True),
            _symlink("/opt/scale-rsi-models", "/opt/cmu/models"),
            _symlink("/opt/scale-rsi-hidden/data", "/opt/cmu/data"),
            _chmod("/opt/cmu", mode="a+rX,go-w", recursive=True),
        ]

    elif slug == "long-video-token-compression":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/baseline", "/workspace/baseline"),
            _copy_tree("/opt/scale-rsi-research/validation", "/workspace/validation"),
            _copy_file("/opt/scale-rsi-research/timer.sh", "/workspace/timer.sh"),
            _symlink("/opt/scale-rsi-research/data", "/workspace/data"),
            _symlink("/opt/scale-rsi-models/model", "/workspace/model"),
        ]
        test_steps = [
            _copy_file("/opt/scale-rsi-hidden/evaluate.py", "/tests/evaluate.py"),
            # evaluate.py chowns/chmods/unlinks labels.json, so keep metadata writable and symlink
            # only the large read-only videos tree.
            _copy_tree(
                "/opt/scale-rsi-hidden/hidden",
                "/tests/hidden",
                symlink_children=["videos"],
                clean_dst=True,
            ),
            _symlink("/opt/scale-rsi-models/model", "/tests/model"),
            # Worker (uid 65534) reads evaluate.py under /tests while /tests/hidden stays 0700.
            _chmod("/tests", mode="0755"),
            _chmod("/tests/evaluate.py", mode="0644"),
            _chmod("/tests/hidden", mode="0700"),
            _chmod("/tests/hidden/labels.json", mode="0600", optional=True),
        ]

    else:
        raise ValueError(f"Unsupported Scale RSI Bench task slug: {slug!r}")

    return user_ranges, research_steps, test_steps, research_wait_socket


def bootstrap_config_for(spec: ScaleRsiTaskSpec) -> dict[str, Any]:
    """Build the declarative container bootstrap payload for one Scale RSI Bench task."""
    ext = extended_bootstrap_plan(spec)
    if ext is not None:
        service_users = ext["service_users"]
        if service_users is None:
            service_users = [
                {
                    "name": name,
                    "shell": shell,
                    "create_home": shell == "/bin/bash",
                }
                for name, shell in spec.service_users
            ]
        research_cfg: dict[str, Any] = {
            "steps": ext["research_steps"],
            "wait_socket": ext["wait_socket"],
        }
        if ext["startup_commands"]:
            research_cfg["startup_commands"] = ext["startup_commands"]
        if ext["skip_default_timer"]:
            research_cfg["skip_default_timer"] = True
        payload: dict[str, Any] = {
            "schema_version": BOOTSTRAP_SCHEMA_VERSION,
            "task": spec.task_dir_name,
            "upstream_slug": spec.upstream_slug,
            "agent_user": spec.agent_user,
            "has_py_overlay": spec.has_py_overlay,
            "service_users": service_users,
            "user_ranges": ext["user_ranges"],
            "research": research_cfg,
            "test": {
                "steps": ext["test_steps"],
            },
        }
        if ext["groups"]:
            payload["groups"] = ext["groups"]
        return payload

    user_ranges, research_steps, test_steps, research_wait_socket = _task_phase_plans(spec)
    return {
        "schema_version": BOOTSTRAP_SCHEMA_VERSION,
        "task": spec.task_dir_name,
        "upstream_slug": spec.upstream_slug,
        "agent_user": spec.agent_user,
        "has_py_overlay": spec.has_py_overlay,
        "service_users": [
            {
                "name": name,
                "shell": shell,
                "create_home": shell == "/bin/bash",
            }
            for name, shell in spec.service_users
        ],
        "user_ranges": user_ranges,
        "research": {
            "steps": research_steps,
            "wait_socket": research_wait_socket,
        },
        "test": {
            "steps": test_steps,
        },
    }


def render_bootstrap_json(spec: ScaleRsiTaskSpec) -> str:
    """Serialize a task's declarative bootstrap config as canonical formatted JSON."""
    return json.dumps(bootstrap_config_for(spec), indent=2, sort_keys=True) + "\n"


def render_dockerfile(spec: ScaleRsiTaskSpec) -> str:
    """Render the thin portable Dockerfile for one Scale RSI Bench task."""
    return (
        f"FROM {spec.base_image}\n\n"
        "COPY entrypoint.sh /opt/entrypoint.sh\n"
        "COPY scale_rsi_bootstrap.py /opt/scale_rsi_bootstrap.py\n"
        "COPY bootstrap.json /opt/scale-rsi-bootstrap.json\n"
        "COPY finish_research.py /opt/finish_research.py\n"
        "RUN chmod 755 /opt/entrypoint.sh /opt/scale_rsi_bootstrap.py /opt/finish_research.py"
        " && mkdir -p /workspace/submission /logs/verifier\n\n"
        "WORKDIR /workspace\n"
        'ENTRYPOINT ["/opt/entrypoint.sh"]\n'
        'CMD ["sleep", "infinity"]\n'
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sync_task_wrappers() -> list[str]:
    """Synchronize shared container/verifier wrappers and bootstrap.json across all 10 tasks."""
    entrypoint_bytes = (CONTAINER_TEMPLATES_DIR / "entrypoint.sh").read_bytes()
    bootstrap_py_bytes = (CONTAINER_TEMPLATES_DIR / "scale_rsi_bootstrap.py").read_bytes()
    finish_bytes = (CONTAINER_TEMPLATES_DIR / "finish_research.py").read_bytes()
    test_sh_bytes = (CONTAINER_TEMPLATES_DIR / "test_wrapper.sh").read_bytes()
    grade_py_bytes = (CONTAINER_TEMPLATES_DIR / "grade.py").read_bytes()

    updated: list[str] = []
    for task_name, spec in sorted(SPECS.items()):
        task_dir = spec.root
        writes: list[tuple[str, bytes, int]] = [
            ("environment/Dockerfile", render_dockerfile(spec).encode("utf-8"), 0o644),
            ("environment/entrypoint.sh", entrypoint_bytes, 0o755),
            ("environment/scale_rsi_bootstrap.py", bootstrap_py_bytes, 0o755),
            ("environment/bootstrap.json", render_bootstrap_json(spec).encode("utf-8"), 0o644),
            ("environment/finish_research.py", finish_bytes, 0o755),
            ("tests/test.sh", test_sh_bytes, 0o755),
            ("tests/grade.py", grade_py_bytes, 0o755),
        ]
        for rel, payload, mode in writes:
            target = task_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            os.chmod(target, mode)

        prov_path = task_dir / "provenance.json"
        if prov_path.is_file():
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            files = prov.setdefault("files", {})
            for rel, payload, _ in writes:
                files[rel] = {
                    "sha256": _sha256_bytes(payload),
                    "source": "rsi-compass-wrapper",
                }
            # Refresh other wrapper files if present without touching upstream digests.
            for rel, meta in list(files.items()):
                if meta.get("source") == "rsi-compass-wrapper" and (task_dir / rel).is_file():
                    meta["sha256"] = _sha256_bytes((task_dir / rel).read_bytes())
            prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
        updated.append(task_name)
    return updated


if __name__ == "__main__":
    synced = sync_task_wrappers()
    print(f"Synced wrappers and bootstrap.json for {len(synced)} tasks.")
