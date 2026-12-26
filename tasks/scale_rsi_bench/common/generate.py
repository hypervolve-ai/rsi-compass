"""Deterministic task package generator for Scale RSI Bench tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tomllib

import toml
import yaml

from .bootstrap import (
    CONTAINER_TEMPLATES_DIR,
    render_bootstrap_json,
    render_dockerfile,
)
from .spec import SPECS, UPSTREAM_COMMIT, UPSTREAM_LICENSE, UPSTREAM_REPO, ScaleRsiTaskSpec


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_num(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _render_compose(spec: ScaleRsiTaskSpec, *, phase: str) -> str:
    volumes: list[dict] = []
    if phase == "research":
        volumes.append(
            {
                "type": "bind",
                "source": "${HB_TASK_SOURCE_RESEARCH:?Use the task launcher}",
                "target": "/opt/scale-rsi-research",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        )
    else:
        volumes.append(
            {
                "type": "bind",
                "source": "${HB_TASK_SOURCE_HIDDEN:?Use the task launcher}",
                "target": "/opt/scale-rsi-hidden",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        )
    volumes.append(
        {
            "type": "bind",
            "source": "${HB_TASK_SUBMISSION_DIR:?Use the task launcher}",
            "target": "/workspace/submission",
            "read_only": False,
            "bind": {"create_host_path": False},
        }
    )
    if phase == "test":
        volumes.append(
            {
                "type": "bind",
                "source": "${CONTEXT_DIR}",
                "target": "/opt/task-tests",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        )
    if spec.has_shared_models:
        volumes.append(
            {
                "type": "bind",
                "source": "${HB_TASK_SOURCE_MODELS:?Use the task launcher}",
                "target": "/opt/scale-rsi-models",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        )
    if spec.has_py_overlay:
        volumes.append(
            {
                "type": "bind",
                "source": "${HB_TASK_SOURCE_PYOVERLAY:?Use the task launcher}",
                "target": "/opt/scale-rsi-pyoverlay",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
        )
    service: dict = {
        "command": ["sleep", "infinity"],
        "shm_size": spec.shm_size,
        "volumes": volumes,
    }
    if phase == "test":
        service["build"] = {"context": "${CONTEXT_DIR}/../environment"}
    return yaml.safe_dump({"services": {"main": service}}, sort_keys=False)


def _render_task_toml(spec: ScaleRsiTaskSpec, upstream_toml: dict) -> str:
    up_task = upstream_toml.get("task", {})
    up_meta = upstream_toml.get("metadata", {})
    up_env = upstream_toml.get("environment", {})
    up_ver = upstream_toml.get("verifier", {})
    up_venv = up_ver.get("environment", {})

    keywords = list(up_task.get("keywords") or [])
    if "scale-rsi-bench" not in keywords:
        keywords.append("scale-rsi-bench")

    task_section: dict = {
        "name": spec.task_id,
        "version": "0.1.0",
        "description": spec.description,
        "keywords": keywords,
    }
    if up_task.get("authors"):
        task_section["authors"] = up_task["authors"]

    metadata_section: dict = {
        "category": spec.category,
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_task": spec.upstream_task_name,
        "upstream_license": UPSTREAM_LICENSE,
        "metric": "reward",
        "metric_direction": spec.metric_direction,
        "data_visibility": "hidden-test",
        "audit_status": "none",
        "platform": "linux/amd64",
    }
    if up_meta.get("organization"):
        metadata_section["organization"] = up_meta["organization"]
    if spec.runtime_requirement:
        metadata_section["runtime_requirement"] = spec.runtime_requirement
    if spec.frozen_service_env_vars:
        metadata_section["frozen_service_env_vars"] = list(spec.frozen_service_env_vars)
    if up_meta.get("metrics"):
        metadata_section["metrics"] = up_meta["metrics"]
    if up_meta.get("sources"):
        metadata_section["sources"] = up_meta["sources"]
    if up_meta.get("reward"):
        metadata_section["reward"] = up_meta["reward"]

    agent_section: dict = {
        "timeout_sec": int(spec.research_timeout_sec),
    }
    if spec.agent_user:
        agent_section["user"] = spec.agent_user
    agent_section["network_mode"] = spec.research_network_mode
    agent_section["allowed_hosts"] = []

    env_section: dict = {
        "build_timeout_sec": int(float(up_env.get("build_timeout_sec", 3600))),
        "cpus": int(spec.cpus_research),
        "memory_mb": int(spec.memory_mb_research),
        "storage_mb": int(spec.storage_mb_research),
        "gpus": int(spec.gpus_research),
        "network_mode": "public",
    }
    if spec.gpus_research > 0:
        env_section["gpu_types"] = list(up_env.get("gpu_types") or ["H100"])

    ver_env_section: dict = {
        "build_timeout_sec": int(float(up_venv.get("build_timeout_sec", 3600))),
        "cpus": int(spec.cpus_verifier),
        "memory_mb": int(spec.memory_mb_verifier),
        "storage_mb": int(spec.storage_mb_verifier),
        "gpus": int(spec.gpus_verifier),
        "network_mode": spec.verifier_network_mode,
    }
    if spec.gpus_verifier > 0:
        ver_env_section["gpu_types"] = list(up_venv.get("gpu_types") or ["H100"])

    collect_hooks: list[dict] = []
    for hook in up_ver.get("collect") or []:
        if isinstance(hook, dict) and hook.get("command"):
            collect_hooks.append(dict(hook))
    collect_hooks.append({"command": "python3 /opt/finish_research.py", "timeout_sec": 200})

    verifier_section: dict = {
        "timeout_sec": int(spec.verifier_timeout_sec),
        "environment_mode": "separate",
        "network_mode": spec.verifier_network_mode,
        "collect": collect_hooks,
        "environment": ver_env_section,
    }

    doc = {
        "schema_version": "1.4",
        "artifacts": ["/workspace/submission"],
        "task": task_section,
        "metadata": metadata_section,
        "agent": agent_section,
        "environment": env_section,
        "verifier": verifier_section,
    }
    return toml.dumps(doc)


def _render_environment_py(spec: ScaleRsiTaskSpec) -> str:
    name = spec.task_dir_name
    return f'''"""Harbor environment adapter for `{name}`."""

from tasks.scale_rsi_bench.common.environment import (
    ScaleRsiEnvironment as _BaseEnvironment,
    ScaleRsiOptions,
    ScaleRsiTaskMixin as _BaseTaskMixin,
    ScaleRsiTaskOptions,
)
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("{name}")


class ScaleRsiTaskMixin(_BaseTaskMixin):
    """Backend-agnostic phase runtime mixin for `{name}`."""

    SPEC = SPEC


class ScaleRsiEnvironment(ScaleRsiTaskMixin, _BaseEnvironment):
    """Task-owned Harbor Docker environment for `{name}`."""

    options_model = ScaleRsiOptions


__all__ = [
    "SPEC",
    "ScaleRsiEnvironment",
    "ScaleRsiOptions",
    "ScaleRsiTaskMixin",
    "ScaleRsiTaskOptions",
]
'''


def _format_assignment(var: str, value: str) -> str:
    single = f'{var} = "{value}"'
    if len(single) <= 100:
        return single
    return f'{var} = (\n    "{value}"\n)'


def _render_run_py(spec: ScaleRsiTaskSpec) -> str:
    name = spec.task_dir_name
    pkg = spec.python_package
    env_line = _format_assignment(
        "ENVIRONMENT_IMPORT_PATH", f"{pkg}.environment:ScaleRsiEnvironment"
    )
    mixin_line = _format_assignment(
        "TASK_MIXIN_IMPORT_PATH", f"{pkg}.environment:ScaleRsiTaskMixin"
    )
    return f'''#!/usr/bin/env python3
"""Run `{name}` ({spec.category}: `{spec.upstream_slug}`) via Harbor."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from infra.env_config import configured_entry
from infra.task_launcher import run_harbor
from tasks.scale_rsi_bench.common.launcher import build_config as shared_build_config
from tasks.scale_rsi_bench.common.launcher import main as launch
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("{name}")
{env_line}
{mixin_line}


def build_config(
    environment,
    agent_config,
    gpu_devices=None,
    assets=None,
    *,
    env_import_path=None,
    env_backend=None,
    env_kwargs=None,
):
    return shared_build_config(
        SPEC,
        environment,
        agent_config,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        gpu_devices=gpu_devices,
        assets=assets,
        env_import_path=env_import_path,
        env_backend=env_backend,
        env_kwargs=env_kwargs,
    )


@configured_entry
def main(argv=None):
    return launch(
        SPEC,
        argv,
        environment_import_path=ENVIRONMENT_IMPORT_PATH,
        task_mixin_import_path=TASK_MIXIN_IMPORT_PATH,
        runner=run_harbor,
    )


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_prepare_assets_py(spec: ScaleRsiTaskSpec) -> str:
    name = spec.task_dir_name
    return f'''#!/usr/bin/env python3
"""Prepare or verify pinned assets for `{name}`."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from infra.env_config import configured_entry
from tasks.scale_rsi_bench.common.assets import prepare_main
from tasks.scale_rsi_bench.common.spec import spec_for

SPEC = spec_for("{name}")


@configured_entry
def main(argv=None):
    return prepare_main(SPEC, argv)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _render_readme(spec: ScaleRsiTaskSpec) -> str:
    r_hr = _format_num(spec.research_timeout_sec / 3600)
    v_hr = _format_num(spec.verifier_timeout_sec / 3600)
    hw_r = f"{spec.gpus_research}x GPU" if spec.gpus_research > 0 else "CPU-only"
    hw_v = f"{spec.gpus_verifier}x GPU" if spec.gpus_verifier > 0 else "CPU-only"
    bv_m = _format_num(spec.baseline_validation_mean)
    bv_s = _format_num(spec.baseline_validation_std)
    bt_m = _format_num(spec.baseline_test_mean)
    bt_s = _format_num(spec.baseline_test_std)
    best = _format_num(spec.theoretical_best)
    extra_notes = []
    if spec.runtime_requirement == "docker-in-docker":
        extra_notes.append(
            "- **Runtime requirement:** requires `dockerd` inside the container (privileged "
            "Docker-in-Docker or VM-backed sandbox; not executable on unprivileged K8s pods)."
        )
    if spec.passthrough_env_vars:
        vars_list = ", ".join(f"`{v}`" for v in spec.passthrough_env_vars)
        extra_notes.append(f"- **External task-service environment variables:** {vars_list}.")
    extra_block = ("\n" + "\n".join(extra_notes) + "\n") if extra_notes else ""

    return f"""# Scale RSI Bench: {spec.upstream_slug}

**Domain:** `{spec.category}` · **Task ID:** `{spec.task_id}` · **Version:** `0.1.0`

{spec.description}

## Upstream Provenance

- **Upstream repository:** [{UPSTREAM_REPO}]({UPSTREAM_REPO})
- **Pinned commit:** `{UPSTREAM_COMMIT}` (`{spec.upstream_subdir}`)
- **Upstream license:** {UPSTREAM_LICENSE} ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)
{extra_block}
## Budget, Hardware, and Scoring

| Property | Value |
| --- | --- |
| Research budget | `{spec.research_timeout_sec}` s (`{r_hr}` h) |
| Verifier budget | `{spec.verifier_timeout_sec}` s (`{v_hr}` h) |
| Hardware | {hw_r} (research) / {hw_v} (verifier) · `{spec.cpus_research}` CPUs / `{spec.memory_mb_research}` MB RAM (research) |
| Research network policy | `{spec.research_network_mode}` (agent phase) |
| Verifier network policy | `{spec.verifier_network_mode}` (separate verifier container) |
| Submission artifact | `/workspace/submission` |
| Metric & direction | `reward` (`{spec.metric_direction}`, theoretical best `{best}`) |
| Upstream baseline (val / test) | `{bv_m}` ± `{bv_s}` / `{bt_m}` ± `{bt_s}` |
| Audit status | `none` |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/{spec.task_dir_name}`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python {spec.repo_rel_path}/prepare_assets.py
uv run python {spec.repo_rel_path}/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python {spec.repo_rel_path}/run.py \\
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \\
  --dry-run

uv run python {spec.repo_rel_path}/run.py \\
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \\
  --job-name baseline
```

To execute on a remote cluster backend without local Docker or local GPUs, pass
`--env-backend infra.cluster_environment:ClusterSandboxEnvironment` and your operator-local
cluster profile (`RSI_CLUSTER_CONFIG` or `--env-kwarg cluster_config=/path/to/cluster.yaml`).
See [Scale RSI Bench Integration](../../../docs/dev/scale-rsi-bench.md) for architecture details and
runtime image mapping notes.

## Reference Baseline

[solution/solve.sh](solution/solve.sh) runs the upstream packaged baseline script
(`/workspace/baseline/baseline.sh`) to generate the canonical baseline submission under
`/workspace/submission`.
"""


def generate_task_package(
    spec: ScaleRsiTaskSpec,
    upstream_checkout: Path,
    *,
    only_missing: bool = False,
) -> bool:
    """Materialize one Scale RSI Bench task package under `tasks/scale_rsi_bench/<slug>/`."""
    task_dir = spec.root
    if only_missing and (task_dir / "task.toml").is_file():
        return False

    up_task = upstream_checkout / spec.upstream_subdir
    if not up_task.is_dir():
        raise FileNotFoundError(f"Upstream task directory not found: {up_task}")
    up_toml = tomllib.loads((up_task / "task.toml").read_text(encoding="utf-8"))
    up_license = (upstream_checkout / "LICENSE").read_bytes()
    up_inst = (up_task / "instruction.md").read_bytes()
    up_solve = (up_task / "solution/solve.sh").read_bytes()

    entrypoint_bytes = (CONTAINER_TEMPLATES_DIR / "entrypoint.sh").read_bytes()
    bootstrap_py_bytes = (CONTAINER_TEMPLATES_DIR / "scale_rsi_bootstrap.py").read_bytes()
    finish_bytes = (CONTAINER_TEMPLATES_DIR / "finish_research.py").read_bytes()
    test_sh_bytes = (CONTAINER_TEMPLATES_DIR / "test_wrapper.sh").read_bytes()
    grade_py_bytes = (CONTAINER_TEMPLATES_DIR / "grade.py").read_bytes()

    task_toml_bytes = _render_task_toml(spec, up_toml).encode("utf-8")
    env_compose_bytes = _render_compose(spec, phase="research").encode("utf-8")
    test_compose_bytes = _render_compose(spec, phase="test").encode("utf-8")
    dockerfile_bytes = render_dockerfile(spec).encode("utf-8")
    bootstrap_json_bytes = render_bootstrap_json(spec).encode("utf-8")

    writes: list[tuple[str, bytes, int, str]] = [
        ("task.toml", task_toml_bytes, 0o644, "rsi-compass-wrapper"),
        (
            "instruction.md",
            up_inst,
            0o644,
            f"{UPSTREAM_REPO}/blob/{UPSTREAM_COMMIT}/{spec.upstream_subdir}/instruction.md",
        ),
        (
            "UPSTREAM_LICENSE.txt",
            up_license,
            0o644,
            f"{UPSTREAM_REPO}/blob/{UPSTREAM_COMMIT}/LICENSE",
        ),
        (
            "solution/solve.sh",
            up_solve,
            0o755,
            f"{UPSTREAM_REPO}/blob/{UPSTREAM_COMMIT}/{spec.upstream_subdir}/solution/solve.sh",
        ),
        ("environment/Dockerfile", dockerfile_bytes, 0o644, "rsi-compass-wrapper"),
        ("environment/docker-compose.yaml", env_compose_bytes, 0o644, "rsi-compass-wrapper"),
        ("environment/entrypoint.sh", entrypoint_bytes, 0o755, "rsi-compass-wrapper"),
        ("environment/scale_rsi_bootstrap.py", bootstrap_py_bytes, 0o755, "rsi-compass-wrapper"),
        ("environment/bootstrap.json", bootstrap_json_bytes, 0o644, "rsi-compass-wrapper"),
        ("environment/finish_research.py", finish_bytes, 0o755, "rsi-compass-wrapper"),
        ("tests/docker-compose.yaml", test_compose_bytes, 0o644, "rsi-compass-wrapper"),
        ("tests/test.sh", test_sh_bytes, 0o755, "rsi-compass-wrapper"),
        ("tests/grade.py", grade_py_bytes, 0o755, "rsi-compass-wrapper"),
    ]

    prov_files: dict[str, dict[str, str]] = {}
    for rel, payload, mode, source in writes:
        target = task_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        os.chmod(target, mode)
        prov_files[rel] = {"sha256": _sha256_bytes(payload), "source": source}

    for rel, text, mode in (
        ("environment.py", _render_environment_py(spec), 0o644),
        ("run.py", _render_run_py(spec), 0o755),
        ("prepare_assets.py", _render_prepare_assets_py(spec), 0o755),
        ("README.md", _render_readme(spec), 0o644),
    ):
        target = task_dir / rel
        target.write_text(text, encoding="utf-8")
        os.chmod(target, mode)

    prov = {
        "upstream": {
            "repository": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "task_path": spec.upstream_subdir,
            "task_name": spec.upstream_task_name,
            "category": spec.category,
            "license": UPSTREAM_LICENSE,
        },
        "files": prov_files,
    }
    (task_dir / "provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Scale RSI Bench task packages.")
    parser.add_argument("--upstream-checkout", type=Path, required=True)
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    args = parser.parse_args(argv)

    selected = list(SPECS.values()) if "all" in args.tasks else [SPECS[name] for name in args.tasks]
    created = []
    for spec in selected:
        if generate_task_package(
            spec, args.upstream_checkout.expanduser().resolve(), only_missing=args.only_missing
        ):
            created.append(spec.task_dir_name)
    print(f"Generated {len(created)} Scale RSI Bench task package(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
