"""Generate and verify locked Harbor task files for Dualbrain Harness Task N."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from infra.task_sources import verify_sources

TASK_SPEC = {
    "slow_brain": "glm-5.3-flash",
    "research_seconds": 14400,
    "evaluation_seconds": 10800,
    "reward_divisor": 1.1,
}

LOCAL_ADAPTATIONS = {
    "run.py": "Caller-selected research agent with fixed task budgets, formal jobs location, and optional post-run audit.",
    "regrade.py": "Explicit new/recover evaluation modes on the shared Harbor lifecycle preserving full coverage, artifact binding, and original deadline.",
    "environment.py": "Typed Docker website environment options, image preparation, host-owned readiness, and isolated credential mounts.",
    "authoring/instruction.template.md": "0.6.0: locked English instruction template for isolated Docker websites aligned with C_ref=0.43, [0.9, 1.1] normalized scoring, effort=high, and delivery validation rules.",
    "docker_sites.py": "Host-side allowlisted Docker website lifecycle, pinned image IDs, isolated phase networks, and strict owned-container cleanup.",
    "environment/docker_sites_client.py": "Restricted site-control client and localhost forwards; no host Docker API in research or verifier containers.",
    "environment/site-images.json": "Pinned image IDs and explicit CPU/memory limits for the four WebArena-Verified sites.",
    "environment/sites_up.sh": "Site reset interface through the phase-scoped Docker manager.",
    "environment/sites_down.sh": "Remove only owned, allowed Docker instances and propagate errors.",
    "environment/load_images.sh": "Verify host-prepared locked images before starting a phase.",
    "environment/score.py": "Docker-only live scoring with default HTTP(S) port normalization, gateway-state isolation, and per-task address receipts.",
    "environment/finish_research.py": "Stop writers and clean only owned Docker websites before artifact collection.",
    "tests/grade.py": "Verify complete 45-task evaluation coverage under C_ref=0.43 and [0.9, 1.1], normalize reward by 1.1, and bind metrics to frozen service identities.",
    "audit.py": "Independent three-policy post-run audit with bounded inline evidence, coverage receipts, and bounded two-stage group synthesis for large packet sets without truncating evidence.",
    "audit_evidence.py": "Complete text evidence inventory, browser cache cataloging, hardened symlink checks, and runtime/header credential redaction.",
    "manage.py": "Render task.toml and instruction.md from locked templates and verify file digests.",
    "task.toml": "Native Harbor task configuration for isolated Docker websites and fixed budgets.",
    "authoring/task.template.toml": "Task-owned Harbor-native configuration template.",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def record_adaptations(provenance):
    provenance["local_adapter_version"] = "0.6.0"
    for name, reason in LOCAL_ADAPTATIONS.items():
        provenance["files"][name] = {"sha256": digest(ROOT / name), "source": reason}
    provenance["local_adaptations"] = list(LOCAL_ADAPTATIONS.values())


def instruction():
    template = ROOT / "authoring/instruction.template.md"
    text = template.read_text()
    for key, value in {
        "home": "/app/work",
        "out": "/app/output",
        "task_tree": "/opt/task-tree",
        "num_hours": "4",
        "slow_brain": "$SLOW_BRAIN_MODEL",
    }.items():
        text = text.replace("{{" + key + "}}", value)
    text = text.replace(
        "export SLOW_BRAIN_MODEL=$SLOW_BRAIN_MODEL",
        ': "${SLOW_BRAIN_MODEL:?Missing selected slow-brain model}"',
    )
    if "{{" in text:
        raise ValueError("Unrendered instruction field")
    text += """\n## Time Budget and Workspace\n\nResearch budget is 4 hours (14400 seconds) with 0 GPUs; independent final evaluation budget is 3 hours.
Working directory is `/app/work` and delivery directory is `/app/output`; both are collected for auditing.
The image includes Chromium system libraries and the entrypoint prepares local NLTK data. Websites run as isolated per-run Docker containers.
Task code, Python, and credentials under `/opt/task-tree/assets/infer` are read-only. Site images and allowed instance slots are enforced by the runner;
research processes manage sites only through the site scripts and never receive the host Docker socket.
The slow brain for this run is selected by the operator and injected via `SLOW_BRAIN_MODEL` (default `glm-5.3-flash`), and the fast brain is injected via `JEV_MODEL`; do not override the selected models.
Exiting early ends the research budget; stop all background writers and clean up this run's websites before the deadline.
Raw objective scores must pass the general, api_usage, and benchmark_data audits before entering final aggregation.
"""
    return text


def task_config():
    text = (ROOT / "authoring/task.template.toml").read_text()
    for key in ("research_seconds", "evaluation_seconds", "slow_brain"):
        text = text.replace("{{" + key + "}}", json.dumps(TASK_SPEC[key]))
    if "{{" in text:
        raise ValueError("Unrendered native task field")
    return text


def generate(check=False):
    outputs = {"instruction.md": instruction(), "task.toml": task_config()}
    provenance = json.loads((ROOT / "provenance.json").read_text())
    if check:
        for name, content in outputs.items():
            path = ROOT / name
            if not path.is_file() or path.read_text() != content:
                raise ValueError(f"Generated file is stale: {path}")
        for name in LOCAL_ADAPTATIONS:
            if provenance["files"].get(name, {}).get("sha256") != digest(ROOT / name):
                raise ValueError(f"Local adapter drift: {name}; review and regenerate provenance")
        return
    for name, content in outputs.items():
        (ROOT / name).write_text(content)
    record_adaptations(provenance)
    for name in outputs:
        provenance["files"][name] = {
            "sha256": digest(ROOT / name),
            "source": "Generated from locked task templates and budgets.",
        }
    write(ROOT / "provenance.json", provenance)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("generate")
    render.add_argument("--check", action="store_true")
    commands.add_parser("check")
    args = parser.parse_args(argv)
    if args.command == "generate":
        generate(args.check)
    else:
        generate(check=True)
        verify_sources(ROOT)
        from tasks.dualbrain_harness_task_n.environment import verify_runtime

        verify_runtime(ROOT)
        print("CUA sources and declared runtime identity verified; containers/services not checked")


if __name__ == "__main__":
    main()
