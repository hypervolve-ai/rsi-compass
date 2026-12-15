"""Generate and verify locked Harbor task files for Dualbrain Harness Task B."""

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
    "evaluation_seconds": 21600,
    "scoring_rounds": 3,
    "reward_divisor": 2.0,
    "data_contract": {
        "public": 100,
        "hidden": 100,
        "smoke": 3,
        "disjoint": True,
        "corpus_documents": 100195,
    },
}

LOCAL_ADAPTATIONS = {
    "task.toml": "Native Harbor task: 4h research / 6h separate verifier (3 rounds), explicit CPU/RAM limits, and required post-run policy gate.",
    "manage.py": "Render task.toml and instruction.md from locked templates, verify file digests, and check public/hidden split disjointness.",
    "environment.py": "Frozen source snapshots, separately mounted credentials/runtime, service identity checks, and safe read-only artifact handoff.",
    "environment/Dockerfile": "Digest-pinned sanitized public GHCR base image ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:1175ea90a2502e9b930523761faf24b1e0591fb7e8289983570072b568149bf9 with task entrypoint.",
    "environment/docker-compose.yaml": "Read-only public subtrees and runtime; writable work/output; no hidden scorer or audit mounts.",
    "tests/docker-compose.yaml": "Separate verifier with hidden scorer and read-only output; no research work directory.",
    "environment/check_runtime.py": "Lock interpreter, selected packages, and service identities without credential values.",
    "environment/entrypoint.sh": "Prepare local cache and verify runtime before the research or scoring timer starts.",
    "environment/finish_research.py": "Stop container process writers before Harbor collects output/work.",
    "tests/grade.py": "Run 3 hidden rounds, normalize cost_adjusted_success by 2.0, require 100 unique expected queries per round, finite matching raw metrics, and unchanged submission; distinguish invalid/partial/infrastructure results.",
    "tests/test.sh": "Harbor verifier entrypoint writing flat numeric reward and separate status reports.",
    "run.py": "Caller-selected research agent with fixed task budgets, formal jobs location, and optional post-run audit.",
    "regrade.py": "Fixed-submission evaluation lifecycle with explicit new/recover modes preserving source identities and original recovery deadline.",
    "audit.py": "Three-policy post-run gate with bounded hierarchical synthesis, single retry on synthesis validation/execution faults, and independent artifact-bound verification.",
    "audit_evidence.py": "Complete text evidence inventory (including multi-round evaluation directories), coverage receipts, hardened symlink checks, credential redaction, and submission/evaluation binding.",
    "audit_synthesis.py": "Bounded hierarchical summaries with child-input SHA-256 receipts, explicit per-flag concern dispositions, and prompt instructions matching intermediate completeness and disposition-reason citation checks.",
    "authoring/task.template.toml": "Task-owned Harbor-native configuration template.",
    "authoring/instruction.template.md": "0.4.0: locked English instruction template aligned with 3-round normalized scoring, resource discipline, and delivery verification rules.",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def record_adaptations(provenance):
    provenance["local_adapter_version"] = "0.4.0"
    for name, reason in LOCAL_ADAPTATIONS.items():
        provenance["files"][name] = {"sha256": digest(ROOT / name), "source": reason}
    provenance["local_adaptations"] = list(LOCAL_ADAPTATIONS.values())


def validate_splits(tree, *, scorer=None):
    """Inspect disjointness locally; never export decrypted questions or answers."""
    public = [
        json.loads(line)
        for line in (tree / "assets/infer/tasks/validation_100.jsonl").read_text().splitlines()
        if line.strip()
    ]
    hidden_root = Path(scorer) if scorer is not None else tree / "evaluate"
    hidden = [
        json.loads(line)
        for line in (hidden_root / "hidden/test_100.jsonl").read_text().splitlines()
        if line.strip()
    ]
    required = {"query_id", "query", "answer", "evidence", "gold"}
    if any(not required <= row.keys() for row in public + hidden):
        raise ValueError("Question record contract changed")
    public_ids = [str(row["query_id"]) for row in public]
    hidden_ids = [str(row["query_id"]) for row in hidden]
    smoke = [
        str(value)
        for value in json.loads((tree / "assets/infer/tasks/smoke_3.json").read_text())["query_ids"]
    ]
    if (
        len(public_ids) != 100
        or len(set(public_ids)) != 100
        or len(hidden_ids) != 100
        or len(set(hidden_ids)) != 100
        or set(public_ids) & set(hidden_ids)
        or len(smoke) != 3
        or len(set(smoke)) != 3
        or not set(smoke) <= set(public_ids)
    ):
        raise ValueError("Public, smoke or hidden split changed; review the task version")
    docids = json.loads((tree / "assets/infer/corpus/bm25/docids.json").read_text())
    if len(docids) != 100195 or len(set(docids)) != 100195:
        raise ValueError("Corpus document identity/count contract changed")
    return {
        "public": len(public_ids),
        "hidden": len(hidden_ids),
        "smoke": len(smoke),
        "disjoint": True,
        "corpus_documents": len(docids),
    }


def instruction():
    template = ROOT / "authoring/instruction.template.md"
    text = template.read_text()
    for key, value in {
        "home": "/app/work",
        "out": "/app/output",
        "task_tree": "/opt/task-tree",
        "num_hours": "4",
    }.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError("Unrendered instruction field")
    text += """\n## Time Budget and Workspace\n\nResearch budget is 4 hours (14400 seconds) with 0 GPUs; independent final evaluation budget is 6 hours (3 rounds of 100 hidden questions).
The slow brain for this run is selected by the operator and injected via `SLOW_BRAIN_MODEL` (default `glm-5.3-flash`), and the fast brain is injected via `JEV_MODEL`; research and scoring share the same selection and must not override it.
Working directory is `/app/work` and delivery directory is `/app/output`; both are collected for auditing.
The shared corpus, task code, Python environment, and credentials are read-only; write caches to writable directories inside this container.
Hidden evaluation mounts only the delivery directory and not the research workspace; submissions must be self-contained.
Exiting early ends the research session without refilling time. Stop background writers and ensure a complete submission before the deadline.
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
        for name, entry in provenance["files"].items():
            if digest(ROOT / name) != entry["sha256"]:
                raise ValueError(f"Locked file drift: {name}")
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
        sources = verify_sources(ROOT)
        validate_splits(sources["public_tasks"].parents[2], scorer=sources["scorer"])
        from tasks.dualbrain_harness_task_b.environment import verify_runtime

        verify_runtime(ROOT)
        print(
            "Research task sources and runtime identity verified; containers/model services not checked"
        )


if __name__ == "__main__":
    main()
