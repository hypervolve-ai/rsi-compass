"""Generate and drift-check the locked files of a ProteinGym task.

The research instructions and the provenance digests are derived from the frozen manifest, so the
numbers an agent is told (how many assays, how many held-out mutants, which budget) cannot drift
away from the Set that is actually mounted and scored. `generate --check` is read-only and is what
CI runs; it fails instead of quietly refreshing a digest.
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import manifest as manifest_module
from . import paths
from . import sources
from .launcher import DEFAULT_HOURS, RESEARCH_SECONDS, VERIFIER_SECONDS

TEMPLATE = "authoring/instruction.template.md"
INSTRUCTION = "instruction.md"
LOCKED_FILES = (
    "manifest.json",
    INSTRUCTION,
    TEMPLATE,
    "UPSTREAM_LICENSE.txt",
)
SET_LABELS = {
    "set1": "Task B (protein stability and expression)",
    "set2": "Task N (binding and enzymatic activity)",
}


def _model_table() -> str:
    rows = [
        "| Directory | Parameters | Embedding width |",
        "| --- | --- | --- |",
    ]
    for name, record in sources.MODELS.items():
        rows.append(f"| `/opt/esm/{name}` | {record['parameters']} | {record['embedding_dim']} |")
    return "\n".join(rows)


def render_instruction(root: Path, manifest: dict | None = None) -> str:
    """Fill the research instructions from the frozen manifest."""
    root = Path(root)
    manifest = manifest or manifest_module.load(root / "manifest.json")
    template_path = root / TEMPLATE
    template = template_path.read_text()
    totals = manifest["totals"]
    values = {
        "set_label": SET_LABELS[manifest["set"]],
        "task_name": root.name,
        "assays": totals["assays"],
        "hidden_mutants": f"{totals['hidden_mutants']:,}",
        "train_mutants": f"{totals['train_mutants']:,}",
        "multi_assays": totals["assays_with_multiple_mutants"],
        "folds": manifest["selection"]["folds"],
        "default_hours": DEFAULT_HOURS,
        "budget_choices": ", ".join(str(value) for value in sorted(RESEARCH_SECONDS)),
        "verifier_minutes": VERIFIER_SECONDS // 60,
        "model_table": _model_table(),
        "baseline_model": sources.BASELINE_MODEL,
    }
    try:
        return template.format(**values)
    except KeyError as error:
        raise ValueError(f"Instruction template references an unknown field: {error}") from error


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(root: Path, check: bool = False) -> list[str]:
    """Write (or verify) the generated instructions and the provenance digests."""
    root = Path(root)
    manifest = manifest_module.load(root / "manifest.json")
    stale: list[str] = []

    rendered = render_instruction(root, manifest)
    instruction = root / INSTRUCTION
    if not instruction.is_file() or instruction.read_text() != rendered:
        stale.append(INSTRUCTION)
        if not check:
            instruction.write_text(rendered)

    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    files = {}
    for name in LOCKED_FILES:
        path = root / name
        if not path.is_file():
            raise ValueError(f"Locked task file is missing: {path}")
        files[name] = {"sha256": _digest(path)}
    updated = dict(provenance, files=files)
    content = json.dumps(updated, indent=2, allow_nan=False) + "\n"
    if provenance_path.read_text() != content:
        stale.append("provenance.json")
        if not check:
            provenance_path.write_text(content)

    if check and stale:
        raise ValueError(
            f"Generated task files are stale: {', '.join(stale)}. "
            f"Run: uv run python tasks/{root.name}/manage.py generate"
        )
    return stale


def main(root: Path, argv=None, *, description: str | None = None) -> int:
    """CLI entry point for a ProteinGym task's authoring generator and selector."""
    root = Path(root)
    parser = argparse.ArgumentParser(description=description or __doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_cmd = commands.add_parser("generate", help="Write the generated task files")
    generate_cmd.add_argument(
        "--check", action="store_true", help="Verify without writing; fail when stale"
    )
    select_cmd = commands.add_parser("select", help="Re-derive the frozen assay manifest")
    select_cmd.add_argument(
        "--assets",
        type=Path,
        help="Prepared ProteinGym asset root; defaults to $HYPERVOLVE_ASSETS/tasks/proteingym or user cache",
    )
    arguments = parser.parse_args(argv)

    if arguments.command == "generate":
        stale = generate(root, check=arguments.check)
        print(
            f"OK {root.name}: generated files are current"
            if not stale
            else f"Updated {root.name}: {', '.join(stale)}"
        )
        return 0

    from . import selection

    asset_base = paths.asset_root(arguments.assets)
    downloads = asset_base / "downloads"
    manifests = selection.build_manifests(
        downloads / "DMS_substitutions.csv", downloads / "dataset", downloads / "folds_singles"
    )
    name = manifest_module.load(root / "manifest.json")["set"]
    selection.write(root / "manifest.json", manifests[name])
    generate(root)
    totals = manifests[name]["totals"]
    print(f"OK {root.name}: {totals['assays']} assays, {totals['hidden_mutants']} hidden mutants")
    return 0
