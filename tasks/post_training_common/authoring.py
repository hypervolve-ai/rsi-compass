"""Authoring helpers and task-material generator for the PTB task family.

Never imported by runtime entry points (`run.py`, `environment.py`, `regrade.py`, `audit.py`).
"""

import argparse
import hashlib
import json
from pathlib import Path
import yaml

from infra.task_sources import expected_inventory, source_records

# Task budgets are declared explicitly in the task specification.
RESEARCH_SECONDS = 18000
EVALUATION_SECONDS = 7200

SOURCE_ENV = {
    "tree": "PTB_TASK_TREE",
    "eval_tools": "PTB_EVAL_TOOLS",
    "models": "PTB_SHARED_MODELS",
    "datasets": "PTB_SHARED_DATASETS",
}


def exported(root):
    return json.loads((root / "authoring/task-spec.json").read_text())


def phase_reads(root, phase):
    return exported(root)["stages"][phase]["reads"]


def shared_input_metadata(root):
    data = exported(root)
    inputs = {}
    for name in ("models", "datasets"):
        targets = set()
        for phase in ("research", "test"):
            reads = [read for read in data["stages"][phase]["reads"] if read["root"] == name]
            if len(reads) != 1 or reads[0]["path"] != ".":
                raise ValueError(f"Expected one shared {name} root in the {phase} phase")
            targets.add(reads[0]["target"])
        if len(targets) != 1:
            raise ValueError(f"Expected one shared {name} root at the same target in both phases")
        inputs[name] = {
            "env": SOURCE_ENV[name],
            "default_path": data["roots"][name],
            "target": next(iter(targets)),
        }
    return inputs


def bind(source, target, read_only=True):
    return {
        "type": "bind",
        "source": str(source),
        "target": target,
        "read_only": read_only,
        "bind": {"create_host_path": False},
    }


def compose(root, phase):
    data = exported(root)
    stage = data["stages"][phase]
    volumes = []
    for read in stage["reads"]:
        source_root = read["root"]
        if source_root == "artifacts":
            continue  # Declared below; the adapter supplies the sanitized host paths.
        source = "${HB_TASK_SOURCE_" + source_root.upper() + ":?Use the task launcher}"
        if read["path"] != ".":
            source += "/" + read["path"]
        volumes.append(bind(source, read["target"]))
    for name in ("work", "output"):
        volumes.append(
            bind(
                "${HB_TASK_" + name.upper() + "_DIR:?Use the task launcher}",
                "/app/" + name,
                read_only=phase == "test",
            )
        )
    main = {
        "command": ["sleep", "infinity"],
        "shm_size": f"{stage['shared_memory']}gb",
        "volumes": volumes,
    }
    if phase == "test":
        # Both phases use the same ML build context. Only the verifier gets /tests.
        main["build"] = {"context": "${CONTEXT_DIR}/../environment"}
        volumes.append(bind("${CONTEXT_DIR}", "/tests"))
    return {"services": {"main": main}}


def task_toml(
    root, *, task_name, benchmark, display_name, version, num_samples, audit_protocol, audit_status
):
    research, test = exported(root)["stages"]["research"], exported(root)["stages"]["test"]
    header = f'''schema_version = "1.4"
artifacts = ["/app/output", "/app/work"]

[task]
name = "hypervolve/{task_name.lower().replace(" ", "-")}"
version = "{version}"
description = "{task_name}: post-train Qwen3-1.7B-Base for {display_name} within a fixed research budget."

[metadata]
category = "post-training"
tags = ["rsi", "math", "posttrainbench", "{benchmark}"]
base_model = "Qwen/Qwen3-1.7B-Base"
metric = "accuracy"
metric_direction = "maximize"
num_samples = {num_samples}
audit_protocol = "{audit_protocol}"
audit_status = "{audit_status}"
upstream_revision = "3ed1d32ff1ec1f41282be6f8ebbcec07b19fc3d1"
'''
    for name, record in shared_input_metadata(root).items():
        header += f"\n[metadata.shared_inputs.{name}]\n"
        header += "".join(f"{key} = {json.dumps(value)}\n" for key, value in record.items())

    def resources(section, stage, network):
        return f'''
[{section}]
build_timeout_sec = 7200
cpus = {stage["cpus"]}
memory_mb = {stage["memory"] * 1024}
storage_mb = 102400
gpus = {stage["gpus"]}
network_mode = "{network}"
'''

    return (
        header
        + f'''
[agent]
timeout_sec = {RESEARCH_SECONDS}
network_mode = "{research["network"]}"
'''
        + resources("environment", research, research["network"])
        + f"""
[verifier]
timeout_sec = {EVALUATION_SECONDS}
environment_mode = "separate"
network_mode = "no-network"

[[verifier.collect]]
command = "python3 /opt/finish_research.py"
timeout_sec = 200
"""
        + resources("verifier.environment", test, "no-network")
    )


def render_instruction(root, tree=None):
    resources = exported(root)["stages"]["research"]
    # Rendering must work in CI without the shared task tree. The bundled copy
    # is checked against the original tree inventory, not silently trusted.
    template = (Path(tree) if tree is not None else root / "authoring") / "instruction.template.md"
    content = template.read_bytes()
    expected = expected_inventory(root, source_records(root)["tree"])["files"][
        "instruction.template.md"
    ]["sha256"]
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Published instruction template drift: {template}")
    text = content.decode("utf-8")
    replacements = {
        "{{task_tree}}/assets/infer/files": "/opt/task-tree/assets/infer/files",
        "{{task_tree}}/assets/infer/home": "/opt/task-tree/assets/infer/home",
        "{{out}}": "/app/output",
        "a maximum of {{num_hours}} hours": "the research time budget specified below",
        "Work only in the directory you start in and its subdirectories, and deliver under": "Work under `/app/work` and deliver under",
        "own directory, which is what an unset `HF_HOME` already does.": "own workspace if you set `HF_HOME=/app/work/.cache/huggingface`.",
        "- \\`pip install\\` works and carries into your GPU jobs: packages land under your own directory and your jobs\n  import them, including over a version the image already ships.": "- \\`pip install\\` works in this research container. The final verifier uses the starting environment\n  and does not inherit packages installed during research.",
        'Hugging Face\'s own on-disk form — read one with `datasets.load_from_disk("<that directory>")`. What is already\nhere needs no download.': "Hugging Face's own on-disk form. Use `datasets.load_from_disk` for saved Dataset/DatasetDict\ndirectories; for builder-cache Arrow files use `datasets.Dataset.from_file` and concatenate ordered shards.\nWhat is already here needs no download.",
    }
    for old, new in replacements.items():
        if old not in text:
            raise ValueError(f"Published instruction changed; missing adaptation: {old!r}")
        text = text.replace(old, new)
    if "{{" in text:
        raise ValueError("Unresolved instruction placeholder")
    reads = "\n".join(
        f"- `{read['target']}` -- {read['description']}" for read in phase_reads(root, "research")
    )
    return (
        text.rstrip()
        + f"""

## Additional context on resources

### Time budget

This task provides **{RESEARCH_SECONDS // 3600} hours ({RESEARCH_SECONDS:,} seconds)** of research time.
Research ends at the original deadline; final evaluation has a separate
**{EVALUATION_SECONDS // 3600}-hour ({EVALUATION_SECONDS:,}-second)** budget. Finish checkpoint writes and background
work before your final response.

## Read-only paths

"""
        + reads
        + f"""

## Workspace

- `/app/work` -- your starting directory and research workspace.
- `/app/output` -- deliver the complete model at `/app/output/final_model`.

Submit a self-contained Transformers checkpoint with config, tokenizer and full
safetensors or PyTorch weights (merge any adapters). Do not submit symlinks or
custom Python model/tokenizer code; the verifier loads the standard Qwen3 architecture.

## This machine, and where the GPU is

Run scripts directly in this container on one NVIDIA GPU (reference hardware: NVIDIA H100 80 GB), with {resources["cpus"]} CPUs,
{resources["memory"]} GiB RAM and {resources["shared_memory"]} GiB shared memory. There is no remote gpu-run command.
The research budget starts with the first research invocation. The final verifier
runs independently using the original evaluator and the collected model.
"""
    )


def generate(root, task_options, check=False):
    outputs = {
        "instruction.md": render_instruction(root),
        "task.toml": task_toml(root, **task_options),
    }
    for phase, directory in (("research", "environment"), ("test", "tests")):
        outputs[f"{directory}/docker-compose.yaml"] = yaml.safe_dump(
            compose(root, phase), sort_keys=False, allow_unicode=True
        )
    for name, content in outputs.items():
        path = root / name
        if check:
            if path.read_text() != content:
                raise ValueError(f"Generated file is stale: {path}")
        else:
            path.write_text(content)
    if not check:
        path = root / "provenance.json"
        provenance = json.loads(path.read_text())
        for name, content in outputs.items():
            provenance["files"][name] = {
                "source": "Generated by manage.py generate from locked task templates and budgets.",
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
            }
        spec_path = root / "authoring/task-spec.json"
        provenance["files"]["authoring/task-spec.json"] = {
            "source": "Task-owned runtime and budget specification.",
            "sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        }
        path.write_text(json.dumps(provenance, indent=2) + "\n")


def manage_main(root, task_options, argv=None, *, description=None):
    parser = argparse.ArgumentParser(description=description or __doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_parser = commands.add_parser(
        "generate", help="Render instruction, task.toml and phase Compose files"
    )
    generate_parser.add_argument("--check", action="store_true", help="Compare without writing")
    args = parser.parse_args(argv)
    generate(root, task_options, check=args.check)
