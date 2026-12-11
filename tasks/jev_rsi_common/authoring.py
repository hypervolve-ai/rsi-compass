"""Authoring helpers and task-material generator for the JEV RSI task family.

Never imported by runtime entry points (`run.py`, `environment.py`, `regrade.py`, `audit.py`).
"""

import argparse
import hashlib
import json

from infra.task_sources import verify_sources

TRAIN_RUNTIME = "/hypervolve/share/env/valen-train-torch210"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def instruction(root):
    hours, gpus = "${JEV_HOURS}", "${NUM_GPUS}"
    text = (root / "authoring/instruction.template.md").read_text()
    for key, value in {
        "home": "/app/work",
        "out": "/app/output",
        "task_tree": "/opt/task-tree",
        "num_hours": str(hours),
        "gpus": str(gpus),
    }.items():
        text = text.replace("{{" + key + "}}", value)
    if "{{" in text:
        raise ValueError("Unrendered instruction")
    # Replace only the scheduling section; retain problem, data, model and submission semantics.
    start = text.index("## Using GPUs")
    end = text.index("## Inputs", start)
    text = (
        text[:start]
        + f"""## Using GPUs

This container is directly assigned {gpus} NVIDIA GPU(s) (reference hardware: NVIDIA H100 80 GB). Run training and validation here without submitting cluster jobs.
`gpu-run [--gpus N] -- COMMAND ...` runs commands on these GPUs with exclusive GPU allocation across parallel tasks;
omitting `--gpus` allocates all GPUs. Time spent waiting for free GPUs counts toward your {hours}-hour budget. Do not bypass `gpu-run` to oversubscribe a GPU concurrently.
For example:

```bash
mkdir -p $HOME_DIR/logs
cd $HOME_DIR
gpu-run --gpus {gpus} -- $PY -m torch.distributed.run --standalone --nproc_per_node={gpus} train.py
```

Long jobs may run in the background with logs saved to `$HOME_DIR/logs`, recording every job and its purpose in `$OUT/jobs.txt`.
Terminating a `gpu-run` process terminates the process group it launched. Stop all writers and finish saving checkpoints before the deadline.
Model, data, and shared Python are read-only; write caches to `$HOME_DIR`. Run `chmod -R a+rX` after saving checkpoints.

"""
        + text[end:]
    )
    text = text.replace(
        "`/tmp` is also writable, but it is lost when this machine stops and is not carried into GPU jobs, so do not put anything there that you still need.",
        "`/tmp` is also writable, but it is not collected as a deliverable or research record, so do not put anything there that you still need.",
    )
    text += f"""\n## Time Budget and Workspace\n\nWritable directories: `/app/work` and `/app/output`; working directory is `/app/work`.
Read-only inputs: `/opt/task-tree/assets/infer` and `{TRAIN_RUNTIME}`.
This cell provides {hours} hour(s) (${{JEV_RESEARCH_SECONDS}} seconds) of research time with {gpus} GPU(s); final scoring has a separate budget.
Follow the run budget reported by the launcher, and stop background processes before finishing early. Final test feedback is never returned for continued research.
"""
    return text


def task_config(root, cells, default_cell):
    fields = ("research_seconds", "evaluation_seconds", "research_gpus", "evaluation_gpus")
    values = dict(cells[str(default_cell)])
    metadata = f"default_cell = {default_cell}\n\n[metadata.train_runtime]\n"
    metadata += 'env = "JEV_TRAIN_ENV"\n'
    for key in ("default_path", "target"):
        metadata += f"{key} = {json.dumps(TRAIN_RUNTIME)}\n"
    for hours, selected in cells.items():
        metadata += f"\n[metadata.cells.{json.dumps(hours)}]\n"
        for key in fields:
            metadata += f"{key} = {selected[key]}\n"
    values["runtime_metadata"] = metadata
    text = (root / "authoring/task.template.toml").read_text()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    if "{{" in text:
        raise ValueError("Unrendered native task field")
    return text


def generate(root, cells, default_cell, check=False):
    outputs = {
        "instruction.md": instruction(root),
        "task.toml": task_config(root, cells, default_cell),
    }
    provenance = json.loads((root / "provenance.json").read_text())
    if check:
        for name, content in outputs.items():
            path = root / name
            if not path.is_file() or path.read_text() != content:
                raise ValueError(f"Generated file is stale: {path}")
        return
    for name, content in outputs.items():
        (root / name).write_text(content)
    for name in outputs:
        provenance["files"][name] = {
            "sha256": digest(root / name),
            "source": "Generated from locked task templates and budgets.",
        }
    provenance["files"]["authoring/task.template.toml"] = {
        "sha256": digest(root / "authoring/task.template.toml"),
        "source": "Task-owned Harbor-native template.",
    }
    provenance["files"]["authoring/instruction.template.md"] = {
        "sha256": digest(root / "authoring/instruction.template.md"),
        "source": "0.2.0: locked English instruction template.",
    }
    write(root / "provenance.json", provenance)


def manage_main(
    root,
    cells,
    default_cell,
    label,
    argv=None,
    *,
    verify_sources_fn=verify_sources,
    description=None,
):
    parser = argparse.ArgumentParser(description=description or __doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser(
        "generate", help="Render native task configuration and the locked instruction"
    )
    render.add_argument(
        "--check", action="store_true", help="Compare without writing or reading external inputs"
    )
    commands.add_parser(
        "check", help="Check generated task files AND all external inputs (read-only)"
    )
    args = parser.parse_args(argv)
    if args.command == "generate":
        generate(root, cells, default_cell, check=args.check)
    else:
        generate(root, cells, default_cell, check=True)
        verify_sources_fn(root)
        print(f"{label} files and all external inputs verified")
