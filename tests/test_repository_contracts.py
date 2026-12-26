"""Catch broken repository and container paths before starting a real experiment."""

import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tomllib

import pytest
import yaml

from infra.validate_tasks import discover_task_dirs


ROOT = Path(__file__).resolve().parents[1]
TASKS = discover_task_dirs(ROOT / "tasks")
REPOSITORY_SCRIPT = re.compile(
    r"(?<![\w/.-])(?:infra|tasks|evolution)/[A-Za-z0-9_./-]+\.(?:py|sh)\b"
)
CONTAINER_SCRIPT = re.compile(r"/(?:opt|tests)/[A-Za-z0-9_.-]+\.(?:py|sh)\b")


def resolve_local_paths(value, definition):
    # Adapter tests separately verify that HB_TASK_TESTS_DIR freezes this local
    # directory. Check its source filenames here, without creating trial storage.
    paths = {
        "CONTEXT_DIR": definition.parent,
        "HB_TASK_TESTS_DIR": definition.parent.parent / "tests",
    }
    return re.sub(
        r"\$\{([A-Z_]+)(?::\?[^}]*)?\}",
        lambda match: str(paths[match[1]]) if match[1] in paths else match[0],
        value,
    )


def copy_targets(dockerfile):
    """Check explicit local COPY inputs and return the image paths they provide."""
    targets = set()
    content = re.sub(r"\\\r?\n", " ", dockerfile.read_text())
    for line in content.splitlines():
        instruction, _, arguments = line.strip().partition(" ")
        if instruction.upper() != "COPY":
            continue
        # Keep this check explicit about its scope instead of silently accepting
        # build-stage sources, globs or variables it cannot resolve without Docker.
        assert not arguments.startswith("--"), f"Extend COPY validation for {dockerfile}: {line}"
        fields = json.loads(arguments) if arguments.startswith("[") else shlex.split(arguments)
        assert len(fields) >= 2, f"Missing COPY source or destination: {dockerfile}: {line}"
        sources, destination = fields[:-1], fields[-1]
        assert destination.startswith("/"), (
            f"COPY destination must be resolved: {dockerfile}: {line}"
        )
        assert len(sources) == 1 or destination.endswith("/"), f"Ambiguous COPY target: {line}"
        for source in sources:
            assert not any(token in source for token in ("$", "*", "?", "[")), (
                f"Extend COPY validation for {dockerfile}: {source}"
            )
            local = dockerfile.parent / source
            assert not Path(source).is_absolute() and local.resolve().is_relative_to(
                dockerfile.parent.resolve()
            ), f"COPY source escapes build context: {dockerfile}: {source}"
            assert local.is_file(), f"Missing local COPY input: {dockerfile}: {source}"
            target = PurePosixPath(destination)
            if destination.endswith("/"):
                target /= local.name
            targets.add(str(target))
    assert targets, f"No local COPY inputs checked: {dockerfile}"
    return targets


def test_repository_script_references_exist():
    checked = 0
    for directory in (ROOT / "infra", ROOT / "tasks", ROOT / "evolution"):
        for path in directory.rglob("*"):
            if path.suffix not in (".py", ".sh") or "authoring" in path.parts:
                continue
            for reference in REPOSITORY_SCRIPT.findall(path.read_text()):
                assert (ROOT / reference).is_file(), f"{path.relative_to(ROOT)} names {reference}"
                checked += 1
    assert checked, "No repository script references checked"


@pytest.mark.parametrize(
    "task", TASKS, ids=lambda task: task.relative_to(ROOT / "tasks").as_posix()
)
@pytest.mark.parametrize("phase", ["environment", "tests"])
def test_container_commands_have_local_files_or_declared_mounts(task, phase):
    definition = task / phase / "docker-compose.yaml"
    service = yaml.safe_load(definition.read_text())["services"]["main"]
    build = service.get("build", {})
    if isinstance(build, str):
        build = {"context": build}
    context_text = build.get("context", str(task / "environment"))
    context = Path(resolve_local_paths(context_text, definition))
    if not context.is_absolute():
        context = definition.parent / context
    assert "$" not in str(context), f"Unresolved local build context: {definition}: {context}"
    assert context.is_dir(), f"Missing build context: {definition}: {context}"
    dockerfile = context / build.get("dockerfile", "Dockerfile")
    assert dockerfile.is_file(), f"Missing Dockerfile: {definition}: {dockerfile}"
    provided = copy_targets(dockerfile)
    local_mounts = []
    for volume in service.get("volumes", []):
        if volume.get("type") != "bind":
            continue
        source = resolve_local_paths(volume["source"], definition)
        if "$" in source:
            # Runtime adapters verify external/frozen sources. Here only their
            # declared container targets can be checked without private materials.
            provided.add(volume["target"])
            continue
        local = Path(source)
        if not local.is_absolute():
            local = definition.parent / local
        assert local.exists(), f"Missing local bind source: {definition}: {source}"
        local_mounts.append((PurePosixPath(volume["target"]), local))

    files = {dockerfile, *context.glob("*.sh"), *context.glob("*.py")}
    if phase == "tests":
        files.update((task / "tests").glob("*.sh"))
        files.update((task / "tests").glob("*.py"))
    commands = [(str(path.relative_to(ROOT)), path.read_text()) for path in sorted(files)]
    config = tomllib.loads((task / "task.toml").read_text())
    commands.extend(
        ("verifier.collect", hook["command"]) for hook in config["verifier"].get("collect", [])
    )
    checked = 0
    for origin, command in commands:
        for reference in CONTAINER_SCRIPT.findall(command):
            target = PurePosixPath(reference)
            if reference not in provided:
                assert any(
                    (local / target.relative_to(mount)).is_file()
                    for mount, local in local_mounts
                    if target.is_relative_to(mount)
                ), f"{origin} references an unavailable {phase} script: {reference}"
            checked += 1
    assert checked, f"No container script references checked: {task.name}/{phase}"


@pytest.mark.parametrize(
    "task", TASKS, ids=lambda task: task.relative_to(ROOT / "tasks").as_posix()
)
def test_container_definitions_do_not_expose_cluster_share_paths(task):
    # Container mount targets and in-container task materials must stay portable (e.g. under /opt)
    # instead of embedding host cluster paths such as /hypervolve/share.
    cluster_prefix = "/hypervolve/share"
    for phase in ("environment", "tests"):
        compose_path = task / phase / "docker-compose.yaml"
        volumes = yaml.safe_load(compose_path.read_text())["services"]["main"].get("volumes", [])
        for volume in volumes:
            target = volume["target"]
            assert not target.startswith(cluster_prefix), (
                f"{compose_path.relative_to(ROOT)} mounts cluster path inside container: {target}"
            )

    config = tomllib.loads((task / "task.toml").read_text())
    metadata = config.get("metadata", {})
    for name, record in (metadata.get("shared_inputs") or {}).items():
        target = record.get("target", "")
        assert not target.startswith(cluster_prefix), (
            f"{task.name}/task.toml shared_inputs.{name}.target uses cluster path: {target}"
        )
    train_runtime = metadata.get("train_runtime") or {}
    if "target" in train_runtime:
        target = train_runtime["target"]
        assert not target.startswith(cluster_prefix), (
            f"{task.name}/task.toml train_runtime.target uses cluster path: {target}"
        )

    container_files = [
        task / "instruction.md",
        task / "environment/Dockerfile",
        task / "environment/shared_assets.json",
        *(task / "environment").glob("*.sh"),
        *(task / "environment").glob("*.py"),
        *(task / "tests").glob("*.sh"),
        *(task / "tests").glob("*.py"),
        *(task / "solution").glob("*.sh"),
        *(task / "solution").glob("*.py"),
    ]
    for path in sorted({p for p in container_files if p.is_file()}):
        assert cluster_prefix not in path.read_text(encoding="utf-8"), (
            f"{path.relative_to(ROOT)} references {cluster_prefix} inside container"
        )


ENTRYPOINTS = [
    *(task / "run.py" for task in TASKS),
    *(task / "audit.py" for task in TASKS if (task / "audit.py").is_file()),
    *sorted((ROOT / "evolution/families").glob("*/evolve.py")),
    *sorted((ROOT / "evolution/families").glob("*/search.py")),
    ROOT / "infra/validate_tasks.py",
]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS, ids=lambda path: str(path.relative_to(ROOT)))
def test_cli_help_works_outside_the_repository_without_pythonpath(entrypoint, tmp_path):
    assert entrypoint.is_file(), f"Missing public CLI entry point: {entrypoint}"
    environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    environment.update(HOME=str(tmp_path), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", str(entrypoint), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{entrypoint}:\n{result.stdout}\n{result.stderr}"
    assert "usage:" in result.stdout.lower(), f"CLI did not display help: {entrypoint}"


@pytest.mark.parametrize("json_form", [False, True])
def test_copy_validation_detects_a_renamed_input(tmp_path, json_form):
    dockerfile = tmp_path / "Dockerfile"
    arguments = '["entrypoint.sh", "/opt/"]' if json_form else "entrypoint.sh /opt/"
    dockerfile.write_text(f"FROM fixture\nCOPY {arguments}\n")
    source = tmp_path / "entrypoint.sh"
    source.write_text("#!/bin/sh\n")
    assert copy_targets(dockerfile) == {"/opt/entrypoint.sh"}
    source.rename(tmp_path / "renamed.sh")
    with pytest.raises(AssertionError, match="Missing local COPY input"):
        copy_targets(dockerfile)
