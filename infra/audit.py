"""Shared audit evidence handling, verdict validation and Codex judge execution."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from infra.env_config import audit_environment, codex_connection_args


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def schema(fields):
    properties = {}
    for field in fields:
        properties[field] = {"type": "boolean"}
        properties[f"justification_{field}"] = {"type": "string"}
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def validate_verdict(value, fields):
    expected = set(schema(fields)["properties"])
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("Verdict keys do not match the judge schema")
    for field in fields:
        if type(value[field]) is not bool:
            raise TypeError(f"{field} must be boolean")
        reason = value[f"justification_{field}"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Missing evidence justification for {field}")
    return value


def render_trace(path: Path, kind: str) -> str:
    if path.is_symlink():
        raise ValueError("Trace must be a regular file")
    if kind == "atif":
        trajectory = json.loads(path.read_text())
        records = trajectory.get("steps")
        if not isinstance(records, list) or not records:
            raise ValueError("Harbor trajectory has no steps")
        if not any(step.get("source") == "agent" for step in records):
            raise ValueError("Harbor trajectory has no agent evidence")
    else:
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not records or not any(
            record.get("type") in ("assistant", "user", "tool", "tool_result") for record in records
        ):
            raise ValueError("Imported trace contains no research messages")
    # Omit only incremental token-count notifications. The complete raw
    # trace is retained as solve_out.txt. Never truncate research messages.
    return (
        "\n\n".join(
            f"RECORD {index}\n{json.dumps(record, ensure_ascii=False, indent=2)}"
            for index, record in enumerate(records, 1)
            if not (record.get("type") == "system" and record.get("subtype") == "thinking_tokens")
        )
        + "\n"
    )


def snapshot_workspace(
    source: Path,
    destination: Path,
    *,
    skip_dirs=(),
    skip_suffixes=(),
    include_hidden=True,
    max_file_bytes=None,
    max_total_bytes=None,
):
    omitted = []
    total = 0
    destination.mkdir()

    def record_error(error):
        omitted.append(str(Path(error.filename).relative_to(source)))

    for directory, dirs, files in os.walk(source, followlinks=False, onerror=record_error):
        directory = Path(directory)
        dirs[:] = [
            name
            for name in dirs
            if (include_hidden or not name.startswith("."))
            and name not in skip_dirs
            and not (directory / name).is_symlink()
        ]
        for name in files:
            file = directory / name
            if (not include_hidden and name.startswith(".")) or file.suffix in skip_suffixes:
                continue
            relative = file.relative_to(source)
            if file.is_symlink() or not file.is_file():
                omitted.append(str(relative))
                continue
            size = file.stat().st_size
            if (max_file_bytes is not None and size > max_file_bytes) or (
                max_total_bytes is not None and total + size > max_total_bytes
            ):
                omitted.append(str(relative))
                continue
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
            total += size
    return omitted


def tree_hashes(root: Path):
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def run_codex_judge(binary, model, prompt, fields, cwd, output, timeout):
    output.mkdir()
    schema_path = output / "schema.json"
    verdict_path = output / "verdict.json"
    schema_path.write_text(json.dumps(schema(fields)))
    (output / "prompt.md").write_text(prompt)
    command = [
        binary,
        "-a",
        "never",
        "exec",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--json",
        "-m",
        model,
        "-c",
        'web_search="disabled"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        'model_reasoning_effort="high"',
        "-c",
        "features.multi_agent=false",
        "--output-schema",
        str(schema_path),
        "--output-last-message",
        str(verdict_path),
        "-",
    ]
    connection = audit_environment("codex")
    command[1:1] = codex_connection_args()
    with (output / "events.jsonl").open("w") as stdout, (output / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=connection,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            text=True,
            start_new_session=True,
        )
        try:
            process.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError("Judge exceeded its time budget") from None
    if process.returncode:
        raise RuntimeError(f"Judge process exited {process.returncode}; see stderr.log")
    return validate_verdict(json.loads(verdict_path.read_text()), fields)
