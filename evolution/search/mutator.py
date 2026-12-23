"""Isolated CPU Harbor container mutator for closed-loop outer evolution.

Reuses the network-isolated ``EvolutionEnvironment``, Unix-socket ``model_gateway``, offline CLI
pre-warming, and ``finish_research.py`` writer cleanup from ``evolution/skills_evolve/`` while
supporting:

- Fixed mutators (``inherit=False``, as in ``hill_climb``) with lineage history.
- Self-referential inherited mutators (``inherit=True``, as in ``hyperagent`` / DGM-H): the
  mutation container loads the parent node's frozen ``ExperienceSpec`` and renders the parent
  node's editable ``improve.md`` template, alongside a read-only ``/archive`` mount exposing the
  bounded archive of prior nodes' genomes and compacted evaluation summaries (never audits or
  held-out Task N materials).
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task

from evolution.search.algorithm import ARCHIVE_LINES, Context
from evolution.search.genome import (
    EXPERIENCE_DIR,
    IMPROVE_FILE,
    _make_writable,
    has_experience_files,
    render_template,
)
from evolution.search.store import EVALUATED, EVALUATING, FAILED, INVALID, PENDING, REJECTED, Node
from evolution.skills_evolve.environment import EvolutionEnvironment, EvolutionTaskMixin
from evolution.skills_evolve.evidence import MAX_EVIDENCE
from evolution.skills_evolve.model_relay import REMOTE_PROXY, model_gateway, prepare_offline_cli
from evolution.skills_evolve.runner import DEFAULT_IMAGE, extract_secrets, harbor_subprocess_env
from evolution.skills_evolve.runtime import trial_in
from infra.agent_runtime import write_identity
from infra.task_environment import TaskEnvironmentMixin, read_runtime_receipt_dir
from infra.task_launcher import (
    apply_environment_override,
    merge_environment_kwargs,
    validate_environment_import_path,
)

__all__ = [
    "ARCHIVE_MAX_BYTES",
    "IsolatedContainerMutator",
    "SearchEvolutionEnvironment",
    "SearchEvolutionTaskMixin",
    "build_archive_snapshot",
    "build_mutation_task",
    "format_archive",
    "format_history",
]

ARCHIVE_MAX_BYTES = 16 * 1024**2
_NOTE_CHARS = 200
_SUMMARY_FILES = (
    "status.json",
    "reward.json",
    "metrics.json",
    "sample_summary.json",
    "board_summary.json",
    "assay_summary.json",
)
_FINISH_RESEARCH = Path(__file__).resolve().parents[1] / "skills_evolve/finish_research.py"
_COLLECTION_RECEIPT = "skills-evolve-collection.json"
_NORMALIZE_OUTPUT_MODES_SCRIPT = (
    "import os, stat\n"
    "root = '/app/output'\n"
    "if os.path.isdir(root) and not os.path.islink(root):\n"
    "    os.chmod(root, stat.S_IMODE(os.lstat(root).st_mode) | 0o700)\n"
    "    for current, dirs, files in os.walk(root, topdown=True, followlinks=False):\n"
    "        for name in dirs:\n"
    "            path = os.path.join(current, name)\n"
    "            if not os.path.islink(path):\n"
    "                os.chmod(path, stat.S_IMODE(os.lstat(path).st_mode) | 0o700)\n"
    "        for name in files:\n"
    "            path = os.path.join(current, name)\n"
    "            if not os.path.islink(path):\n"
    "                os.chmod(path, stat.S_IMODE(os.lstat(path).st_mode) | 0o600)\n"
)
_NORMALIZE_OUTPUT_MODES_CMD = f"python3 -c {shlex.quote(_NORMALIZE_OUTPUT_MODES_SCRIPT)}"


def _artifact_download_error(trial: Path) -> str | None:
    """Return an error message if Harbor recorded a failed /app/output artifact download."""
    manifest_path = trial / "artifacts/manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return f"failed to read artifact manifest: {error}"
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if isinstance(entry, dict) and entry.get("source") == "/app/output":
            status = entry.get("status")
            if status != "ok":
                return f"failed to download /app/output artifacts (status={status!r})"
    return None


class SearchEvolutionTaskMixin(EvolutionTaskMixin):
    """Backend-agnostic isolation and output-mode normalization for search mutation turns."""

    async def _check_runtime(self, report_dir):
        await super()._check_runtime(report_dir)
        record = read_runtime_receipt_dir(report_dir, phase=self.phase)
        if record is None:
            raise RuntimeError("Missing runtime environment receipt")
        mounts = {mount["target"]: mount for mount in record["mounts"]}
        if "/archive" in mounts and mounts["/archive"].get("read_only") is not True:
            raise RuntimeError("Evolution archive must be mounted read-only: /archive")

    async def _collect_research(self):
        result = await super()._collect_research()
        if result.return_code != 0:
            return result
        # Agents copying directories from read-only /archive or /evidence with cp -a preserve
        # 0555 modes; ensure owner-writable bits on regular entries before host-side download
        # extracts the archive as a non-root user.
        chmod_result = await super(TaskEnvironmentMixin, self).exec(
            command=_NORMALIZE_OUTPUT_MODES_CMD, timeout_sec=60, user="root"
        )
        if chmod_result.return_code != 0:
            receipt = self.trial_paths.trial_dir / "environment/research/collection.json"
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.write_text(
                json.dumps(
                    {
                        "completed": False,
                        "return_code": chmod_result.return_code,
                        "stage": "normalize_output_modes",
                    },
                    indent=2,
                )
                + "\n"
            )
            return chmod_result
        return result


class SearchEvolutionEnvironment(SearchEvolutionTaskMixin, EvolutionEnvironment):
    """EvolutionEnvironment that also enforces read-only mounting of ``/archive`` when present."""


def _fmt_reward(value: float | None) -> str:
    return "no reward" if value is None else f"reward {value:.4f}"


def format_history(store, node: Node) -> str:
    """Format the merged ancestor lineage of ``node`` from root to parent(s), oldest first."""
    ancestors: dict[int, Node] = {}
    for parent_id in node.parents:
        current = store.fetch_node(parent_id)
        while True:
            ancestors.setdefault(current.id, current)
            if not current.parents:
                break
            current = store.fetch_node(current.parents[0])
    lines = []
    for ancestor in [ancestors[key] for key in sorted(ancestors)]:
        note = " ".join((ancestor.fields.get("note") or "baseline / no note").split())
        lines.append(f"- node {ancestor.id}: {_fmt_reward(ancestor.reward)}. {note}")
    return "\n".join(lines) if lines else "- none"


def format_archive(store, node: Node, *, max_lines: int = ARCHIVE_LINES) -> str:
    """Format a bounded summary of top-scoring and most recent archive nodes."""
    others = [other for other in store.fetch_nodes() if other.id != node.id]
    if not others:
        return "- no prior nodes"

    scored = [other for other in others if other.status == EVALUATED and other.reward is not None]
    leaders = sorted(scored, key=lambda other: (other.reward, -other.id), reverse=True)[
        : max(1, max_lines // 2)
    ]
    shown = {other.id for other in leaders}
    for other in reversed(others):
        if len(shown) >= max_lines:
            break
        shown.add(other.id)

    lines = []
    for other in [candidate for candidate in others if candidate.id in shown]:
        parents = ", ".join(str(pid) for pid in other.parents)
        head = f"- node {other.id}" + (f" (from {parents})" if parents else " (root)")
        if other.status == REJECTED:
            outcome = f"rejected: {other.fields.get('reason') or 'invalid'}"
        elif other.status in (PENDING, EVALUATING):
            outcome = "in progress"
        elif other.status == FAILED:
            outcome = "evaluation failed"
        elif other.status == INVALID:
            outcome = "invalid submission (no reward)"
        else:
            outcome = _fmt_reward(other.reward)
        changed = other.fields.get("changed") or []
        note = " ".join((other.fields.get("note") or "").split())
        if len(note) > _NOTE_CHARS:
            note = note[:_NOTE_CHARS].rstrip() + "..."
        parts = [f"{head}: {outcome}"]
        if changed:
            parts.append("changed " + ", ".join(changed[:8]))
        if note:
            parts.append(note)
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def build_archive_snapshot(
    store,
    destination: Path,
    *,
    exclude_node_id: int,
    secrets: tuple[str, ...] = (),
    max_bytes: int = ARCHIVE_MAX_BYTES,
    archive_summary_fn: Callable[[Path, Path], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Create a bounded, redacted, read-only archive snapshot for full-archive mutators.

    Includes ``nodes.json`` plus prior nodes' genomes and compact evaluation summaries (never
    audits, weights, or raw trajectories beyond the parent's dedicated ``/evidence`` mount).
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    all_nodes = [node for node in store.fetch_nodes() if node.id != exclude_node_id]

    def redact(text: str) -> str:
        for secret in secrets:
            if secret:
                text = text.replace(secret, "[REDACTED]")
        return text

    summary_rows = []
    for node in all_nodes:
        row = asdict(node)
        row.pop("genome_dir", None)
        row.pop("eval_dir", None)
        fields = dict(row.get("fields") or {})
        fields.pop("experience", None)
        row["fields"] = fields
        summary_rows.append(row)

    nodes_text = redact(json.dumps(summary_rows, indent=2, sort_keys=True) + "\n")
    (destination / "nodes.json").write_text(nodes_text, encoding="utf-8")
    used_bytes = len(nodes_text.encode("utf-8"))

    # Prioritize highest-scoring nodes first, then newest nodes, under the shared archive byte cap.
    scored = sorted(
        [n for n in all_nodes if n.status == EVALUATED and n.reward is not None],
        key=lambda n: (n.reward, -n.id),
        reverse=True,
    )
    ordered_ids: list[int] = []
    seen: set[int] = set()
    for node in [*scored, *reversed(all_nodes)]:
        if node.id not in seen:
            seen.add(node.id)
            ordered_ids.append(node.id)
    by_id = {node.id: node for node in all_nodes}

    copied_nodes: list[int] = []
    for nid in ordered_ids:
        node = by_id[nid]
        if not node.genome_dir:
            continue
        genome_src = Path(node.genome_dir)
        if not genome_src.is_dir():
            continue
        node_dest = destination / "nodes" / str(nid)
        copied_any = False

        for src in sorted(genome_src.rglob("*")):
            if src.is_symlink() or not src.is_file():
                continue
            try:
                text = redact(src.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
            size = len(text.encode("utf-8"))
            if used_bytes + size > max_bytes:
                continue
            rel = src.relative_to(genome_src)
            target = node_dest / "genome" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            used_bytes += size
            copied_any = True

        # Copy compact evaluation summary files from the node's primary trial (if any).
        primary_trial = node.fields.get("primary_trial")
        primary_eval = node.fields.get("primary_evaluation")
        if primary_trial:
            eval_root = (
                Path(primary_trial) / primary_eval
                if primary_eval
                else Path(primary_trial) / "verifier"
            )
            if eval_root.is_dir():
                copied_eval_names: set[str] = set()
                for fname in _SUMMARY_FILES:
                    candidate = eval_root / fname
                    if candidate.is_symlink() or not candidate.is_file():
                        continue
                    if candidate.stat().st_size > 256 * 1024:
                        continue
                    try:
                        text = redact(candidate.read_text(encoding="utf-8"))
                    except (OSError, UnicodeDecodeError):
                        continue
                    size = len(text.encode("utf-8"))
                    if used_bytes + size > max_bytes:
                        continue
                    target = node_dest / "evaluation" / fname
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text, encoding="utf-8")
                    used_bytes += size
                    copied_eval_names.add(fname)
                    copied_any = True

                if archive_summary_fn is not None:
                    try:
                        derived_files = archive_summary_fn(Path(primary_trial), eval_root) or {}
                    except (OSError, ValueError):
                        derived_files = {}
                    for fname, raw_text in sorted(derived_files.items()):
                        if (
                            not isinstance(fname, str)
                            or not fname
                            or fname.startswith(".")
                            or "/" in fname
                            or "\\" in fname
                            or fname in copied_eval_names
                            or not isinstance(raw_text, str)
                        ):
                            continue
                        text = redact(raw_text)
                        size = len(text.encode("utf-8"))
                        if size > 256 * 1024 or used_bytes + size > max_bytes:
                            continue
                        target = node_dest / "evaluation" / fname
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(text, encoding="utf-8")
                        used_bytes += size
                        copied_eval_names.add(fname)
                        copied_any = True

        if copied_any:
            copied_nodes.append(nid)

    for path in destination.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    destination.chmod(0o555)
    return {"node_count": len(all_nodes), "copied_nodes": copied_nodes, "bytes": used_bytes}


def build_mutation_task(
    folder: Path,
    image: str,
    seconds: int,
    *,
    instruction: str,
    parent_genome: Path,
    allow_improve_md: bool,
) -> None:
    """Build a Harbor CPU-only mutation task seeded with the parent's genome under /app/output."""
    if not instruction.strip():
        raise ValueError("Mutation instruction must not be empty")
    if not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("Evolution image must be pinned by digest")
    folder = Path(folder)
    env_dir = folder / "environment"
    env_dir.mkdir(parents=True, exist_ok=False)

    copy_lines: list[str] = []
    if has_experience_files(parent_genome):
        seed_dest = env_dir / "seed_experience"
        shutil.copytree(parent_genome / EXPERIENCE_DIR, seed_dest, symlinks=False)
        _make_writable(seed_dest)
        copy_lines.append("COPY seed_experience /app/output/experience")
        copy_lines.append("RUN chmod -R a+rwX /app/output/experience")

    parent_improve = Path(parent_genome) / IMPROVE_FILE
    if allow_improve_md and parent_improve.is_file():
        improve_dest = env_dir / IMPROVE_FILE
        shutil.copyfile(parent_improve, improve_dest)
        improve_dest.chmod(0o644)
        copy_lines.append(f"COPY {IMPROVE_FILE} /app/output/{IMPROVE_FILE}")
        copy_lines.append(f"RUN chmod a+rw /app/output/{IMPROVE_FILE}")

    seed_block = ("\n".join(copy_lines) + "\n") if copy_lines else ""
    (env_dir / "Dockerfile").write_text(
        f"FROM {image}\nUSER root\n"
        "RUN mkdir -p /app/work /app/output /app/output/experience "
        "&& chmod 777 /app/work /app/output /app/output/experience\n"
        'ENV NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES="" '
        "PYTHONDONTWRITEBYTECODE=1 NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1\n"
        "COPY model_proxy.py /opt/model_proxy.py\n"
        "COPY finish_research.py /opt/finish_research.py\n"
        f"{seed_block}"
        'WORKDIR /app/work\nHEALTHCHECK NONE\nENTRYPOINT ["python3", "/opt/model_proxy.py"]\n',
        encoding="utf-8",
    )
    (env_dir / "model_proxy.py").write_text(REMOTE_PROXY, encoding="utf-8")
    shutil.copyfile(_FINISH_RESEARCH, env_dir / "finish_research.py")
    write_identity(folder / "provenance.json", {"external_sources": {}})
    (folder / "task.toml").write_text(
        'schema_version = "1.4"\nartifacts = ["/app/output"]\n'
        '[task]\nname = "hypervolve/iterative-evolution-turn"\nversion = "0.1.0"\n'
        'description = "Mutate one candidate experience genome from read-only evidence."\n'
        f"[agent]\ntimeout_sec = {seconds}\n"
        'network_mode = "no-network"\n'
        "[environment]\nbuild_timeout_sec = 7200\ncpus = 4\nmemory_mb = 16384\n"
        'storage_mb = 10240\ngpus = 0\nnetwork_mode = "no-network"\n'
        '[[verifier.collect]]\ncommand = "python3 /opt/finish_research.py"\ntimeout_sec = 200\n',
        encoding="utf-8",
    )
    (folder / "instruction.md").write_text(instruction, encoding="utf-8")
    (folder / "tests").mkdir()
    (folder / "tests/test.sh").write_text(
        "#!/bin/bash\necho 'Evolution turn has no direct benchmark score' >&2\nexit 1\n",
        encoding="utf-8",
    )
    Task(folder)


def _mutation_job_config(
    task: Path,
    evidence: Path,
    agent: dict[str, Any],
    job_name: str,
    jobs_dir: Path,
    seconds: int,
    *,
    gateway_mount: dict[str, Any] | None = None,
    archive_dir: Path | None = None,
    env_import_path: str | None = None,
    env_backend: str | None = None,
    env_kwargs: dict[str, Any] | list[tuple[str, Any]] | None = None,
) -> dict[str, Any]:
    selected = deepcopy(agent)
    selected["override_timeout_sec"] = seconds
    mounts = [
        {
            "type": "bind",
            "source": str(Path(evidence).resolve()),
            "target": "/evidence",
            "read_only": True,
        }
    ]
    if archive_dir is not None:
        mounts.append(
            {
                "type": "bind",
                "source": str(Path(archive_dir).resolve()),
                "target": "/archive",
                "read_only": True,
            }
        )
    if gateway_mount is not None:
        mounts.append(gateway_mount)

    config = {
        "job_name": job_name,
        "jobs_dir": str(Path(jobs_dir).resolve()),
        "n_attempts": 1,
        "n_concurrent_trials": 1,
        "agents": [selected],
        "tasks": [{"path": str(Path(task).resolve())}],
        "environment": {
            "import_path": "evolution.search.mutator:SearchEvolutionEnvironment",
            "mounts": mounts,
        },
        "verifier": {"disable": True},
    }
    apply_environment_override(
        config,
        env_import_path,
        env_backend=env_backend,
        task_mixin="evolution.search.mutator:SearchEvolutionTaskMixin",
        env_kwargs=env_kwargs,
    )
    JobConfig.model_validate(config)
    return config


def _collect_container_output(
    collected_output: Path,
    target_genome: Path,
    target_note: Path,
) -> None:
    """Replace ``target_genome`` with container-collected outputs and extract ``note.md``."""
    if not collected_output.is_dir():
        raise ValueError("Mutation container did not produce /app/output")

    note_src = collected_output / "note.md"
    if note_src.is_file() and not note_src.is_symlink():
        target_note.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(note_src, target_note)

    if target_genome.exists():
        shutil.rmtree(target_genome)
    target_genome.mkdir(parents=True)
    (target_genome / EXPERIENCE_DIR).mkdir()

    for entry in sorted(collected_output.iterdir(), key=lambda p: p.name):
        if entry.name in ("note.md", _COLLECTION_RECEIPT):
            continue
        dest = target_genome / entry.name
        if entry.is_symlink():
            dest.symlink_to(entry.readlink())
        elif entry.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(entry, dest, symlinks=True)
        else:
            shutil.copy2(entry, dest)


class IsolatedContainerMutator:
    """Mutator that runs one isolated CPU Harbor container to edit a forked node's genome."""

    def __init__(
        self,
        *,
        base_agent: dict[str, Any],
        env: dict[str, str],
        evidence_snapshot_fn: Callable[..., dict[str, Any]],
        archive_summary_fn: Callable[[Path, Path], dict[str, str]] | None = None,
        instruction_template: str | None = None,
        inherit: bool = False,
        include_archive: bool = False,
        turn_seconds: int = 1800,
        image: str = DEFAULT_IMAGE,
        env_import_path: str | None = None,
        env_backend: str | None = None,
        env_kwargs: dict[str, Any] | list[tuple[str, Any]] | None = None,
        root: Path | None = None,
        harbor_runner: Callable[[list[str], Path, dict[str, str]], None] | None = None,
    ) -> None:
        if env_import_path is not None and env_backend is not None:
            raise ValueError("Cannot combine --env-import-path with --env-backend")
        if env_import_path is not None:
            validate_environment_import_path(env_import_path)
        if env_backend is not None:
            validate_environment_import_path(env_backend, flag="--env-backend")
        self.base_agent = deepcopy(base_agent)
        self.env = dict(env)
        self.evidence_snapshot_fn = evidence_snapshot_fn
        self.archive_summary_fn = archive_summary_fn
        self.instruction_template = instruction_template
        self.inherit = inherit
        self.include_archive = include_archive
        self.turn_seconds = turn_seconds
        self.image = image
        self.env_import_path = env_import_path
        self.env_backend = env_backend
        self.env_kwargs = merge_environment_kwargs(env_kwargs)
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
        self.harbor_runner = harbor_runner
        self._cli_prepared = False

    def template_values(self, ctx: Context, node: Node, parent: Node) -> dict[str, str]:
        """Build the placeholder dictionary used to render the mutation instruction."""
        outcomes = parent.fields.get("outcomes") or []
        cells = [
            f"- replicate {row.get('replicate', idx)}: {_fmt_reward(row.get('reward'))} "
            f"({row.get('status', 'unknown')})"
            for idx, row in enumerate(outcomes, 1)
        ]
        return {
            "node_id": str(node.id),
            "parent": str(parent.id),
            "parents": ", ".join(str(pid) for pid in node.parents),
            "reward": _fmt_reward(parent.reward),
            "parent_trial": str(parent.fields.get("primary_trial") or "none"),
            "cells": "\n".join(cells) if cells else "- none",
            "history": format_history(ctx.store, node),
            "archive": format_archive(ctx.store, node),
            "guidance": ctx.guidance.strip(),
            "instruction_file": ctx.instruction_file,
            "family": ctx.family,
            "task_name": ctx.task_name,
            "hours_left": f"{max(0.0, ctx.deadline - time.time()) / 3600:.2f}",
            "note": "/app/output/note.md",
        }

    def render_instruction(self, ctx: Context, node: Node, parent: Node) -> str:
        """Load and render either the parent's editable ``improve.md`` or the fixed template."""
        values = self.template_values(ctx, node, parent)
        if self.inherit and parent.genome_dir is not None:
            improve_path = Path(parent.genome_dir) / IMPROVE_FILE
            if not improve_path.is_file() or improve_path.is_symlink():
                raise ValueError(f"Parent node {parent.id} is missing a valid {IMPROVE_FILE}")
            template = improve_path.read_text(encoding="utf-8")
        elif self.instruction_template is not None:
            template = self.instruction_template
        else:
            raise ValueError("Mutator requires either inherit=True with improve.md or a template")
        return render_template(template, values)

    def _select_mutator_agent(self, parent: Node) -> dict[str, Any]:
        agent = deepcopy(self.base_agent)
        kwargs = agent.setdefault("kwargs", {})
        if self.inherit and parent.fields.get("experience"):
            # Hyperagent inheritance: parent's task experience is loaded into its child's mutator.
            kwargs["experience"] = deepcopy(parent.fields["experience"])
        else:
            kwargs.pop("experience", None)
        return agent

    async def propose(self, ctx: Context, node: Node, parent: Node) -> str | None:
        """Run one isolated mutation turn inside a thread so concurrent evaluators stay active."""
        return await asyncio.to_thread(self._propose_sync, ctx, node, parent)

    def _propose_sync(self, ctx: Context, node: Node, parent: Node) -> str | None:
        turn_dir = ctx.store.turn_dir(node.id)
        turn_dir.mkdir(parents=True, exist_ok=True)
        prepare_dir = turn_dir / "prepare"
        prepare_dir.mkdir(exist_ok=True)

        try:
            instruction = self.render_instruction(ctx, node, parent)
        except (OSError, ValueError) as error:
            failure = f"failed to render mutation instruction: {error}"
            ctx.store.update_node(node.id, turn_failure=failure)
            return failure

        (turn_dir / "instruction.md").write_text(instruction, encoding="utf-8")

        primary_trial = parent.fields.get("primary_trial")
        if not primary_trial:
            failure = f"parent node {parent.id} has no recorded Task B trial for evidence snapshot"
            ctx.store.update_node(node.id, turn_failure=failure)
            return failure

        primary_eval = parent.fields.get("primary_evaluation")
        evaluation_path = Path(primary_trial) / primary_eval if primary_eval else None
        secrets = tuple(extract_secrets(self.env))

        try:
            evidence_dir = prepare_dir / "evidence"
            evidence_record = self.evidence_snapshot_fn(
                Path(primary_trial),
                evidence_dir,
                evaluation=evaluation_path,
                secrets=secrets,
            )
            archive_dir: Path | None = None
            if self.include_archive:
                archive_dir = prepare_dir / "archive"
                build_archive_snapshot(
                    ctx.store,
                    archive_dir,
                    exclude_node_id=node.id,
                    secrets=secrets,
                    max_bytes=min(ARCHIVE_MAX_BYTES, MAX_EVIDENCE),
                    archive_summary_fn=self.archive_summary_fn,
                )

            allow_improve_md = bool(ctx.store.fetch_meta().get("allow_improve_md", False))
            task_dir = prepare_dir / "task"
            build_mutation_task(
                task_dir,
                self.image,
                self.turn_seconds,
                instruction=instruction,
                parent_genome=Path(parent.genome_dir),
                allow_improve_md=allow_improve_md,
            )

            mutator_agent = self._select_mutator_agent(parent)
            if not self._cli_prepared:
                prepare_offline_cli(mutator_agent, self.env)
                self._cli_prepared = True

            harbor_jobs_dir = turn_dir / "harbor"
            harbor_jobs_dir.mkdir(exist_ok=True)
            turn_job_name = f"node-{node.id:04d}-turn"

            with model_gateway(mutator_agent, self.env) as (selected, gateway_mount):
                job_config = _mutation_job_config(
                    task_dir,
                    evidence_dir,
                    selected,
                    turn_job_name,
                    harbor_jobs_dir,
                    self.turn_seconds,
                    gateway_mount=gateway_mount,
                    archive_dir=archive_dir,
                    env_import_path=self.env_import_path,
                    env_backend=self.env_backend,
                    env_kwargs=self.env_kwargs,
                )
                write_identity(prepare_dir / "job.json", job_config)
                harbor_bin = Path(sys.executable).with_name("harbor")
                harbor_cmd = str(harbor_bin) if harbor_bin.is_file() else "harbor"
                cmd = [harbor_cmd, "run", "-c", str(prepare_dir / "job.json")]
                harbor_env = harbor_subprocess_env(self.env, root=self.root)
                if self.harbor_runner is not None:
                    self.harbor_runner(cmd, self.root, harbor_env)
                else:
                    subprocess.run(cmd, cwd=self.root, env=harbor_env, check=True)

            trial, result = trial_in(harbor_jobs_dir / turn_job_name)
            collection = trial / "environment/research/collection.json"
            if (
                not collection.is_file()
                or json.loads(collection.read_text(encoding="utf-8")).get("completed") is not True
            ):
                failure = "mutation writers did not stop cleanly"
                ctx.store.update_node(
                    node.id,
                    turn_trial=str(trial),
                    evidence_tree_sha256=evidence_record.get("tree_sha256"),
                    turn_failure=failure,
                )
                return failure

            exception = result.get("exception_info")
            if exception and exception.get("exception_type") != "AgentTimeoutError":
                failure = f"mutation container failed with exception: {exception}"
                ctx.store.update_node(
                    node.id,
                    turn_trial=str(trial),
                    evidence_tree_sha256=evidence_record.get("tree_sha256"),
                    turn_failure=failure,
                )
                return failure

            artifact_error = _artifact_download_error(trial)
            if artifact_error is not None:
                ctx.store.update_node(
                    node.id,
                    turn_trial=str(trial),
                    evidence_tree_sha256=evidence_record.get("tree_sha256"),
                    turn_exception=exception,
                    turn_failure=artifact_error,
                )
                return artifact_error

            _collect_container_output(
                trial / "artifacts/app/output",
                Path(node.genome_dir),
                ctx.store.node_dir(node.id) / "note.md",
            )
            ctx.store.update_node(
                node.id,
                turn_trial=str(trial),
                evidence_tree_sha256=evidence_record.get("tree_sha256"),
                turn_exception=exception,
                inherited_experience=bool(self.inherit and parent.fields.get("experience")),
            )
            return None
        except Exception as error:
            failure = f"mutation turn failed: {error}"
            ctx.store.update_node(node.id, turn_failure=failure)
            return failure
