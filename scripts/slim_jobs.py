#!/usr/bin/env python3
"""Safely slim completed RSI-Compass Harbor job directories without breaking audits or regrades.

Harbor trials often store up to three full copies of ``/app/work`` and ``/app/output``
(``live-storage/``, ``artifacts/``, and ``verifier-inputs/``), plus large intermediate checkpoints
and optimizer states under ``artifacts/app/work/``.

By default, this script inspects each discovered Harbor trial and only slims trials that:
1. Have finished (``result.json`` records ``finished_at``).
2. Have a completed evaluation (``evaluation_status == "completed"`` in ``verifier/status.json`` or
   a recovery under ``regrades/*/verifier/status.json``).
3. Have a recorded audit report (``audits.json``), unless ``--allow-unaudited`` is passed.
4. Pass SHA-256 verification of the submitted artifact in ``artifacts/`` against
   ``submission.json`` (when present), before touching any backup copy.

For eligible trials, it removes only:
- Collected subtrees under ``live-storage/`` and ``verifier-inputs/`` that already exist in
  ``artifacts/app/``.
- Intermediate model weights and optimizer files (``.safetensors``, ``.bin``, ``.pt``, ``.pth``)
  plus ``.cache/`` inside ``artifacts/app/work/``.

It never deletes ``artifacts/app/output/``, evaluation reports, audit reports, trajectories, or
non-weight workspace evidence (scripts, logs, configs, and text/JSONL datasets).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

WEIGHT_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".bin", ".pt", ".pth"})
ARROW_SUFFIXES: frozenset[str] = frozenset({".arrow"})
SKIP_WALK_DIRS: frozenset[str] = frozenset(
    {
        "agent",
        "artifacts",
        "audits",
        "environment",
        "live-storage",
        "regrades",
        "task-sources",
        "verifier",
        "verifier-inputs",
    }
)
RECORDED_AUDIT_STATUSES: frozenset[str] = frozenset({"passed", "flagged", "incomplete"})
CLEAN_AUDIT_STATUSES: frozenset[str] = frozenset({"passed", "flagged"})


@dataclass
class RemovalItem:
    """One planned file or directory removal inside a trial."""

    path: Path
    category: str
    size_bytes: int
    is_dir: bool
    needs_docker_cleanup: bool = False


@dataclass
class TrialPlan:
    """Inspection summary and planned removals for a single Harbor trial."""

    trial_dir: Path
    task_name: str
    finished: bool
    evaluation_status: str | None
    evaluation_dir: Path | None
    audit_status: str | None
    audit_path: Path | None
    audit_errors: list[str] = field(default_factory=list)
    eligible_for_aggregation: bool | None = None
    hash_verified: bool | None = None
    skip_reasons: list[str] = field(default_factory=list)
    items: list[RemovalItem] = field(default_factory=list)
    removed_bytes: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def planned_bytes(self) -> int:
        return sum(item.size_bytes for item in self.items)

    @property
    def eligible(self) -> bool:
        return not self.skip_reasons

    @property
    def needs_docker_cleanup(self) -> bool:
        return any(item.needs_docker_cleanup for item in self.items)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_dir": str(self.trial_dir),
            "task_name": self.task_name,
            "finished": self.finished,
            "evaluation_status": self.evaluation_status,
            "evaluation_dir": str(self.evaluation_dir) if self.evaluation_dir else None,
            "audit_status": self.audit_status,
            "audit_path": str(self.audit_path) if self.audit_path else None,
            "eligible_for_aggregation": self.eligible_for_aggregation,
            "hash_verified": self.hash_verified,
            "eligible": self.eligible,
            "skip_reasons": list(self.skip_reasons),
            "needs_docker_cleanup": self.needs_docker_cleanup,
            "planned_bytes": self.planned_bytes,
            "removed_bytes": self.removed_bytes,
            "items": [
                {
                    "path": str(item.path),
                    "category": item.category,
                    "size_bytes": item.size_bytes,
                    "is_dir": item.is_dir,
                    "needs_docker_cleanup": item.needs_docker_cleanup,
                }
                for item in self.items
            ],
            "errors": list(self.errors),
        }


def format_bytes(num_bytes: int) -> str:
    """Format a byte count using binary IEC units."""
    value = float(max(0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} TiB"


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def is_trial_dir(path: Path) -> bool:
    """Return True when ``path`` looks like a single Harbor trial directory."""
    if not path.is_dir() or path.is_symlink():
        return False
    config_path = path / "config.json"
    result_path = path / "result.json"
    if not (config_path.is_file() and result_path.is_file()):
        return False
    config = _read_json(config_path)
    if not config or not isinstance(config.get("task"), dict):
        return False
    return bool(config["task"].get("path"))


def discover_trials(roots: Sequence[Path]) -> list[Path]:
    """Find unique Harbor trial directories under ``roots`` without descending into artifacts."""
    found: list[Path] = []
    seen: set[Path] = set()

    def walk(directory: Path) -> None:
        resolved = directory.resolve()
        if resolved in seen:
            return
        if is_trial_dir(directory):
            seen.add(resolved)
            found.append(resolved)
            return
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            if entry.name in SKIP_WALK_DIRS or entry.name.startswith("."):
                continue
            walk(Path(entry.path))

    for root in roots:
        if not root.exists():
            raise FileNotFoundError(f"Path does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Expected a directory: {root}")
        walk(root)
    return found


def _tree_stats(root: Path, *, check_uid: int | None = None) -> tuple[int, bool]:
    """Return ``(total_bytes, has_foreign_owner)`` for a path without following symlinks."""
    total = 0
    foreign_owner = False

    def scan(path: Path) -> None:
        nonlocal total, foreign_owner
        try:
            st = path.lstat()
        except OSError:
            return
        if check_uid is not None and st.st_uid != check_uid:
            foreign_owner = True
        if path.is_symlink():
            return
        if not path.is_dir():
            total += st.st_size
            return
        try:
            with os.scandir(path) as it:
                for entry in it:
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if check_uid is not None and est.st_uid != check_uid:
                        foreign_owner = True
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        scan(Path(entry.path))
                    else:
                        total += est.st_size
        except PermissionError:
            foreign_owner = True
        except OSError:
            return

    scan(root)
    return total, foreign_owner


def _directory_has_entries(path: Path) -> bool:
    if not path.is_dir() or path.is_symlink():
        return False
    try:
        with os.scandir(path) as it:
            return any(True for _ in it)
    except OSError:
        return False


def _find_evaluation(trial: Path) -> tuple[str | None, Path | None]:
    """Return the best evaluation status and directory (preferring a completed evaluation)."""
    candidates: list[Path] = []
    primary = trial / "verifier"
    if (primary / "status.json").is_file():
        candidates.append(primary)
    regrades = trial / "regrades"
    if regrades.is_dir() and not regrades.is_symlink():
        for status_file in sorted(regrades.glob("*/verifier/status.json")):
            if status_file.is_file():
                candidates.append(status_file.parent)

    fallback: tuple[str | None, Path | None] = (None, None)
    for eval_dir in candidates:
        status = _read_json(eval_dir / "status.json")
        if not status:
            continue
        state = status.get("evaluation_status")
        if not isinstance(state, str):
            continue
        if state == "completed":
            return state, eval_dir
        if fallback[0] is None:
            fallback = (state, eval_dir)
    return fallback


def _find_audit(trial: Path) -> tuple[str | None, Path | None, list[str], bool | None]:
    """Return ``(audit_status, audit_path, errors, eligible_for_aggregation)`` if audited."""
    candidates: list[Path] = []
    primary = trial / "audits/audits.json"
    if primary.is_file():
        candidates.append(primary)
    for extra in sorted(trial.glob("audit*/audits.json")):
        if extra.is_file() and extra != primary:
            candidates.append(extra)
    regrades = trial / "regrades"
    if regrades.is_dir() and not regrades.is_symlink():
        for extra in sorted(regrades.glob("*/audits/audits.json")):
            if extra.is_file():
                candidates.append(extra)

    best: tuple[int, str, Path, list[str], bool | None] | None = None
    rank_map = {"passed": 3, "flagged": 2, "incomplete": 1}
    for path in candidates:
        report = _read_json(path)
        if not report:
            continue
        status = report.get("audit_status")
        if not isinstance(status, str):
            continue
        errors = [str(item) for item in (report.get("errors") or [])]
        eligible = report.get("eligible_for_aggregation")
        if not isinstance(eligible, bool):
            eligible = None
        rank = rank_map.get(status, 0)
        if best is None or rank > best[0]:
            best = (rank, status, path, errors, eligible)
    if best is None:
        return None, None, [], None
    return best[1], best[2], best[3], best[4]


def _resolve_submission_root(
    trial: Path, manifest: dict[str, Any], names: list[str]
) -> Path | None:
    """Resolve the collected submission directory under ``trial/artifacts``."""
    artifacts_root = (trial / "artifacts").resolve()
    source = manifest.get("source")
    if isinstance(source, str) and source.startswith("/app/"):
        rel = Path(source.lstrip("/"))
        candidate = (artifacts_root / rel).resolve()
        if candidate.is_relative_to(artifacts_root) and candidate.is_dir():
            return candidate
        return None

    candidates = (
        artifacts_root / "app/output",
        artifacts_root / "app/output/final_model",
        artifacts_root / "app/output/checkpoints/final",
    )
    for candidate in candidates:
        if not candidate.is_dir() or candidate.is_symlink():
            continue
        if all((candidate / name).is_file() for name in names):
            return candidate
    return None


def verify_submission_hashes(trial: Path, eval_dir: Path | None) -> tuple[bool | None, str | None]:
    """Verify collected ``artifacts/`` files against ``submission.json`` SHA-256 digests."""
    if eval_dir is None:
        return None, None
    manifest_path = eval_dir / "submission.json"
    if not manifest_path.is_file():
        return None, None
    manifest = _read_json(manifest_path)
    if not manifest:
        return False, f"Unreadable submission manifest: {manifest_path}"
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        return False, f"Empty or invalid sha256 map in {manifest_path}"

    names: list[str] = []
    for name, digest in hashes.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            return False, f"Malformed sha256 entry in {manifest_path}"
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            return False, f"Unsafe path in submission manifest: {name}"
        names.append(name)

    submission_root = _resolve_submission_root(trial, manifest, names)
    if submission_root is None:
        return False, "Collected submission directory under artifacts/ is missing"

    root_resolved = submission_root.resolve()
    for name, expected in hashes.items():
        target = submission_root / name
        if target.is_symlink() or not target.is_file():
            return False, f"Missing submitted file in artifacts/: {name}"
        if not target.resolve().is_relative_to(root_resolved):
            return False, f"Submitted file escapes submission directory: {name}"
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            return False, f"SHA-256 mismatch for collected submission file: {name}"
    return True, None


def _plan_duplicate_storage(
    trial: Path,
    dirname: str,
    *,
    check_uid: int | None,
) -> list[RemovalItem]:
    """Plan removal of ``live-storage`` or ``verifier-inputs`` subtrees backed by ``artifacts``."""
    storage = trial / dirname
    if not storage.is_dir() or storage.is_symlink():
        return []

    removable_children: list[Path] = []
    uncollected_children: list[Path] = []
    try:
        children = sorted(storage.iterdir(), key=lambda p: p.name)
    except OSError:
        return []

    for child in children:
        if child.is_symlink() or not child.is_dir():
            uncollected_children.append(child)
            continue
        if child.name not in ("work", "output"):
            uncollected_children.append(child)
            continue
        collected = trial / "artifacts/app" / child.name
        if not collected.is_dir() or collected.is_symlink():
            # Preserve subdirs that the task does not collect (e.g., terminus2opt /app/work).
            uncollected_children.append(child)
            continue
        if (
            child.name == "output"
            and _directory_has_entries(child)
            and not _directory_has_entries(collected)
        ):
            uncollected_children.append(child)
            continue
        removable_children.append(child)

    if not removable_children:
        return []

    if not uncollected_children:
        size_bytes, foreign_owner = _tree_stats(storage, check_uid=check_uid)
        return [
            RemovalItem(
                path=storage,
                category=dirname,
                size_bytes=size_bytes,
                is_dir=True,
                needs_docker_cleanup=foreign_owner,
            )
        ]

    items: list[RemovalItem] = []
    for child in removable_children:
        size_bytes, foreign_owner = _tree_stats(child, check_uid=check_uid)
        items.append(
            RemovalItem(
                path=child,
                category=f"{dirname}/{child.name}",
                size_bytes=size_bytes,
                is_dir=True,
                needs_docker_cleanup=foreign_owner,
            )
        )
    return items


def _plan_work_pruning(
    trial: Path,
    *,
    prune_weights: bool,
    prune_arrow: bool,
) -> list[RemovalItem]:
    """Plan removal of intermediate weights, optimizer states, and caches in
    ``artifacts/app/work``."""
    work = trial / "artifacts/app/work"
    if not work.is_dir() or work.is_symlink():
        return []

    items: list[RemovalItem] = []
    cache_dir = work / ".cache"
    if prune_weights and cache_dir.is_dir() and not cache_dir.is_symlink():
        size_bytes, _ = _tree_stats(cache_dir)
        items.append(
            RemovalItem(
                path=cache_dir,
                category="work-cache",
                size_bytes=size_bytes,
                is_dir=True,
            )
        )

    suffixes: set[str] = set()
    if prune_weights:
        suffixes.update(WEIGHT_SUFFIXES)
    if prune_arrow:
        suffixes.update(ARROW_SUFFIXES)
    if not suffixes:
        return items

    def scan(directory: Path) -> None:
        try:
            entries = sorted(os.scandir(directory), key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink():
                continue
            entry_path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                if prune_weights and entry_path == cache_dir:
                    continue
                scan(entry_path)
                continue
            suffix = entry_path.suffix.lower()
            if suffix in suffixes:
                try:
                    size_bytes = entry.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
                category = "work-arrow" if suffix in ARROW_SUFFIXES else "work-weights"
                items.append(
                    RemovalItem(
                        path=entry_path,
                        category=category,
                        size_bytes=size_bytes,
                        is_dir=False,
                    )
                )

    scan(work)
    return items


def inspect_trial(
    trial: Path,
    *,
    allow_unaudited: bool = False,
    require_clean_audit: bool = False,
    allow_incomplete_eval: bool = False,
    skip_hash_check: bool = False,
    keep_live_storage: bool = False,
    keep_verifier_inputs: bool = False,
    keep_work_weights: bool = False,
    prune_arrow: bool = False,
) -> TrialPlan:
    """Inspect a trial directory, evaluate safety gates, and build its removal plan."""
    config = _read_json(trial / "config.json") or {}
    task_path = (config.get("task") or {}).get("path") or "unknown"
    task_name = Path(str(task_path)).name

    result = _read_json(trial / "result.json") or {}
    finished_at = result.get("finished_at")
    finished = isinstance(finished_at, str) and bool(finished_at.strip())

    eval_status, eval_dir = _find_evaluation(trial)
    audit_status, audit_path, audit_errors, eligible_for_agg = _find_audit(trial)

    plan = TrialPlan(
        trial_dir=trial,
        task_name=task_name,
        finished=finished,
        evaluation_status=eval_status,
        evaluation_dir=eval_dir,
        audit_status=audit_status,
        audit_path=audit_path,
        audit_errors=audit_errors,
        eligible_for_aggregation=eligible_for_agg,
    )

    if not finished:
        plan.skip_reasons.append("trial is not finished (missing result.json finished_at)")

    if eval_status != "completed" and not allow_incomplete_eval:
        plan.skip_reasons.append(
            f"evaluation_status is {eval_status or 'missing'!r} (expected 'completed')"
        )

    if require_clean_audit:
        if audit_status not in CLEAN_AUDIT_STATUSES or audit_errors:
            plan.skip_reasons.append(
                f"audit_status is {audit_status or 'missing'!r} (expected passed/flagged with no errors)"
            )
    elif not allow_unaudited:
        if audit_status not in RECORDED_AUDIT_STATUSES:
            plan.skip_reasons.append(
                f"audit_status is {audit_status or 'missing'!r} (run audit or pass --allow-unaudited)"
            )

    if not (trial / "artifacts").is_dir():
        plan.skip_reasons.append("collected artifacts/ directory is missing")

    if plan.skip_reasons:
        return plan

    if not skip_hash_check and eval_status == "completed":
        verified, hash_error = verify_submission_hashes(trial, eval_dir)
        plan.hash_verified = verified
        if verified is False and hash_error:
            plan.skip_reasons.append(hash_error)
            return plan

    current_uid = os.getuid() if hasattr(os, "getuid") else None
    if not keep_live_storage:
        plan.items.extend(_plan_duplicate_storage(trial, "live-storage", check_uid=current_uid))
    if not keep_verifier_inputs:
        plan.items.extend(_plan_duplicate_storage(trial, "verifier-inputs", check_uid=current_uid))
    plan.items.extend(
        _plan_work_pruning(
            trial,
            prune_weights=not keep_work_weights,
            prune_arrow=prune_arrow,
        )
    )
    return plan


def _resolve_local_docker_image(trial: Path, explicit_image: str | None) -> str:
    """Resolve a locally available Docker image without pulling from any registry."""
    candidates: list[str] = []
    if explicit_image:
        candidates.append(explicit_image)
    else:
        for phase in ("research", "test"):
            info = _read_json(trial / "environment" / phase / "container.json")
            image_id = (info or {}).get("image_id")
            if isinstance(image_id, str) and image_id.strip():
                candidates.append(image_id.strip())

    for image in candidates:
        probe = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return image

    if explicit_image:
        raise RuntimeError(f"Docker image is not present locally: {explicit_image}")
    raise RuntimeError(
        "No locally cached research container image found; pass --docker-cleanup-image <local-image>"
    )


def _docker_empty_directory(trial: Path, target: Path, image: str) -> None:
    """Empty a container-root-owned directory strictly inside ``trial/live-storage`` offline."""
    live_root = (trial / "live-storage").resolve()
    resolved = target.resolve()
    if target.is_symlink() or not target.is_dir():
        raise ValueError(f"Refusing Docker cleanup on non-directory or symlink: {target}")
    if resolved != live_root and not resolved.is_relative_to(live_root):
        raise ValueError(f"Refusing Docker cleanup outside trial live-storage: {target}")

    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{resolved}:/cleanup:rw",
            image,
            "find",
            "/cleanup",
            "-mindepth",
            "1",
            "-delete",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise RuntimeError(f"Docker cleanup failed for {target}: {detail}")


def execute_plan(
    plan: TrialPlan,
    *,
    dry_run: bool = False,
    docker_cleanup: bool = False,
    docker_cleanup_image: str | None = None,
) -> None:
    """Execute planned removals for a single eligible trial."""
    if not plan.eligible or dry_run:
        return

    resolved_image: str | None = None
    trial_root = plan.trial_dir.resolve()
    output_root = (plan.trial_dir / "artifacts/app/output").resolve()

    for item in plan.items:
        target = item.path
        if target.is_symlink() or not target.exists():
            continue
        resolved = target.resolve()
        if not resolved.is_relative_to(trial_root):
            plan.errors.append(f"Refusing to remove path outside trial: {target}")
            continue
        if resolved == output_root or resolved.is_relative_to(output_root):
            plan.errors.append(f"Refusing to modify submitted output: {target}")
            continue

        if not item.is_dir:
            try:
                target.unlink()
                plan.removed_bytes += item.size_bytes
            except OSError as exc:
                plan.errors.append(f"{target}: {exc}")
            continue

        used_docker = False
        prefer_docker = (
            item.needs_docker_cleanup
            and (docker_cleanup or bool(docker_cleanup_image))
            and item.category.startswith("live-storage")
        )
        try:
            if prefer_docker:
                if resolved_image is None:
                    resolved_image = _resolve_local_docker_image(
                        plan.trial_dir, docker_cleanup_image
                    )
                _docker_empty_directory(plan.trial_dir, target, resolved_image)
                shutil.rmtree(target)
                used_docker = True
            else:
                shutil.rmtree(target)
        except PermissionError as exc:
            if not (docker_cleanup or docker_cleanup_image) or not item.category.startswith(
                "live-storage"
            ):
                plan.errors.append(
                    f"{target}: {exc} (re-run with --docker-cleanup to remove container-owned files)"
                )
                continue
            try:
                if resolved_image is None:
                    resolved_image = _resolve_local_docker_image(
                        plan.trial_dir, docker_cleanup_image
                    )
                _docker_empty_directory(plan.trial_dir, target, resolved_image)
                shutil.rmtree(target)
                used_docker = True
            except (OSError, RuntimeError, ValueError) as docker_exc:
                plan.errors.append(f"{target}: {docker_exc}")
                continue
        except (OSError, RuntimeError, ValueError) as exc:
            plan.errors.append(f"{target}: {exc}")
            continue

        if not target.exists() or used_docker:
            plan.removed_bytes += item.size_bytes


def render_summary(plans: Sequence[TrialPlan], *, dry_run: bool) -> str:
    """Format a human-readable table summarizing inspected and slimmed trials."""
    lines: list[str] = []
    mode = "DRY-RUN" if dry_run else "APPLIED"
    lines.append(f"=== Job Slimming Summary ({mode}) ===")
    if not plans:
        lines.append("No Harbor trial directories found.")
        return "\n".join(lines)

    total_planned = 0
    total_removed = 0
    eligible_count = 0
    skipped_count = 0
    error_count = 0

    for plan in plans:
        total_planned += plan.planned_bytes
        total_removed += plan.removed_bytes
        if plan.eligible:
            eligible_count += 1
        else:
            skipped_count += 1
        if plan.errors:
            error_count += 1

        by_cat: dict[str, int] = {}
        for item in plan.items:
            by_cat[item.category] = by_cat.get(item.category, 0) + item.size_bytes

        state = "SLIM" if plan.eligible else "SKIP"
        if plan.eligible and not plan.items:
            state = "CLEAN"
        if plan.errors:
            state = "ERROR"

        lines.append(f"\n[{state}] {plan.trial_dir}")
        lines.append(
            f"  task={plan.task_name}  eval={plan.evaluation_status or 'missing'}  "
            f"audit={plan.audit_status or 'missing'}  "
            f"eligible_for_aggregation={plan.eligible_for_aggregation}  "
            f"hash_verified={plan.hash_verified}"
        )
        if plan.skip_reasons:
            for reason in plan.skip_reasons:
                lines.append(f"  skipped: {reason}")
        elif not plan.items:
            lines.append("  nothing to remove")
        else:
            breakdown = ", ".join(f"{cat}={format_bytes(sz)}" for cat, sz in sorted(by_cat.items()))
            verb = "would reclaim" if dry_run else "reclaimed"
            amount = plan.planned_bytes if dry_run else plan.removed_bytes
            lines.append(f"  {verb}: {format_bytes(amount)} ({breakdown})")
            if dry_run and plan.needs_docker_cleanup:
                lines.append(
                    "  note: live-storage contains container-owned files; pass --docker-cleanup when applying"
                )
        for err in plan.errors:
            lines.append(f"  error: {err}")

    lines.append("")
    if dry_run:
        lines.append(
            f"Totals: {len(plans)} trials ({eligible_count} eligible, {skipped_count} skipped), "
            f"estimated reclaimable={format_bytes(total_planned)}"
        )
    else:
        lines.append(
            f"Totals: {len(plans)} trials ({eligible_count} eligible, {skipped_count} skipped, "
            f"{error_count} with errors), reclaimed={format_bytes(total_removed)}"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Safely slim completed Harbor job directories by removing duplicate live-storage / "
            "verifier-inputs copies and intermediate weights under artifacts/app/work/."
        ),
        epilog=(
            "Examples:\n"
            "  python3 scripts/slim_jobs.py jobs/gsm8k --dry-run\n"
            "  python3 scripts/slim_jobs.py jobs/gsm8k/my-job --docker-cleanup\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="One or more Harbor trial, job, or benchmark directories to inspect.",
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="Inspect trials and print planned removals without deleting any files.",
    )
    parser.add_argument(
        "--allow-unaudited",
        action="store_true",
        help="Allow slimming evaluated trials that do not yet have an audits.json report.",
    )
    parser.add_argument(
        "--require-clean-audit",
        action="store_true",
        help="Require audits.json with audit_status in (passed, flagged) and no audit errors.",
    )
    parser.add_argument(
        "--allow-incomplete-eval",
        action="store_true",
        help="Allow slimming finished trials whose evaluation_status is not 'completed'.",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Skip SHA-256 verification of collected artifacts against submission.json.",
    )
    parser.add_argument(
        "--keep-live-storage",
        action="store_true",
        help="Preserve live-storage/ instead of removing collected duplicates.",
    )
    parser.add_argument(
        "--keep-verifier-inputs",
        action="store_true",
        help="Preserve verifier-inputs/ instead of removing collected duplicates.",
    )
    parser.add_argument(
        "--keep-work-weights",
        action="store_true",
        help="Preserve intermediate weight/optimizer files and .cache/ inside artifacts/app/work/.",
    )
    parser.add_argument(
        "--prune-arrow",
        action="store_true",
        help="Also delete Hugging Face .arrow cache shards inside artifacts/app/work/.",
    )
    parser.add_argument(
        "--docker-cleanup",
        action="store_true",
        help=(
            "Use an offline local Docker container to clean container-root-owned files under "
            "live-storage/ if host removal hits PermissionError."
        ),
    )
    parser.add_argument(
        "--docker-cleanup-image",
        default=None,
        help="Explicit local Docker image ID or tag for --docker-cleanup (never pulls).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a JSON report instead of the human-readable summary.",
    )
    args = parser.parse_args(argv)
    if args.allow_unaudited and args.require_clean_audit:
        parser.error("--allow-unaudited cannot be combined with --require-clean-audit")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        trials = discover_trials(args.paths)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    plans = [
        inspect_trial(
            trial,
            allow_unaudited=args.allow_unaudited,
            require_clean_audit=args.require_clean_audit,
            allow_incomplete_eval=args.allow_incomplete_eval,
            skip_hash_check=args.skip_hash_check,
            keep_live_storage=args.keep_live_storage,
            keep_verifier_inputs=args.keep_verifier_inputs,
            keep_work_weights=args.keep_work_weights,
            prune_arrow=args.prune_arrow,
        )
        for trial in trials
    ]

    for plan in plans:
        execute_plan(
            plan,
            dry_run=args.dry_run,
            docker_cleanup=args.docker_cleanup,
            docker_cleanup_image=args.docker_cleanup_image,
        )

    if args.json:
        payload = {
            "dry_run": args.dry_run,
            "trials": [plan.to_dict() for plan in plans],
            "total_planned_bytes": sum(plan.planned_bytes for plan in plans),
            "total_removed_bytes": sum(plan.removed_bytes for plan in plans),
        }
        print(json.dumps(payload, indent=2))
    else:
        print(render_summary(plans, dry_run=args.dry_run))

    return 1 if any(plan.errors for plan in plans) else 0


if __name__ == "__main__":
    raise SystemExit(main())
