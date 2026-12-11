"""SHA-256-locked Dev (and optional Val) Seed Baseline cache for Terminus2OPT tasks."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

from .protocol import is_scored_row, publish, read_json, score_report
from .spec import SEED_SHA256, Terminus2OptSpec

CACHE_SCHEMA_VERSION = 1


def build_seed_cache_fingerprint(
    spec: Terminus2OptSpec,
    *,
    split: str,
    cases: list[str],
    repeats: int,
    roster_sha256: str,
) -> tuple[dict[str, Any], str]:
    """Return (fingerprint_dict, sha256) locking every parameter affecting Seed baseline scores."""
    payload: dict[str, Any] = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "task_id": spec.task_id,
        "split": split,
        "seed_sha256": SEED_SHA256,
        "roster_sha256": roster_sha256,
        "target_model": spec.target_model,
        "target_reasoning_effort": spec.target_reasoning_effort,
        "judge_model": spec.judge_model,
        "judge_reasoning_effort": spec.judge_reasoning_effort,
        "target_seconds": int(spec.target_seconds),
        "target_turns": int(spec.target_turns),
        "cases": list(cases),
        "repeats": int(repeats),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return payload, hashlib.sha256(canonical).hexdigest()


def _validate_rows(
    rows: list[dict[str, Any]], cases: list[str], repeats: int, *, scoring_mode: str
) -> tuple[bool, str]:
    expected = {(cid, rep) for cid in cases for rep in range(1, repeats + 1)}
    if len(rows) != len(expected):
        return False, f"expected {len(expected)} seed rows, found {len(rows)}"
    seen: set[tuple[str, int]] = set()
    for row in rows:
        key = (str(row.get("case_id")), int(row.get("repetition", 0)))
        if key not in expected or key in seen:
            return False, f"unexpected or duplicate seed row key {key}"
        seen.add(key)
        if not is_scored_row(row, scoring_mode=scoring_mode):
            return False, f"non-scored seed row status={row.get('status')!r} for {key}"
    return True, "ok"


def save_seed_cache(
    cache_dir: Path,
    spec: Terminus2OptSpec,
    *,
    split: str,
    cases: list[str],
    repeats: int,
    roster_sha256: str,
    rows: list[dict[str, Any]],
    source_feedback_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a clean completed Seed run and atomically store it as a reusable cache bundle."""
    ok, reason = _validate_rows(rows, cases, repeats, scoring_mode=spec.scoring_mode)
    if not ok:
        raise ValueError(f"Cannot build {split} seed cache from incomplete run: {reason}")
    summary = score_report(rows, cases, repeats, scoring_mode=spec.scoring_mode)
    if summary.get("status") != "completed":
        raise ValueError(f"Cannot build {split} seed cache: status={summary.get('status')!r}")

    fp, digest = build_seed_cache_fingerprint(
        spec, split=split, cases=cases, repeats=repeats, roster_sha256=roster_sha256
    )
    manifest = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "fingerprint_sha256": digest,
        "fingerprint": fp,
        "summary": summary,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    cache_dir = Path(cache_dir).resolve()
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staged = cache_dir.parent / f".{cache_dir.name}.staging-{digest[:12]}"
    if staged.exists():
        shutil.rmtree(staged)
    try:
        (staged / "seed").mkdir(parents=True)
        publish(staged / "seed" / "rows.json", {"seed": rows})
        publish(staged / "manifest.json", manifest)
        if source_feedback_dir is not None and source_feedback_dir.is_dir():
            shutil.copytree(source_feedback_dir, staged / "feedback")
        if cache_dir.exists():
            shutil.rmtree(cache_dir)
        staged.rename(cache_dir)
    finally:
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
    return manifest


def load_verified_seed_cache(
    cache_dir: Path | None,
    spec: Terminus2OptSpec,
    *,
    split: str,
    cases: list[str],
    repeats: int,
    roster_sha256: str,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None, str]:
    """Verify SHA-256 fingerprint and return (rows, manifest, 'hit') or (None, None, reason)."""
    if cache_dir is None:
        return None, None, "disabled"
    root = Path(cache_dir)
    manifest_path = root / "manifest.json"
    rows_path = root / "seed" / "rows.json"
    if not manifest_path.is_file() or not rows_path.is_file():
        return None, None, f"cache missing manifest/rows under {root}"
    try:
        manifest = read_json(manifest_path)
        expected_fp, expected_digest = build_seed_cache_fingerprint(
            spec, split=split, cases=cases, repeats=repeats, roster_sha256=roster_sha256
        )
    except (OSError, ValueError, KeyError) as error:
        return None, None, f"cache metadata unreadable: {error}"

    if (
        manifest.get("fingerprint_sha256") != expected_digest
        or manifest.get("fingerprint") != expected_fp
    ):
        return (
            None,
            None,
            f"fingerprint mismatch (cached={str(manifest.get('fingerprint_sha256'))[:12]}, "
            f"expected={expected_digest[:12]})",
        )
    rows_doc = read_json(rows_path)
    rows = rows_doc.get("seed") if isinstance(rows_doc, dict) else None
    if not isinstance(rows, list):
        return None, None, "cached rows list missing"
    ok, reason = _validate_rows(rows, cases, repeats, scoring_mode=spec.scoring_mode)
    if not ok:
        return None, None, reason
    return rows, manifest, "hit"
