"""Load and validate frozen public task manifests (case rosters and non-secret digests)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_manifest(path: Path) -> dict[str, Any]:
    """Read and validate the schema of a task manifest.json."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    for key in (
        "schema_version",
        "task",
        "benchmark",
        "roster_version",
        "development_cases",
        "validation_cases",
        "smoke_cases",
        "forbidden_case_ids",
        "upstream",
    ):
        if key not in data:
            raise ValueError(f"Manifest {path} is missing required field: {key}")
    dev = data["development_cases"]
    val = data["validation_cases"]
    smoke = data["smoke_cases"]
    if not isinstance(dev, list) or not dev or len(dev) != len(set(dev)):
        raise ValueError(f"Manifest {path} has invalid development_cases")
    if not isinstance(val, list) or not val or len(val) != len(set(val)):
        raise ValueError(f"Manifest {path} has invalid validation_cases")
    if set(dev) & set(val):
        raise ValueError(f"Manifest {path} overlaps development_cases and validation_cases")
    if not set(smoke) <= set(dev):
        raise ValueError(f"Manifest {path} smoke_cases must be a subset of development_cases")
    return data


def manifest_splits(manifest: dict[str, Any]) -> dict[str, list[str]]:
    """Return {'development': [...], 'validation': [...]} from a loaded manifest."""
    return {
        "development": list(manifest["development_cases"]),
        "validation": list(manifest["validation_cases"]),
    }


def duration_estimates(manifest: dict[str, Any]) -> dict[str, float]:
    """Return per-case LPT duration estimates in seconds."""
    raw = manifest.get("estimated_duration_seconds") or {}
    return {str(k): float(v) for k, v in raw.items()}
