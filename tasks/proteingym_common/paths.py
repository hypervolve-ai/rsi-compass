"""Where the prepared ProteinGym assets live on the host.

The assets are large and must never be committed, so they are kept outside the checkout. The default
is a per-user cache directory, which works the same way on any host without a shared filesystem or a
repository-specific convention; `PROTEINGYM_ASSETS` overrides it for a different disk.
"""

import os
from pathlib import Path

ASSET_ENV = "PROTEINGYM_ASSETS"
ASSET_VERSION = "v1"
MODELS_DIR = "models"
LEGACY_TASK_NAMES = {
    "proteingym_task_b": "proteingym_set1",
    "proteingym_task_n": "proteingym_set2",
}


def legacy_task_name(task_name: str) -> str:
    """Stable identity for prepared assets and trials written before task renaming."""
    return LEGACY_TASK_NAMES.get(task_name, task_name)


def default_asset_root() -> Path:
    cache = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "rsi-compass" / "proteingym" / ASSET_VERSION


def asset_root(override: str | os.PathLike | None = None) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    configured = os.environ.get(ASSET_ENV)
    if configured:
        return Path(configured).expanduser().resolve()
    return default_asset_root().resolve()


def set_root(task_name: str, scope_version: str, override=None) -> Path:
    """Per-scope asset directory for one Set.

    The scope version is part of the path, so a tree prepared for an earlier assay list cannot be
    picked up by a task version that defines a different list. `verify_inventory` additionally binds
    a prepared tree to the exact manifest that produced it, so a same-named directory built from a
    different manifest is rejected instead of silently scored.
    Task display names may change; the cache namespace remains the original Set name.
    """
    if not scope_version:
        raise ValueError("A Set's asset directory requires its scope version")
    return asset_root(override) / legacy_task_name(task_name) / scope_version
