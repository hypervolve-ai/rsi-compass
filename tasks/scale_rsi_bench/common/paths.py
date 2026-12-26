"""Portable asset path resolution for Scale RSI Bench tasks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from infra.asset_paths import default_assets_dir, effective_environ

from .spec import ScaleRsiTaskSpec

ASSETS_ENV = "SCALE_RSI_ASSETS"
DEFAULT_SUBDIR = "scale_rsi_bench"


def assets_base(environ: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared Scale RSI Bench asset root without hardcoding personal paths."""
    env = effective_environ(environ)
    explicit = (env.get(ASSETS_ENV) or "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return (default_assets_dir(env) / DEFAULT_SUBDIR).resolve()


def task_asset_root(
    spec: ScaleRsiTaskSpec,
    override: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return the prepared asset directory for one Scale RSI Bench task."""
    if override is not None:
        return Path(override).expanduser().resolve()
    return assets_base(environ=environ) / spec.task_dir_name


def research_dir(root: Path) -> Path:
    return Path(root) / "research"


def hidden_dir(root: Path) -> Path:
    return Path(root) / "hidden"


def models_dir(root: Path) -> Path:
    return Path(root) / "models"


def pyoverlay_dir(root: Path) -> Path:
    return Path(root) / "pyoverlay"


def inventory_path(root: Path) -> Path:
    return Path(root) / "inventory.json"
