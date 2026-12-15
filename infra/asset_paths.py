"""Unified host asset-path discovery across local HF cache and `/hypervolve/share`.

All ten Harbor tasks share one host asset convention under `$HYPERVOLVE_ASSETS` (or
`${XDG_CACHE_HOME:-~/.cache}/rsi-compass/assets`), mirroring `/hypervolve/share/` 1:1. Any host path
whose declared default lives under `/hypervolve/share/<rel>` resolves automatically without
requiring manual `source` of per-task env files, honoring both shell variables and repository `.env`
/ `--env-file` (with shell variables taking precedence):

1. Explicit task-specific environment variable(s) (e.g. `PTB_TASK_B_TREE`, `JEV_TRAIN_ENV`,
   `CUA_RUNTIME`, `PROTEINGYM_TASK_B_TREE`, `PROTEINGYM_SHARED_MODELS`) always win verbatim.
2. When `default_path` is under `/hypervolve/share/<rel>`:
   - Check the local fetched-asset root (`$HYPERVOLVE_ASSETS/<rel>` or
     `${XDG_CACHE_HOME:-~/.cache}/rsi-compass/assets/<rel>`). If present, use it automatically.
   - Otherwise, if `/hypervolve/share/<rel>` exists on a shared cluster, use it automatically.
   - Otherwise, if `$HYPERVOLVE_ASSETS` is explicitly set, return `$HYPERVOLVE_ASSETS/<rel>`; else
     return `default_path` so missing-asset errors remain predictable.
3. Non-`/hypervolve/share/...` `default_path` values (such as isolated test fixtures) are returned
   untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
from pathlib import Path, PurePosixPath

ASSETS_ENV_VAR = "HYPERVOLVE_ASSETS"
SHARED_ROOT = Path("/hypervolve/share")


def effective_environ(environ: Mapping[str, str] | None = None) -> Mapping[str, str]:
    """Return the active environment map, merging repository `.env` with `os.environ`.

    Callers may pass an explicit `environ` mapping to bypass process/dotenv lookup (for example,
    isolated tests or launchers that already computed `current_environment()`). Falls back cleanly
    to `os.environ` only when `python-dotenv` is not installed in a minimal interpreter.
    """
    if environ is not None:
        return environ
    try:
        from infra.env_config import current_environment
    except ModuleNotFoundError as exc:
        if exc.name == "dotenv":
            return os.environ
        raise
    return current_environment()


def default_assets_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Return the host cache root used by `scripts/fetch_assets.py`."""
    env = effective_environ(environ)
    configured = env.get(ASSETS_ENV_VAR)
    if configured:
        return Path(configured).expanduser().resolve()
    cache = env.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return (Path(cache) / "rsi-compass" / "assets").resolve()


def shared_relative_path(path: str | os.PathLike[str]) -> PurePosixPath | None:
    """Return the relative path inside `/hypervolve/share/` if `path` is under it, else None."""
    posix = PurePosixPath(os.fspath(path))
    shared_posix = PurePosixPath(SHARED_ROOT.as_posix())
    if posix == shared_posix or not posix.is_relative_to(shared_posix):
        return None
    return posix.relative_to(shared_posix)


def resolve_asset_path(
    default_path: str | os.PathLike[str],
    *,
    env_keys: Sequence[str] = (),
    subpath: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
    shared_root: Path = SHARED_ROOT,
) -> Path:
    """Resolve an external task asset or runtime path with automatic local/shared discovery."""
    env = effective_environ(environ)
    suffix = Path(subpath) if subpath and str(subpath) != "." else None

    for key in env_keys:
        value = env.get(key)
        if value:
            base = Path(value).expanduser()
            return (base / suffix if suffix is not None else base).resolve()

    default = Path(default_path).expanduser()
    default_target = (default / suffix if suffix is not None else default).resolve()

    # Only apply automatic cache <-> shared-cluster discovery for paths declared under
    # `/hypervolve/share/...`; synthetic test fixtures or custom defaults pass through untouched.
    rel_base = shared_relative_path(default_path)
    if rel_base is None:
        return default_target

    assets_root = default_assets_dir(env)
    local_base = assets_root / Path(rel_base.as_posix())
    local_target = (local_base / suffix if suffix is not None else local_base).resolve()
    if local_target.exists():
        return local_target

    shared_base = Path(shared_root).expanduser() / Path(rel_base.as_posix())
    shared_target = (shared_base / suffix if suffix is not None else shared_base).resolve()
    if shared_target.exists():
        return shared_target

    if env.get(ASSETS_ENV_VAR):
        return local_target
    return default_target
