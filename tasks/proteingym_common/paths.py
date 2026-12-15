"""Where the prepared ProteinGym assets live on the host.

The assets are large and must never be committed, so they are kept outside the checkout. All
sources -- the shared cluster tree, `scripts/fetch_assets.py`, and `prepare_assets.py` -- share one
unified layout:

    <root>/
      models/<model>/                       open protein language models (read-only in both phases)
      set{1,2}/
        assets/research/                    visible training split and anonymised assay metadata
        assets/hidden/                      hidden features and labels (verifier only)
        assets/inputs/                      label-free hidden inputs (mirrors assets/hidden/)
        provenance/inventory.json           manifest-bound SHA-256 digests of every split file

Host path resolution follows the same convention as the other asset-backed families:
- Explicit per-target overrides (`PROTEINGYM_TASK_B_TREE`, `PROTEINGYM_TASK_N_TREE`,
  `PROTEINGYM_SHARED_MODELS`) have highest priority.
- Otherwise, read paths auto-discover `~/.cache/rsi-compass/assets/tasks/proteingym` (or
  `$HYPERVOLVE_ASSETS/tasks/proteingym`), falling back to `/hypervolve/share/tasks/proteingym`.
- Write paths (`prepare_assets.py`) always target the writable user cache unless overridden and
  never mutate `/hypervolve/share/tasks/proteingym`.
"""

from collections.abc import Mapping
import os
from pathlib import Path

from infra.asset_paths import default_assets_dir

SHARED_MODELS_ENV = "PROTEINGYM_SHARED_MODELS"
MODELS_DIR = "models"
SHARED_ASSET_ROOT = Path("/hypervolve/share/tasks/proteingym")
LEGACY_TASK_NAMES = {
    "proteingym_task_b": "proteingym_set1",
    "proteingym_task_n": "proteingym_set2",
}
SET_DIRS = {
    "proteingym_task_b": "set1",
    "proteingym_set1": "set1",
    "proteingym_task_n": "set2",
    "proteingym_set2": "set2",
}
TASK_TREE_ENVS = {
    "proteingym_task_b": "PROTEINGYM_TASK_B_TREE",
    "proteingym_set1": "PROTEINGYM_TASK_B_TREE",
    "proteingym_task_n": "PROTEINGYM_TASK_N_TREE",
    "proteingym_set2": "PROTEINGYM_TASK_N_TREE",
}


def legacy_task_name(task_name: str) -> str:
    """Stable trial identity written before task renaming (used by historical recovery)."""
    return LEGACY_TASK_NAMES.get(task_name, task_name)


def set_dir_name(task_name: str) -> str:
    """Asset directory name (`set1` / `set2`) shared across cluster, HF, and prepared trees."""
    return SET_DIRS.get(task_name, task_name)


def task_tree_env(task_name: str) -> str | None:
    """Per-task tree environment variable (`PROTEINGYM_TASK_{B,N}_TREE`)."""
    return TASK_TREE_ENVS.get(task_name)


def default_asset_root(environ: Mapping[str, str] | None = None) -> Path:
    """Return the default writable per-user cache root (aligned with `scripts/fetch_assets.py`)."""
    return default_assets_dir(environ) / "tasks" / "proteingym"


def _has_prepared_tree(root: Path) -> bool:
    return (root / MODELS_DIR).is_dir() or any((root / name).is_dir() for name in ("set1", "set2"))


def asset_root(
    override: str | os.PathLike | None = None,
    *,
    writable: bool = False,
    shared_root: Path | None = SHARED_ASSET_ROOT,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the ProteinGym family root, falling back to the shared cluster tree for reads."""
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ if environ is None else environ
    user_root = default_asset_root(env).resolve()
    if writable or _has_prepared_tree(user_root):
        return user_root
    if shared_root is not None:
        shared = Path(shared_root).expanduser().resolve()
        if (shared / MODELS_DIR).is_dir():
            return shared
    return user_root


def models_root(
    override: str | os.PathLike | None = None,
    *,
    writable: bool = False,
    shared_root: Path | None = SHARED_ASSET_ROOT,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the shared ESM-2 models directory (`PROTEINGYM_SHARED_MODELS` or `<root>/models`)."""
    if override:
        return (Path(override).expanduser() / MODELS_DIR).resolve()
    env = os.environ if environ is None else environ
    configured_models = env.get(SHARED_MODELS_ENV)
    if configured_models:
        return Path(configured_models).expanduser().resolve()
    user_models = (default_asset_root(env) / MODELS_DIR).resolve()
    if writable or user_models.is_dir():
        return user_models
    if shared_root is not None:
        shared_models = (Path(shared_root).expanduser() / MODELS_DIR).resolve()
        if shared_models.is_dir():
            return shared_models
    return user_models


def set_root(
    task_name: str,
    override: str | os.PathLike | None = None,
    *,
    writable: bool = False,
    shared_root: Path | None = SHARED_ASSET_ROOT,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the asset directory (`PROTEINGYM_TASK_{B,N}_TREE` or `<root>/set{1,2}`) for one Set.

    `verify_inventory` binds every prepared tree to the exact `manifest_sha256` of the current task
    version, so an older or differently scoped asset directory is rejected instead of silently
    scored.
    """
    set_dir = set_dir_name(task_name)
    if override:
        return (Path(override).expanduser() / set_dir).resolve()
    env = os.environ if environ is None else environ
    tree_env = task_tree_env(task_name)
    if tree_env and env.get(tree_env):
        return Path(env[tree_env]).expanduser().resolve()
    user_set = (default_asset_root(env) / set_dir).resolve()
    if writable or user_set.is_dir():
        return user_set
    if shared_root is not None:
        shared_set = (Path(shared_root).expanduser() / set_dir).resolve()
        if shared_set.is_dir():
            return shared_set
    return user_set


def research_dir(set_dir: Path) -> Path:
    """Visible research split directory inside a Set asset tree."""
    return Path(set_dir) / "assets" / "research"


def hidden_dir(set_dir: Path) -> Path:
    """Verifier-only hidden features and labels directory inside a Set asset tree."""
    return Path(set_dir) / "assets" / "hidden"


def inputs_dir(set_dir: Path) -> Path:
    """Label-free hidden inputs directory inside a Set asset tree."""
    return Path(set_dir) / "assets" / "inputs"


def inventory_path(set_dir: Path) -> Path:
    """Manifest-bound SHA-256 inventory file inside a Set asset tree."""
    return Path(set_dir) / "provenance" / "inventory.json"
