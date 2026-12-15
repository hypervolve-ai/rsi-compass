"""Asset root locations outside the repository and Docker build contexts.

All sources -- prepared user caches (`prepare_assets.py`) and read-only shared cluster trees under
`/hypervolve/share/tasks/Terminus2OPT/` -- share one unified split layout:

    <root>/
      assets/infer/                         development split (visible to host Dev evaluator)
      evaluate/                             held-out validation split (verifier only)

Host path resolution follows the repository-wide convention across all 10 Harbor tasks:
- Explicit per-task override (`TERMINUS2OPT_TASK_B_ASSETS` / `TERMINUS2OPT_TASK_N_ASSETS`) wins.
- Otherwise, read paths auto-discover `$HYPERVOLVE_ASSETS/<rel>` or
  `~/.cache/rsi-compass/assets/<rel>`, falling back to `/hypervolve/share/<rel>`.
- Write paths (`prepare_assets.py`) always target the writable user cache unless overridden and
  refuse to mutate `/hypervolve/share/tasks/Terminus2OPT`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from infra.asset_paths import SHARED_ROOT, default_assets_dir, effective_environ

from .spec import Terminus2OptSpec

SHARED_ASSET_ROOT = SHARED_ROOT / "tasks" / "Terminus2OPT"


def default_asset_root(spec: Terminus2OptSpec, environ: Mapping[str, str] | None = None) -> Path:
    """Return the default writable per-user cache root aligned with `HYPERVOLVE_ASSETS`."""
    return default_assets_dir(environ) / spec.shared_tree_relpath


def research_assets_dir(root: Path) -> Path:
    """Development split directory (`<root>/assets/infer`)."""
    return Path(root) / "assets" / "infer"


def verifier_assets_dir(root: Path) -> Path:
    """Held-out validation split directory (`<root>/evaluate`)."""
    return Path(root) / "evaluate"


def da_rubric_path(split_dir: Path, case_id: str) -> Path:
    """Locate a BiomniBench-DA rubric inside either `data_by_case/<id>/` or `dev_rubrics/`."""
    split_dir = Path(split_dir)
    in_case = split_dir / "data_by_case" / case_id / "rubric.txt"
    if in_case.is_file():
        return in_case
    return split_dir / "dev_rubrics" / f"{case_id}.txt"


def has_asset_tree(root: Path) -> bool:
    """Return True when both development and validation split directories exist under `root`."""
    return research_assets_dir(root).is_dir() and verifier_assets_dir(root).is_dir()


def asset_root(
    spec: Terminus2OptSpec,
    override: Path | None = None,
    *,
    writable: bool = False,
    shared_root: Path | None = SHARED_ROOT,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the external asset root for a Terminus2OPT task.

    Reads honor `override`, then `TERMINUS2OPT_TASK_{B,N}_ASSETS` (from `.env` or shell), then a
    populated user cache under `$HYPERVOLVE_ASSETS` / `~/.cache/rsi-compass/assets`, then the
    read-only shared cluster tree under `/hypervolve/share/tasks/Terminus2OPT/`. Writes never fall
    back to the shared cluster tree.
    """
    if override is not None:
        return Path(override).expanduser().resolve()
    # Read from effective_environ() (repository .env / --env-file merged with os.environ) so
    # TERMINUS2OPT_TASK_{B,N}_ASSETS and HYPERVOLVE_ASSETS defined in .env take effect.
    env = effective_environ(environ)
    env_value = str(env.get(spec.asset_env_var) or "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()
    user_root = default_asset_root(spec, env).resolve()
    if writable or has_asset_tree(user_root):
        return user_root
    if shared_root is not None:
        shared = (Path(shared_root).expanduser() / spec.shared_tree_relpath).resolve()
        if has_asset_tree(shared):
            return shared
    return user_root


def vendor_dir() -> Path:
    return Path(__file__).resolve().parent / "vendor"


def seed_dir() -> Path:
    return vendor_dir() / "seed"


def llm_judge_path() -> Path:
    return vendor_dir() / "llm_judge.py"
