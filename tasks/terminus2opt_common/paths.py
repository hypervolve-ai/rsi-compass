"""Asset root locations outside the repository and Docker build contexts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from infra.env_config import current_environment

from .spec import Terminus2OptSpec

DEFAULT_CACHE_HOME = Path("~/.cache/rsi-compass/terminus2opt/v1")


def asset_root(
    spec: Terminus2OptSpec,
    override: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Return the prepared external asset root for a Terminus2OPT task."""
    if override is not None:
        return Path(override).expanduser().resolve()
    # Read from infra.env_config.current_environment() rather than os.environ alone so
    # TERMINUS2OPT_TASK_{B,N}_ASSETS defined in repository .env or --env-file takes effect.
    env = current_environment() if environ is None else environ
    env_value = str(env.get(spec.asset_env_var) or "").strip()
    if env_value:
        return Path(env_value).expanduser().resolve()
    return (DEFAULT_CACHE_HOME.expanduser() / spec.task_dir).resolve()


def research_assets_dir(root: Path) -> Path:
    return Path(root) / "research"


def verifier_assets_dir(root: Path) -> Path:
    return Path(root) / "verifier"


def vendor_dir() -> Path:
    return Path(__file__).resolve().parent / "vendor"


def seed_dir() -> Path:
    return vendor_dir() / "seed"


def llm_judge_path() -> Path:
    return vendor_dir() / "llm_judge.py"
