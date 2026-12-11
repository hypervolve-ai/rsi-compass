"""Run the source JEV three-judge policy against the exact scored Harbor submission."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.jev_rsi_common.auditing import (
    WORKSPACE_SNAPSHOT,
    main as shared_main,
    render_prompt,
)
from tasks.jev_rsi_task_n.tests.grade import hashes


@configured_entry
def main(argv=None):
    return shared_main(ROOT, argv, hashes_fn=hashes, description=__doc__)


__all__ = ["ROOT", "WORKSPACE_SNAPSHOT", "main", "render_prompt"]


if __name__ == "__main__":
    raise SystemExit(main())
