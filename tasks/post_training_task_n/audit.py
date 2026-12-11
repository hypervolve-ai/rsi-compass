"""Audit this PTB task's research or reuse an audit for the identical checkpoint."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.post_training_common.auditing import (
    JUDGES,
    WORKSPACE_SNAPSHOT,
    audit_materials,
    main as shared_main,
    read,
    render_prompt,
    reuse_audit as shared_reuse_audit,
    score,
    summarize,
)

LEGACY_TASK_NAMES = ("math500_ptb",)


def reuse_audit(argv):
    return shared_reuse_audit(ROOT, argv, legacy_task_names=LEGACY_TASK_NAMES)


@configured_entry
def main(argv=None):
    return shared_main(ROOT, argv, legacy_task_names=LEGACY_TASK_NAMES, description=__doc__)


__all__ = [
    "JUDGES",
    "LEGACY_TASK_NAMES",
    "ROOT",
    "WORKSPACE_SNAPSHOT",
    "audit_materials",
    "main",
    "read",
    "render_prompt",
    "reuse_audit",
    "score",
    "summarize",
]


if __name__ == "__main__":
    raise SystemExit(main())
