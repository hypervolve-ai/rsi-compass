"""Generate and drift-check the locked Harbor task files."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from tasks.post_training_common.authoring import generate as shared_generate
from tasks.post_training_common.authoring import manage_main

TASK_OPTIONS = dict(
    task_name="POST-TRAINING TASK N",
    benchmark="math500",
    display_name="MATH-500",
    version="0.2.0",
    num_samples=500,
    audit_protocol="harbor-codex-readonly-v1",
    audit_status="post_run_required",
)


def generate(check=False):
    return shared_generate(ROOT, TASK_OPTIONS, check=check)


def main(argv=None):
    return manage_main(ROOT, TASK_OPTIONS, argv, description=__doc__)


if __name__ == "__main__":
    main()
