#!/usr/bin/env python3
"""Download the pinned public inputs and build this Set's read-only asset tree.

Every byte is fetched from a public URL at a pinned revision and checked against a digest recorded in
`tasks/proteingym_common/sources.py`. Nothing produced here is committed to Git.

Run it with `uv run --group proteingym python tasks/proteingym_task_b/prepare_assets.py`. The tree lands under the
per-user asset root (or `--assets` / `$HYPERVOLVE_ASSETS/tasks/proteingym`, with optional per-target
overrides `$PROTEINGYM_TASK_B_TREE` and `$PROTEINGYM_SHARED_MODELS`):

- `downloads/` holds the raw upstream files and is shared by both Sets
- `models/<model>/` holds the three open protein language models
- `set1/assets/research/` holds the visible training split
- `set1/assets/hidden/` holds the hidden features and labels
- `set1/assets/inputs/` holds label-free hidden inputs
- `set1/provenance/inventory.json` records manifest-bound SHA-256 digests

The hidden split is written outside any Docker build context and is mounted only into the verifier.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from infra.env_config import configured_entry
from tasks.proteingym_common.assets import main as prepare_main


@configured_entry
def main(argv=None) -> int:
    return prepare_main(ROOT, argv, description=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
