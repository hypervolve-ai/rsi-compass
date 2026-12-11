#!/usr/bin/env python3
"""Check the mounted assets for the current phase and record what the container actually sees.

Runs from the entrypoint in both images. It writes `/opt/task-assets.json`, which the host-side
adapter reads back as the container's own receipt of its mounts: which split it can reach, the
digests of the tables it will train or score on, and the model directories available to it.

The phase is inferred from the mounts, not from an environment variable, so a research container
cannot claim to be a verifier. It also asserts the negative: a research container must not be able
to see the hidden split, and a verifier must not be able to see the training split.
"""

import hashlib
import json
from pathlib import Path
import sys

ASSETS = Path("/opt/proteingym")
RESEARCH = ASSETS / "research"
HIDDEN = ASSETS / "hidden"
MODELS = Path("/opt/esm")
RECEIPT = Path("/opt/task-assets.json")
DIGEST_SUFFIXES = (".parquet", ".json", ".txt")
MAX_DIGEST_BYTES = 512 * 1024 * 1024


def digest(path: Path) -> str | None:
    if path.stat().st_size > MAX_DIGEST_BYTES:
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def writable(path: Path) -> bool:
    """Probe with a real write: as root, access(W_OK) reports a read-only bind as writable."""
    probe = path / ".proteingym-write-probe"
    try:
        probe.touch()
    except OSError:
        return False
    probe.unlink(missing_ok=True)
    return True


def describe(root: Path) -> dict:
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        record = {"bytes": path.stat().st_size}
        if path.suffix in DIGEST_SUFFIXES:
            record["sha256"] = digest(path)
        files[str(path.relative_to(root))] = record
    return files


def main() -> int:
    if HIDDEN.is_dir():
        phase = "verifier"
        if RESEARCH.exists():
            print("A verifier container must not mount the training split", file=sys.stderr)
            return 1
        required = ["hidden_inputs.parquet", "hidden_labels.parquet", "assays.json"]
        root = HIDDEN
    elif RESEARCH.is_dir():
        phase = "research"
        if HIDDEN.exists():
            print("A research container must not mount the hidden split", file=sys.stderr)
            return 1
        required = ["train.parquet", "assays.json"]
        root = RESEARCH
    else:
        print(f"No prepared split is mounted under {ASSETS}", file=sys.stderr)
        return 1

    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        print(f"Mounted split is incomplete: {', '.join(missing)}", file=sys.stderr)
        return 1

    models = (
        sorted(path.name for path in MODELS.iterdir() if path.is_dir()) if MODELS.is_dir() else []
    )
    if not models:
        print(f"No protein language models are mounted under {MODELS}", file=sys.stderr)
        return 1

    receipt = {
        "phase": phase,
        "split_root": str(root),
        "files": describe(root),
        "models": {
            name: {
                "files": sorted(
                    child.name for child in (MODELS / name).iterdir() if child.is_file()
                )
            }
            for name in models
        },
        "writable": {
            path: writable(Path(path))
            for path in ("/app/work", "/app/output", str(root), str(MODELS))
        },
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    # The split must be read-only in both phases: nothing in a trial may rewrite its own inputs.
    for mount in (str(root), str(MODELS)):
        if receipt["writable"][mount]:
            print(f"Mounted asset must be read-only: {mount}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
