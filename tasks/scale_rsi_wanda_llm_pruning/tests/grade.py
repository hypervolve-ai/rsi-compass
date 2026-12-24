#!/usr/bin/env python3
"""Explicit verifier wrapper for Scale RSI Bench tasks.

Executes the staged upstream verifier script verbatim without altering Harbor's numeric
`/logs/verifier/reward.json`, then records separate evaluation status and submission SHA-256 digests
in `/logs/verifier/status.json`. Python 3.10+ standard library only.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

SUBMISSION_ROOT = Path("/workspace/submission")
VERIFIER_OUT = Path("/logs/verifier")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_submission(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if not root.is_dir():
        return hashes
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_file() and not path.is_symlink():
            hashes[path.relative_to(root).as_posix()] = _sha256_file(path)
    return hashes


def _classify_status(reward: object, exit_code: int) -> str:
    if isinstance(reward, dict) and "reward" in reward:
        if (
            float(reward.get("infrastructure_error", 0) or 0) != 0
            or float(reward.get("infrastructure_failure", 0) or 0) != 0
        ):
            return "infrastructure_error"
        if float(reward.get("invalid", 0) or 0) != 0:
            return "invalid_submission"
        if exit_code == 0:
            return "completed"
    return "infrastructure_error"


@contextmanager
def _stage_upstream_as_test_sh(tests_dir: Path, upstream_script: Path) -> Iterator[Path]:
    """Expose the verbatim upstream verifier script at `<tests_dir>/test.sh` while executing.

    The wrapper `test.sh` immediately `exec`s `/opt/task-tests/grade.py`, so swapping
    `<tests_dir>/test.sh` during the subprocess lets upstream evaluators that self-verify `test.sh`
    (for example `sha256sum -c SHA256SUMS`) or inspect `$0` see the exact upstream file, while
    restoring the wrapper afterwards keeps repeated verifier invocations going through `grade.py`.
    """
    target = tests_dir / "test.sh"
    try:
        same_dir = upstream_script.parent.resolve() == tests_dir.resolve()
        already_target = upstream_script.resolve() == target.resolve()
    except OSError:
        same_dir = False
        already_target = False

    if not same_dir or already_target:
        yield upstream_script
        return

    had_original = False
    original_bytes = b""
    original_mode = 0o700
    swapped = False
    try:
        if target.exists() and not target.is_symlink():
            had_original = True
            original_bytes = target.read_bytes()
            original_mode = stat.S_IMODE(target.stat().st_mode)
        upstream_bytes = upstream_script.read_bytes()
        upstream_mode = stat.S_IMODE(upstream_script.stat().st_mode) or 0o700
        target.write_bytes(upstream_bytes)
        os.chmod(target, upstream_mode)
        swapped = True
    except OSError:
        yield upstream_script
        return

    try:
        yield target
    finally:
        if swapped:
            try:
                if had_original:
                    target.write_bytes(original_bytes)
                    os.chmod(target, original_mode)
                elif target.exists():
                    target.unlink()
            except OSError:
                pass


def main() -> int:
    VERIFIER_OUT.mkdir(parents=True, exist_ok=True)
    tests_dir = Path(os.environ.get("SCALE_RSI_TESTS_DIR", "/tests"))
    upstream_script = Path(
        os.environ.get("SCALE_RSI_UPSTREAM_TEST", str(tests_dir / "upstream_test.sh"))
    )

    submission_hashes = _hash_submission(SUBMISSION_ROOT)
    if not upstream_script.is_file():
        print(
            f"ERROR: staged upstream verifier script not found: {upstream_script}",
            file=sys.stderr,
        )
        record = {
            "evaluation_status": "infrastructure_error",
            "upstream_exit_code": 1,
            "has_reward_json": False,
            "submission_files": len(submission_hashes),
            "submission_sha256": submission_hashes,
        }
        status_path = VERIFIER_OUT / "status.json"
        status_path.write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.chmod(status_path, 0o644)
        return 1

    with _stage_upstream_as_test_sh(tests_dir, upstream_script) as exec_script:
        result = subprocess.run(
            ["bash", str(exec_script)],
            cwd=str(exec_script.parent),
            check=False,
        )

    reward_path = VERIFIER_OUT / "reward.json"
    reward = None
    if reward_path.is_file():
        try:
            reward = json.loads(reward_path.read_text(encoding="utf-8"))
        except Exception:
            reward = None

    record = {
        "evaluation_status": _classify_status(reward, result.returncode),
        "upstream_exit_code": int(result.returncode),
        "has_reward_json": reward_path.is_file(),
        "submission_files": len(submission_hashes),
        "submission_sha256": submission_hashes,
    }
    status_path = VERIFIER_OUT / "status.json"
    status_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(status_path, 0o644)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
