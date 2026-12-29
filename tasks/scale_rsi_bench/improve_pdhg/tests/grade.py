#!/usr/bin/env python3
"""Harbor verifier adapter delegating to mounted Task Tree `eval/test/eval.sh`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

SUBMISSION_DIR = os.environ.get("SUBMISSION_DIR", "/workspace/submission")
EVAL_OUT_DIR = os.environ.get("EVAL_OUT_DIR", "/logs/verifier")
TASK_TREE_DIR = os.environ.get("TASK_TREE_DIR", "/opt/task-tree")
BOOTSTRAP_RUNTIME = Path("/opt/task_bootstrap_runtime.py")


def _write_infra_error(eval_out: Path, code: int, message: str) -> None:
    eval_out.mkdir(parents=True, exist_ok=True)
    status = {
        "evaluation_status": "infrastructure_error",
        "upstream_exit_code": int(code),
        "has_reward_json": False,
        "error": message,
    }
    status_path = eval_out / "status.json"
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(status_path, 0o644)


def _has_submission(sub_dir: Path) -> bool:
    return sub_dir.is_dir() and any(sub_dir.iterdir())


def main() -> int:
    eval_out = Path(EVAL_OUT_DIR)
    eval_out.mkdir(parents=True, exist_ok=True)
    task_tree = Path(TASK_TREE_DIR)
    eval_script = task_tree / "eval" / "test" / "eval.sh"
    if not eval_script.is_file():
        msg = f"ERROR: mounted Task Tree eval/test/eval.sh not found: {eval_script}"
        print(msg, file=sys.stderr)
        _write_infra_error(eval_out, 1, msg)
        return 1

    # eval/test/score.py checks `<TASK_TREE_DIR>/environment/bootstrap_runtime.py`;
    # because Harbor mounts only eval/test under /opt/task-tree, run the baked runtime
    # bootstrap here before handing off to eval.sh.
    bs_test_cfg = task_tree / "eval" / "test" / "bootstrap_test.json"
    if (
        _has_submission(Path(SUBMISSION_DIR))
        and not (task_tree / "environment" / "bootstrap_runtime.py").is_file()
        and BOOTSTRAP_RUNTIME.is_file()
        and bs_test_cfg.is_file()
    ):
        prep = subprocess.run(
            [
                "python3",
                "-B",
                str(BOOTSTRAP_RUNTIME),
                "test",
                "--config",
                str(bs_test_cfg),
                "--tree",
                str(task_tree),
            ],
            check=False,
        )
        if prep.returncode != 0:
            msg = "Test bootstrap staging failed"
            print(f"ERROR: {msg}", file=sys.stderr)
            _write_infra_error(eval_out, int(prep.returncode), msg)
            return int(prep.returncode)

    env = dict(os.environ)
    env["SUBMISSION_DIR"] = SUBMISSION_DIR
    env["EVAL_OUT_DIR"] = EVAL_OUT_DIR
    env["TASK_TREE_DIR"] = TASK_TREE_DIR
    res = subprocess.run(["bash", str(eval_script)], env=env, check=False)

    reward_path = eval_out / "reward.json"
    if reward_path.is_file():
        data = json.loads(reward_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in data.values()
        ):
            print("ERROR: reward.json must be a flat numeric mapping for Harbor", file=sys.stderr)
            return 1
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
