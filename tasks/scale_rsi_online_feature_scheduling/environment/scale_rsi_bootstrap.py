#!/usr/bin/env python3
"""Declarative container bootstrap executor for Scale RSI Bench tasks.

Reads a per-task JSON manifest (`/opt/scale-rsi-bootstrap.json`) and prepares either the research
workspace or the isolated hidden verifier environment without task-name branching. Python 3.10+
standard library only so every upstream container runtime can execute it.
"""

from __future__ import annotations

import glob as glob_mod
import grp
import json
import os
from pathlib import Path
import pwd
import shutil
import site
import stat
import subprocess
import sys
import time
from typing import Any


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> int:
    run_env = None
    if env:
        run_env = dict(os.environ)
        run_env.update({str(k): str(v) for k, v in env.items()})
    result = subprocess.run(cmd, cwd=cwd, env=run_env, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"Command failed (exit {result.returncode}): {' '.join(cmd)}")
    return result.returncode


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _group_exists(name: str) -> bool:
    try:
        grp.getgrnam(name)
        return True
    except KeyError:
        return False


def _gid_exists(gid: int) -> bool:
    try:
        grp.getgrgid(gid)
        return True
    except KeyError:
        return False


def _user_exists(name: str) -> bool:
    try:
        pwd.getpwnam(name)
        return True
    except KeyError:
        return False


def _uid_exists(uid: int) -> bool:
    try:
        pwd.getpwuid(uid)
        return True
    except KeyError:
        return False


def _ensure_users(config: dict[str, Any]) -> None:
    created_groups: dict[int, str] = {}
    for entry in config.get("groups") or ():
        gname = str(entry["name"])
        raw_gid = entry.get("gid")
        if _group_exists(gname):
            if raw_gid is not None:
                created_groups[int(raw_gid)] = gname
            continue
        cmd = ["groupadd"]
        if raw_gid is not None and not _gid_exists(int(raw_gid)):
            cmd.extend(["-g", str(int(raw_gid))])
        cmd.append(gname)
        _run(cmd)
        if raw_gid is not None:
            created_groups[int(raw_gid)] = gname

    for group in config.get("user_ranges") or ():
        prefix = str(group["prefix"])
        start = int(group.get("start", 0))
        count = int(group["count"])
        width = int(group.get("width", 0))
        shell = str(group.get("shell", "/bin/bash"))
        home = group.get("home")
        uid_start = group.get("uid_start")
        gid = group.get("gid")
        for offset in range(count):
            idx = start + offset
            uname = f"{prefix}{idx:0{width}d}" if width > 0 else f"{prefix}{idx}"
            if _user_exists(uname):
                continue
            cmd = ["useradd", "--no-create-home", "--shell", shell]
            if uid_start is not None:
                cand_uid = int(uid_start) + offset
                if not _uid_exists(cand_uid):
                    cmd.extend(["-u", str(cand_uid)])
            if gid is not None:
                gref = created_groups.get(int(gid), str(gid)) if isinstance(gid, int) else str(gid)
                cmd.extend(["-g", gref])
            if home:
                cmd.extend(["--home-dir", str(home)])
            cmd.append(uname)
            _run(cmd)

    for entry in config.get("service_users") or ():
        uname = str(entry["name"])
        shell = str(entry.get("shell", "/usr/sbin/nologin"))
        create_home = bool(entry.get("create_home", shell == "/bin/bash"))
        if _user_exists(uname):
            continue
        cmd = ["useradd", "--create-home" if create_home else "--no-create-home", "--shell", shell]
        if entry.get("system"):
            cmd.append("--system")
        if entry.get("uid") is not None and not _uid_exists(int(entry["uid"])):
            cmd.extend(["-u", str(int(entry["uid"]))])
        if entry.get("gid") is not None:
            raw_gid = entry["gid"]
            gref = (
                created_groups.get(int(raw_gid), str(raw_gid))
                if isinstance(raw_gid, int)
                else str(raw_gid)
            )
            cmd.extend(["-g", gref])
        if entry.get("home"):
            cmd.extend(["--home-dir", str(entry["home"])])
        cmd.append(uname)
        _run(cmd)


def _install_pyoverlay(config: dict[str, Any]) -> None:
    has_overlay = (
        bool(config.get("has_py_overlay")) or os.environ.get("SCALE_RSI_HAS_PYOVERLAY") == "1"
    )
    overlay_site = Path("/opt/scale-rsi-pyoverlay/site-packages")
    if not has_overlay or not overlay_site.is_dir():
        return
    for directory in site.getsitepackages():
        target = Path(directory)
        if target.is_dir():
            (target / "scale_rsi_overlay.pth").write_text(
                str(overlay_site) + "\n", encoding="utf-8"
            )
    pylib_src = Path("/opt/scale-rsi-pyoverlay/pylib")
    if pylib_src.is_dir():
        pylib_dst = Path("/opt/pylib")
        _remove_path(pylib_dst)
        os.symlink(str(pylib_src), str(pylib_dst))


def _copy_entry(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink():
        _remove_path(dst)
        os.symlink(os.readlink(src), dst)
    elif src.is_dir():
        shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
    else:
        _remove_path(dst)
        shutil.copy2(src, dst)


def _copy_tree(
    src: Path,
    dst: Path,
    *,
    symlink_children: set[str],
    exclude_children: set[str],
    clean_dst: bool,
    optional: bool,
) -> None:
    if not src.is_dir():
        if optional:
            return
        raise FileNotFoundError(f"Expected source directory does not exist: {src}")
    if clean_dst and (dst.exists() or dst.is_symlink()):
        _remove_path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    nested_symlink_parents = {rel.split("/", 1)[0] for rel in symlink_children if "/" in rel}
    nested_exclude_parents = {rel.split("/", 1)[0] for rel in exclude_children if "/" in rel}

    def _walk(cur_src: Path, cur_dst: Path, rel_prefix: str) -> None:
        cur_dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(cur_src.iterdir(), key=lambda p: p.name):
            rel = f"{rel_prefix}/{item.name}" if rel_prefix else item.name
            if rel in exclude_children:
                continue
            target = cur_dst / item.name
            if rel in symlink_children:
                _remove_path(target)
                os.symlink(str(item), str(target))
                continue
            if (
                item.is_dir()
                and not item.is_symlink()
                and (
                    rel in nested_symlink_parents
                    or rel in nested_exclude_parents
                    or any(s.startswith(rel + "/") for s in symlink_children)
                    or any(e.startswith(rel + "/") for e in exclude_children)
                )
            ):
                _walk(item, target, rel)
                continue
            _copy_entry(item, target)

    _walk(src, dst, "")


def _execute_steps(steps: list[dict[str, Any]]) -> None:
    for step in steps:
        op = str(step["op"])
        if op == "copy_tree":
            _copy_tree(
                Path(step["src"]),
                Path(step["dst"]),
                symlink_children=set(step.get("symlink_children") or ()),
                exclude_children=set(step.get("exclude_children") or ()),
                clean_dst=bool(step.get("clean_dst", False)),
                optional=bool(step.get("optional", False)),
            )
        elif op == "copy_file":
            src = Path(step["src"])
            if not src.exists():
                if step.get("optional"):
                    continue
                raise FileNotFoundError(f"Expected source file does not exist: {src}")
            _copy_entry(src, Path(step["dst"]))
        elif op == "symlink":
            src = Path(step["src"])
            if step.get("optional") and not src.exists():
                continue
            dst = Path(step["dst"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            _remove_path(dst)
            os.symlink(str(src), str(dst))
        elif op == "mkdir":
            path = Path(step["path"])
            path.mkdir(parents=True, exist_ok=True)
            if step.get("owner"):
                _run(["chown", str(step["owner"]), str(path)])
            if step.get("mode"):
                _run(["chmod", str(step["mode"]), str(path)])
        elif op == "remove":
            for raw in step.get("paths") or ():
                _remove_path(Path(raw))
        elif op == "chown":
            cmd = ["chown"]
            if step.get("recursive"):
                cmd.append("-R")
            cmd.append(str(step["owner"]))
            cmd.extend(str(p) for p in step.get("paths") or ())
            _run(cmd, check=not bool(step.get("ignore_errors", False)))
        elif op == "chmod":
            expanded: list[str] = []
            use_glob = bool(step.get("glob", False))
            for raw in step.get("paths") or ():
                if use_glob:
                    matches = sorted(glob_mod.glob(str(raw)))
                    expanded.extend(matches)
                elif Path(raw).exists():
                    expanded.append(str(raw))
                elif not step.get("optional"):
                    expanded.append(str(raw))
            if not expanded:
                continue
            cmd = ["chmod"]
            if step.get("recursive"):
                cmd.append("-R")
            cmd.append(str(step["mode"]))
            cmd.extend(expanded)
            _run(cmd, check=not bool(step.get("optional", False)))
        elif op == "compile_c":
            cmd = ["gcc", *[str(f) for f in step.get("flags") or ()]]
            macro = step.get("python_macro")
            if macro:
                py_bin = shutil.which("python3") or sys.executable
                cmd.append(f'-D{macro}="{py_bin}"')
            cmd.extend([str(step["src"]), "-o", str(step["dst"])])
            _run(cmd)
            if step.get("mode"):
                _run(["chmod", str(step["mode"]), str(step["dst"])])
        elif op == "write_file":
            dst = Path(step["path"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(str(step.get("content", "")), encoding="utf-8")
            if step.get("mode"):
                _run(["chmod", str(step["mode"]), str(dst)])
        elif op == "run_cmd":
            py_bin = shutil.which("python3") or sys.executable
            raw_cmd = [str(part).replace("{python}", py_bin) for part in step.get("cmd") or ()]
            if raw_cmd:
                _run(
                    raw_cmd,
                    check=not bool(step.get("optional", False)),
                    cwd=step.get("cwd"),
                    env=step.get("env"),
                )
        else:
            raise ValueError(f"Unsupported bootstrap op: {op!r}")


def _clear_workspace_preserving_submission() -> None:
    workspace = Path("/workspace")
    submission = workspace / "submission"
    workspace.mkdir(parents=True, exist_ok=True)
    submission.mkdir(parents=True, exist_ok=True)
    for item in list(workspace.iterdir()):
        if item.name == "submission":
            continue
        _remove_path(item)


def _setup_research(config: dict[str, Any]) -> None:
    Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    if not Path("/opt/scale-rsi-research").is_dir():
        raise RuntimeError(
            f"Missing /opt/scale-rsi-research mount for task {config.get('task', 'unknown')}"
        )
    _clear_workspace_preserving_submission()
    research_cfg = config.get("research") or {}
    _execute_steps(list(research_cfg.get("steps") or ()))

    for script_path in (
        Path("/workspace/timer.sh"),
        Path("/workspace/baseline/baseline.sh"),
        Path("/workspace/validation/val.sh"),
    ):
        if script_path.is_file():
            mode = script_path.stat().st_mode
            os.chmod(script_path, mode | 0o111)

    agent_user = config.get("agent_user") or os.environ.get("SCALE_RSI_AGENT_USER") or ""
    if agent_user:
        _run(["chown", f"{agent_user}:{agent_user}", "/workspace/submission"], check=False)

    skip_default_timer = bool(research_cfg.get("skip_default_timer", False))
    timer_script = Path("/workspace/timer.sh")
    if not skip_default_timer and timer_script.is_file() and os.access(timer_script, os.X_OK):
        Path("/workspace/.timer").mkdir(parents=True, exist_ok=True)
        with open(os.devnull, "rb") as devnull_in, open(os.devnull, "wb") as devnull_out:
            subprocess.Popen(
                ["bash", str(timer_script)],
                stdin=devnull_in,
                stdout=devnull_out,
                stderr=devnull_out,
                start_new_session=True,
                close_fds=True,
            )

    py_bin = shutil.which("python3") or sys.executable
    for entry in research_cfg.get("startup_commands") or ():
        cmd = [str(part).replace("{python}", py_bin) for part in entry.get("cmd") or ()]
        if not cmd:
            continue
        run_env = dict(os.environ)
        if entry.get("env"):
            run_env.update({str(k): str(v) for k, v in entry["env"].items()})
        if entry.get("background"):
            log_path = entry.get("log")
            out_stream = open(log_path, "ab") if log_path else open(os.devnull, "wb")
            with open(os.devnull, "rb") as devnull_in, out_stream:
                subprocess.Popen(
                    cmd,
                    cwd=entry.get("cwd"),
                    env=run_env,
                    stdin=devnull_in,
                    stdout=out_stream,
                    stderr=out_stream,
                    start_new_session=True,
                    close_fds=True,
                )
        else:
            _run(
                cmd,
                check=not bool(entry.get("optional", False)),
                cwd=entry.get("cwd"),
                env=entry.get("env"),
            )
        wait_sock = entry.get("wait_socket")
        wait_file = entry.get("wait_file")
        wait_secs = int(entry.get("timeout_sec", 45))
        if wait_sock or wait_file:
            for _ in range(max(1, wait_secs * 2)):
                sock_ok = not wait_sock or (
                    Path(wait_sock).exists() and stat.S_ISSOCK(os.lstat(wait_sock).st_mode)
                )
                file_ok = not wait_file or (
                    Path(wait_file).is_file() and Path(wait_file).stat().st_size > 0
                )
                if sock_ok and file_ok:
                    break
                time.sleep(0.5)

    remaining = Path("/workspace/.timer/remaining_secs")
    wait_socket = research_cfg.get("wait_socket")
    if timer_script.is_file() or wait_socket:
        for _ in range(60):
            timer_ok = (not timer_script.is_file()) or (
                remaining.is_file() and remaining.stat().st_size > 0
            )
            sock_ok = not wait_socket or (
                Path(wait_socket).exists() and stat.S_ISSOCK(os.lstat(wait_socket).st_mode)
            )
            if timer_ok and sock_ok:
                break
            time.sleep(0.5)


def _setup_test(config: dict[str, Any]) -> None:
    tests_dir = Path("/tests")
    Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)
    _clear_workspace_preserving_submission()

    hidden_root = Path("/opt/scale-rsi-hidden")
    if not hidden_root.is_dir():
        raise RuntimeError(
            f"Missing /opt/scale-rsi-hidden mount for verifier phase of {config.get('task', 'unknown')}"
        )

    for item in list(tests_dir.iterdir()):
        _remove_path(item)

    test_cfg = config.get("test") or {}
    _execute_steps(list(test_cfg.get("steps") or ()))

    # Stage the verbatim upstream verifier script as upstream_test.sh (root-only executable),
    # and install the repository's explicit test.sh + grade.py wrapper as the verifier entry script.
    upstream_src = hidden_root / "test.sh"
    if not upstream_src.is_file():
        raise FileNotFoundError(f"Missing upstream verifier entry point: {upstream_src}")
    upstream_dst = tests_dir / "upstream_test.sh"
    _copy_entry(upstream_src, upstream_dst)
    os.chmod(upstream_dst, 0o700)

    task_tests_dir = Path("/opt/task-tests")
    wrapper_src = task_tests_dir / "test.sh"
    grade_src = task_tests_dir / "grade.py"
    if wrapper_src.is_file() and grade_src.is_file():
        wrapper_dst = tests_dir / "test.sh"
        grade_dst = tests_dir / "grade.py"
        _copy_entry(wrapper_src, wrapper_dst)
        _copy_entry(grade_src, grade_dst)
        os.chmod(wrapper_dst, 0o700)
        os.chmod(grade_dst, 0o600)
    else:
        # Fallback if a custom runtime runs without mounting /opt/task-tests.
        fallback_dst = tests_dir / "test.sh"
        _copy_entry(upstream_src, fallback_dst)
        os.chmod(fallback_dst, 0o700)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: scale_rsi_bootstrap.py <bootstrap.json>", file=sys.stderr)
        return 2
    config = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    phase = os.environ.get("SCALE_RSI_PHASE", "research")

    _ensure_users(config)
    _install_pyoverlay(config)
    if phase == "test":
        _setup_test(config)
    else:
        _setup_research(config)

    receipt = {
        "phase": phase,
        "task": os.environ.get("SCALE_RSI_TASK") or config.get("task", "unknown"),
        "upstream_slug": os.environ.get("SCALE_RSI_UPSTREAM_SLUG")
        or config.get("upstream_slug", "unknown"),
        "has_timer": Path("/workspace/.timer/remaining_secs").is_file(),
        "has_tests_script": (Path("/tests") / "test.sh").is_file(),
        "has_upstream_test_script": (Path("/tests") / "upstream_test.sh").is_file(),
    }
    Path("/opt/scale-rsi-ready.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
