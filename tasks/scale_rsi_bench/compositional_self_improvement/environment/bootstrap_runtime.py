#!/usr/bin/env python3
"""Self-contained declarative container bootstrap engine (Task Tree v1.4, pure stdlib).

Prepares either the research workspace, stateless GPU execution recovery, or isolated hidden test
staging from a phase-specific JSON plan without any task-name branching or cluster coupling.
"""

from __future__ import annotations

import argparse
import glob as glob_mod
import grp
import json
import os
from pathlib import Path
import pwd
import select
import shutil
import stat
import subprocess
import sys
import time
from typing import Any

PREPARED_MARKER = ".task_tree_prepared"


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
    return int(result.returncode)


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _symlink_force(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not dst.is_symlink():
        try:
            if dst.resolve() == src.resolve():
                return
        except OSError:
            pass
    _remove_path(dst)
    os.symlink(str(src), str(dst))


def _is_workspace_path(raw: str) -> bool:
    return raw == "/workspace" or raw.startswith("/workspace/")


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


def ensure_users(config: dict[str, Any]) -> None:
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


def _clear_dir_preserving(directory: Path, preserve: set[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for item in list(directory.iterdir()):
        if item.name in preserve:
            continue
        _remove_path(item)


def execute_step(step: dict[str, Any]) -> None:
    op = str(step["op"])
    if op == "copy_tree":
        dst = Path(step["dst"])
        clean_dst = bool(step.get("clean_dst", False))
        if clean_dst and dst == Path("/workspace") and dst.is_symlink():
            _clear_dir_preserving(dst, {"submission"})
            clean_dst = False
        _copy_tree(
            Path(step["src"]),
            dst,
            symlink_children=set(step.get("symlink_children") or ()),
            exclude_children=set(step.get("exclude_children") or ()),
            clean_dst=clean_dst,
            optional=bool(step.get("optional", False)),
        )
    elif op == "copy_file":
        src = Path(step["src"])
        if not src.exists():
            if step.get("optional"):
                return
            raise FileNotFoundError(f"Expected source file does not exist: {src}")
        _copy_entry(src, Path(step["dst"]))
    elif op == "symlink":
        src = Path(step["src"])
        if step.get("optional") and not src.exists():
            return
        _symlink_force(src, Path(step["dst"]))
    elif op == "mkdir":
        path = Path(step["path"])
        path.mkdir(parents=True, exist_ok=True)
        if step.get("owner"):
            _run(["chown", str(step["owner"]), str(path)], check=not _is_workspace_path(str(path)))
        if step.get("mode"):
            _run(["chmod", str(step["mode"]), str(path)])
    elif op == "remove":
        for raw in step.get("paths") or ():
            _remove_path(Path(raw))
    elif op == "chown":
        paths = [str(p) for p in step.get("paths") or ()]
        if not paths:
            return
        cmd = ["chown"]
        if step.get("recursive"):
            cmd.append("-R")
        cmd.append(str(step["owner"]))
        cmd.extend(paths)
        rc = _run(cmd, check=False)
        if rc != 0 and not bool(step.get("ignore_errors", False)):
            if all(_is_workspace_path(p) for p in paths):
                print(
                    f"[bootstrap] warning: chown failed on shared workspace {paths} (rc={rc}); continuing",
                    file=sys.stderr,
                )
            else:
                raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")
    elif op == "chmod":
        expanded: list[str] = []
        use_glob = bool(step.get("glob", False))
        for raw in step.get("paths") or ():
            if use_glob:
                expanded.extend(sorted(glob_mod.glob(str(raw))))
            elif Path(raw).exists() or not step.get("optional"):
                expanded.append(str(raw))
        if not expanded:
            return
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


def _filter_non_workspace_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for step in steps:
        op = str(step["op"])
        if op in ("copy_tree", "copy_file", "symlink", "compile_c"):
            if _is_workspace_path(str(step.get("dst", ""))):
                continue
            filtered.append(step)
        elif op in ("mkdir", "write_file"):
            if _is_workspace_path(str(step.get("path", ""))):
                continue
            filtered.append(step)
        elif op in ("chown", "chmod", "remove"):
            paths = [str(p) for p in step.get("paths") or () if not _is_workspace_path(str(p))]
            if not paths:
                continue
            cloned = dict(step)
            cloned["paths"] = paths
            filtered.append(cloned)
        else:
            filtered.append(step)
    return filtered


def _ensure_executable_scripts() -> None:
    for script_path in (
        Path("/workspace/timer.sh"),
        Path("/workspace/baseline/baseline.sh"),
        Path("/workspace/validation/val.sh"),
    ):
        if script_path.is_file():
            os.chmod(script_path, script_path.stat().st_mode | 0o111)


def _start_research_services(
    config: dict[str, Any], *, budget_sec: int, skip_services: bool
) -> None:
    research_cfg = config.get("research") or {}
    timer_script = Path("/workspace/timer.sh")
    if skip_services:
        if timer_script.is_file():
            timer_dir = Path("/workspace/.timer")
            timer_dir.mkdir(parents=True, exist_ok=True)
            (timer_dir / "remaining_secs").write_text(f"{budget_sec}\n", encoding="utf-8")
        return

    child_env = dict(os.environ)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    skip_default_timer = bool(research_cfg.get("skip_default_timer", False))
    if not skip_default_timer and timer_script.is_file() and os.access(timer_script, os.X_OK):
        Path("/workspace/.timer").mkdir(parents=True, exist_ok=True)
        with open(os.devnull, "rb") as devnull_in, open(os.devnull, "wb") as devnull_out:
            subprocess.Popen(
                ["bash", str(timer_script)],
                env=child_env,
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
        run_env = dict(child_env)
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
                env=run_env,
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


def _run_ascii_streamed(cmd: list[str], *, cwd: str, env: dict[str, str]) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        close_fds=True,
    )
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    post_exit_deadline: float | None = None
    while True:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(fd, 8192)
            except BlockingIOError:
                chunk = b""
            if not chunk:
                break
            sys.stdout.buffer.write(
                chunk.decode("utf-8", errors="replace").encode("ascii", errors="replace")
            )
            sys.stdout.buffer.flush()
            continue
        if proc.poll() is not None:
            if post_exit_deadline is None:
                post_exit_deadline = time.monotonic() + 0.5
            elif time.monotonic() >= post_exit_deadline:
                break
    return int(proc.wait())


def _link_phase_mounts(tree: Path, phase: str) -> None:
    if phase == "test":
        hidden_dir = tree / "assets" / "test"
        if hidden_dir.is_dir() and not Path("/opt/scale-rsi-hidden").exists():
            _symlink_force(hidden_dir, Path("/opt/scale-rsi-hidden"))
        elif hidden_dir.is_dir():
            _symlink_force(hidden_dir, Path("/opt/scale-rsi-hidden"))
        models_cand = tree / "assets" / "models" / "test"
        if not models_cand.is_dir():
            models_cand = tree / "assets" / "models"
        if models_cand.is_dir():
            _symlink_force(models_cand, Path("/opt/scale-rsi-models"))
    else:
        res_dir = tree / "assets" / "research"
        if res_dir.is_dir():
            _symlink_force(res_dir, Path("/opt/scale-rsi-research"))
        models_cand = tree / "assets" / "models" / "research"
        if not models_cand.is_dir():
            models_cand = tree / "assets" / "models"
        if models_cand.is_dir():
            _symlink_force(models_cand, Path("/opt/scale-rsi-models"))


def _setup_workspace_dir(out_dir: str) -> Path:
    if out_dir:
        ws_shared = Path(out_dir) / "workspace"
        (ws_shared / "submission").mkdir(parents=True, exist_ok=True)
        _symlink_force(ws_shared, Path("/workspace"))
        return ws_shared
    ws = Path("/workspace")
    (ws / "submission").mkdir(parents=True, exist_ok=True)
    return ws


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)

    p_res = sub.add_parser("research")
    p_res.add_argument("--config", type=Path, required=True)
    p_res.add_argument("--tree", type=Path, required=True)
    p_res.add_argument("--out", default="")
    p_res.add_argument("--budget-sec", type=int, default=7200)
    p_res.add_argument("--skip-services", action="store_true")

    p_exec = sub.add_parser("exec")
    p_exec.add_argument("--config", type=Path, required=True)
    p_exec.add_argument("--tree", type=Path, required=True)
    p_exec.add_argument("--out", default="")
    p_exec.add_argument("--budget-sec", type=int, default=7200)
    p_exec.add_argument("--no-services", action="store_true")
    p_exec.add_argument("command", nargs=argparse.REMAINDER)

    p_test = sub.add_parser("test")
    p_test.add_argument("--config", type=Path, required=True)
    p_test.add_argument("--tree", type=Path, required=True)

    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))

    if args.mode == "test":
        _link_phase_mounts(args.tree, "test")
        Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
        tests_dir = Path("/tests")
        tests_dir.mkdir(parents=True, exist_ok=True)
        for item in list(tests_dir.iterdir()):
            _remove_path(item)
        ensure_users(config)
        for step in list((config.get("test") or {}).get("steps") or ()):
            execute_step(step)
        upstream_src = Path("/opt/scale-rsi-hidden") / "test.sh"
        if upstream_src.is_file():
            _copy_entry(upstream_src, tests_dir / "test.sh")
            os.chmod(tests_dir / "test.sh", 0o700)
        return 0

    os.environ.setdefault("TASK_BUDGET_SECS", str(args.budget_sec))
    Path("/logs/verifier").mkdir(parents=True, exist_ok=True)
    Path("/logs/agent").mkdir(parents=True, exist_ok=True)
    _link_phase_mounts(args.tree, "research")
    ws_dir = _setup_workspace_dir(args.out)
    ensure_users(config)

    steps = list((config.get("research") or {}).get("steps") or ())
    marker = ws_dir / PREPARED_MARKER
    if args.mode == "research" and not marker.is_file():
        _clear_dir_preserving(ws_dir, {"submission"})
        for step in steps:
            execute_step(step)
        marker.write_text("ready\n", encoding="utf-8")
    else:
        for step in _filter_non_workspace_steps(steps):
            execute_step(step)

    _ensure_executable_scripts()
    agent_user = config.get("agent_user") or ""
    if agent_user:
        _run(["chown", f"{agent_user}:{agent_user}", "/workspace/submission"], check=False)

    if args.mode == "research":
        _start_research_services(
            config, budget_sec=args.budget_sec, skip_services=args.skip_services
        )
        return 0

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("exec mode requires a command after '--'", file=sys.stderr)
        return 2
    _start_research_services(config, budget_sec=args.budget_sec, skip_services=args.no_services)
    cwd = os.getcwd() if Path(os.getcwd()).is_dir() else "/workspace"
    return _run_ascii_streamed(cmd, cwd=cwd, env=dict(os.environ))


if __name__ == "__main__":
    raise SystemExit(main())
