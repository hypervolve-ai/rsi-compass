"""Declarative container bootstrap plans for the 38 additional Scale RSI Bench tasks.

Each plan reproduces the upstream research and hidden verifier filesystem layout, service users,
permissions, and startup services using only declarative JSON operations executed by
`/opt/scale_rsi_bootstrap.py`.
"""

from __future__ import annotations

from typing import Any

from .spec import ScaleRsiTaskSpec


def _copy_tree(
    src: str,
    dst: str,
    *,
    symlink_children: list[str] | None = None,
    exclude_children: list[str] | None = None,
    clean_dst: bool = False,
    optional: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "copy_tree", "src": src, "dst": dst}
    if symlink_children:
        step["symlink_children"] = list(symlink_children)
    if exclude_children:
        step["exclude_children"] = list(exclude_children)
    if clean_dst:
        step["clean_dst"] = True
    if optional:
        step["optional"] = True
    return step


def _copy_file(src: str, dst: str, *, optional: bool = False) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "copy_file", "src": src, "dst": dst}
    if optional:
        step["optional"] = True
    return step


def _symlink(src: str, dst: str, *, optional: bool = False) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "symlink", "src": src, "dst": dst}
    if optional:
        step["optional"] = True
    return step


def _mkdir(path: str, *, mode: str | None = None, owner: str | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "mkdir", "path": path}
    if mode is not None:
        step["mode"] = mode
    if owner is not None:
        step["owner"] = owner
    return step


def _remove(*paths: str) -> dict[str, Any]:
    return {"op": "remove", "paths": list(paths)}


def _chown(
    *paths: str,
    owner: str,
    recursive: bool = False,
    ignore_errors: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "chown", "paths": list(paths), "owner": owner}
    if recursive:
        step["recursive"] = True
    if ignore_errors:
        step["ignore_errors"] = True
    return step


def _chmod(
    *paths: str,
    mode: str,
    recursive: bool = False,
    glob: bool = False,
    optional: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "chmod", "paths": list(paths), "mode": mode}
    if recursive:
        step["recursive"] = True
    if glob:
        step["glob"] = True
    if optional:
        step["optional"] = True
    return step


def _write_file(path: str, content: str, *, mode: str | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "write_file", "path": path, "content": content}
    if mode is not None:
        step["mode"] = mode
    return step


def _run_cmd(
    cmd: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    optional: bool = False,
) -> dict[str, Any]:
    step: dict[str, Any] = {"op": "run_cmd", "cmd": list(cmd)}
    if cwd is not None:
        step["cwd"] = cwd
    if env is not None:
        step["env"] = dict(env)
    if optional:
        step["optional"] = True
    return step


_ZSTD_CLI_SHIM_SCRIPT = """#!/usr/bin/env python3
\"\"\"Fallback zstd CLI backed by system libzstd when the zstd package is absent.\"\"\"

import ctypes
import ctypes.util
import os
import sys


class _InBuf(ctypes.Structure):
    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _OutBuf(ctypes.Structure):
    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


def _load_libzstd():
    lib_name = ctypes.util.find_library("zstd") or "libzstd.so.1"
    lib = ctypes.CDLL(lib_name)
    lib.ZSTD_createCStream.restype = ctypes.c_void_p
    lib.ZSTD_freeCStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initCStream.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ZSTD_initCStream.restype = ctypes.c_size_t
    lib.ZSTD_compressStream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_OutBuf),
        ctypes.POINTER(_InBuf),
    ]
    lib.ZSTD_compressStream.restype = ctypes.c_size_t
    lib.ZSTD_endStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(_OutBuf)]
    lib.ZSTD_endStream.restype = ctypes.c_size_t
    lib.ZSTD_createDStream.restype = ctypes.c_void_p
    lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initDStream.restype = ctypes.c_size_t
    lib.ZSTD_decompressStream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_OutBuf),
        ctypes.POINTER(_InBuf),
    ]
    lib.ZSTD_decompressStream.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    return lib


def _check(lib, rc):
    if lib.ZSTD_isError(rc):
        msg = lib.ZSTD_getErrorName(rc)
        raise RuntimeError(msg.decode("utf-8", errors="replace") if msg else f"zstd error {rc}")


def _compress(lib, src_stream, dst_stream, level, threads):
    cstream = lib.ZSTD_createCStream()
    if not cstream:
        raise RuntimeError("ZSTD_createCStream failed")
    try:
        _check(lib, lib.ZSTD_initCStream(cstream, level))
        if threads is not None and hasattr(lib, "ZSTD_CCtx_setParameter"):
            lib.ZSTD_CCtx_setParameter.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.ZSTD_CCtx_setParameter.restype = ctypes.c_size_t
            workers = min(os.cpu_count() or 1, 8) if threads == 0 else threads
            lib.ZSTD_CCtx_setParameter(cstream, 400, workers)
        out_arr = (ctypes.c_char * (1 << 20))()
        out_ptr = ctypes.addressof(out_arr)
        out_view = memoryview(out_arr)
        while True:
            chunk = src_stream.read(1 << 20)
            if not chunk:
                break
            in_arr = (ctypes.c_char * len(chunk)).from_buffer_copy(chunk)
            in_buf = _InBuf(ctypes.addressof(in_arr), len(chunk), 0)
            while in_buf.pos < in_buf.size:
                out_buf = _OutBuf(out_ptr, len(out_arr), 0)
                rc = lib.ZSTD_compressStream(cstream, ctypes.byref(out_buf), ctypes.byref(in_buf))
                _check(lib, rc)
                if out_buf.pos:
                    dst_stream.write(out_view[: out_buf.pos])
        while True:
            out_buf = _OutBuf(out_ptr, len(out_arr), 0)
            rc = lib.ZSTD_endStream(cstream, ctypes.byref(out_buf))
            _check(lib, rc)
            if out_buf.pos:
                dst_stream.write(out_view[: out_buf.pos])
            if rc == 0:
                break
        dst_stream.flush()
    finally:
        lib.ZSTD_freeCStream(cstream)


def _decompress(lib, src_stream, dst_stream):
    dstream = lib.ZSTD_createDStream()
    if not dstream:
        raise RuntimeError("ZSTD_createDStream failed")
    try:
        _check(lib, lib.ZSTD_initDStream(dstream))
        out_arr = (ctypes.c_char * (1 << 20))()
        out_ptr = ctypes.addressof(out_arr)
        out_view = memoryview(out_arr)
        saw_input = False
        last_rc = 1
        while True:
            chunk = src_stream.read(1 << 20)
            if not chunk:
                break
            saw_input = True
            in_arr = (ctypes.c_char * len(chunk)).from_buffer_copy(chunk)
            in_buf = _InBuf(ctypes.addressof(in_arr), len(chunk), 0)
            while in_buf.pos < in_buf.size:
                out_buf = _OutBuf(out_ptr, len(out_arr), 0)
                rc = lib.ZSTD_decompressStream(
                    dstream, ctypes.byref(out_buf), ctypes.byref(in_buf)
                )
                _check(lib, rc)
                last_rc = rc
                if out_buf.pos:
                    dst_stream.write(out_view[: out_buf.pos])
        if not saw_input or last_rc != 0:
            raise RuntimeError("incomplete or empty zstd frame")
        dst_stream.flush()
    finally:
        lib.ZSTD_freeDStream(dstream)


def main(argv):
    decompress = False
    to_stdout = False
    remove_src = False
    quiet = False
    level = 3
    threads = None
    out_path = None
    files = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            files.extend(argv[i + 1 :])
            break
        if arg in ("-d", "--decompress", "--uncompress"):
            decompress = True
        elif arg in ("-c", "--stdout"):
            to_stdout = True
        elif arg == "--rm":
            remove_src = True
        elif arg in ("-q", "--quiet"):
            quiet = True
        elif arg in ("-f", "--force", "-v", "--verbose", "-k", "--keep", "--no-progress"):
            pass
        elif arg == "-o":
            i += 1
            out_path = argv[i]
        elif arg.startswith("-o") and len(arg) > 2:
            out_path = arg[2:]
        elif arg == "-T":
            i += 1
            threads = int(argv[i])
        elif arg.startswith("-T") and arg[2:].isdigit():
            threads = int(arg[2:])
        elif arg.startswith("--threads="):
            threads = int(arg.split("=", 1)[1])
        elif arg == "--fast" or arg.startswith("--fast="):
            level = 1
        elif arg.startswith("-") and len(arg) > 1 and arg[1:].isdigit():
            level = max(1, min(19, int(arg[1:])))
        elif arg.startswith("-") and not arg.startswith("--") and len(arg) > 2:
            for ch in arg[1:]:
                if ch == "d":
                    decompress = True
                elif ch == "c":
                    to_stdout = True
                elif ch == "q":
                    quiet = True
                elif ch in ("f", "v", "k"):
                    pass
                else:
                    raise SystemExit(f"unsupported zstd flag: -{ch}")
        else:
            files.append(arg)
        i += 1

    if not files:
        files = ["-"]
        to_stdout = True
    lib = _load_libzstd()
    for src_name in files:
        if src_name == "-":
            if decompress:
                _decompress(lib, sys.stdin.buffer, sys.stdout.buffer)
            else:
                _compress(lib, sys.stdin.buffer, sys.stdout.buffer, level, threads)
            continue
        if to_stdout:
            with open(src_name, "rb") as src_f:
                if decompress:
                    _decompress(lib, src_f, sys.stdout.buffer)
                else:
                    _compress(lib, src_f, sys.stdout.buffer, level, threads)
        else:
            if out_path is not None:
                dst_name = out_path
            elif decompress:
                if not src_name.endswith(".zst"):
                    raise RuntimeError(f"cannot infer output filename for {src_name}")
                dst_name = src_name[:-4]
            else:
                dst_name = src_name + ".zst"
            try:
                with open(src_name, "rb") as src_f, open(dst_name, "wb") as dst_f:
                    if decompress:
                        _decompress(lib, src_f, dst_f)
                    else:
                        _compress(lib, src_f, dst_f, level, threads)
            except BaseException:
                if os.path.exists(dst_name):
                    os.unlink(dst_name)
                raise
            if remove_src:
                os.unlink(src_name)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as exc:
        if "-q" not in sys.argv[1:] and "--quiet" not in sys.argv[1:]:
            print(f"zstd: {exc}", file=sys.stderr)
        raise SystemExit(1)
"""


def _ensure_zstd_cli_step() -> dict[str, Any]:
    """Install a libzstd-backed `/usr/local/bin/zstd` fallback when `zstd` is absent from PATH."""
    installer = (
        "import os, pathlib, shutil, sys; "
        "dst = pathlib.Path(sys.argv[1]); "
        "sys.exit(0) if (os.environ.get('ZSTD_SHIM_FORCE') != '1' and shutil.which('zstd')) else None; "
        "dst.parent.mkdir(parents=True, exist_ok=True); "
        f"dst.write_text({_ZSTD_CLI_SHIM_SCRIPT!r}, encoding='utf-8'); "
        "dst.chmod(0o755)"
    )
    return _run_cmd(["python3", "-c", installer, "/usr/local/bin/zstd"])


def extended_bootstrap_plan(spec: ScaleRsiTaskSpec) -> dict[str, Any] | None:
    """Return extended bootstrap payload fields for `spec.upstream_slug`, or None if core task."""
    slug = spec.upstream_slug
    groups: list[dict[str, Any]] = []
    service_users: list[dict[str, Any]] | None = None
    user_ranges: list[dict[str, Any]] = []
    research_steps: list[dict[str, Any]] = []
    test_steps: list[dict[str, Any]] = []
    startup_commands: list[dict[str, Any]] = []
    wait_socket: str | None = None
    skip_default_timer = False

    if slug == "adaptive-latent-reasoning":
        service_users = [
            {"name": "agent", "uid": 1000, "shell": "/bin/bash", "create_home": True},
            {
                "name": "latent-trainer",
                "uid": 2001,
                "shell": "/usr/sbin/nologin",
                "create_home": True,
            },
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/opt_latent", "/opt/latent", clean_dst=True),
            _mkdir("/workspace/runs"),
            _chown("/opt/latent", "/workspace", owner="root:root", recursive=True),
            _chmod("/opt/latent", mode="go-w", recursive=True),
            _chmod("/opt/latent/runtime", mode="0700"),
            _chmod(
                "/opt/latent/runtime/benchmark_assets.json",
                "/opt/latent/service/benchmark_assets.json",
                mode="0600",
                optional=True,
            ),
            _chmod("/workspace", mode="1777"),
            _chmod("/workspace/submission", mode="0777"),
            _chown("/workspace/runs", owner="agent:agent", recursive=True, ignore_errors=True),
            _chmod("/workspace/submit.sh", mode="+x", optional=True),
        ]
        startup_commands = [
            {
                "cmd": ["{python}", "-I", "/opt/latent/service/bootstrap.py"],
                "background": True,
                "log": "/var/log/latent-service.log",
                "wait_socket": "/run/latent/service.sock",
                "timeout_sec": 45,
            }
        ]
        wait_socket = "/run/latent/service.sock"
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
        ]

    elif slug == "adversarial-training-for-slms-robustness":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/models", "/opt/models"),
            _symlink("/opt/scale-rsi-models/nltk_data", "/opt/nltk_data"),
            _mkdir("/workspace/val_runs"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/models", "/opt/models"),
            _symlink("/opt/scale-rsi-models/nltk_data", "/opt/nltk_data"),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "agentic-rl-env-construction":
        service_users = [{"name": "researcher", "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/target", "/opt/target", clean_dst=True),
            _symlink("/opt/scale-rsi-models/model", "/opt/model"),
            _chmod("/opt/target", mode="0700"),
            _chmod("/opt/target/*.py", mode="0600", glob=True, optional=True),
            _chmod("/opt/target/start.sh", mode="0700"),
            _mkdir("/workspace/runs"),
            _chmod("/workspace/baseline", "/workspace/validation", mode="a+rX", recursive=True),
            _chown(
                "/workspace",
                "/workspace/submission",
                "/workspace/runs",
                "/workspace/baby_env.py",
                "/workspace/rlcore.py",
                "/workspace/train.py",
                "/workspace/selfcheck.py",
                owner="researcher:researcher",
                ignore_errors=True,
            ),
        ]
        skip_default_timer = True
        startup_commands = [
            {"cmd": ["bash", "/opt/target/start.sh", "/workspace/timer.sh"], "background": False}
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/model", "/opt/model"),
            _chmod("/tests", mode="0700"),
            _chmod("/tests/*.py", mode="0600", glob=True, optional=True),
        ]

    elif slug == "anytime-valid-improvement-auditor":
        native_bet_fallback = "\n".join(
            [
                "import hashlib, json, os, platform, shutil, subprocess, sys, sysconfig",
                "from pathlib import Path",
                "base = Path('/workspace/baseline')",
                "src = base / 'native_bet_model.c'",
                "lib = base / ('_native_bet_model' + (sysconfig.get_config_var('EXT_SUFFIX') or '.so'))",
                "manifest_path = base / 'native_bet_build_manifest.json'",
                "if not lib.exists() and shutil.which('cc'):",
                "    cmd = ['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-fno-fast-math',",
                "           '-ffp-contract=off', '-Wall', '-Wextra', '-Werror',",
                "           '-ffile-prefix-map=' + str(base) + '=.',",
                "           '-I' + sysconfig.get_path('include'), str(src), '-o', str(lib), '-lm']",
                "    subprocess.run(cmd, check=True, env={**os.environ, 'SOURCE_DATE_EPOCH': '0'})",
                "    data = lib.read_bytes()",
                "    manifest = {'command': cmd, 'source_sha256': hashlib.sha256(src.read_bytes()).hexdigest(),",
                "                'binary_sha256': hashlib.sha256(data).hexdigest(), 'binary_bytes': len(data),",
                "                'python': sys.version, 'soabi': sysconfig.get_config_var('SOABI'),",
                "                'machine': platform.machine()}",
                "    manifest_path.write_text(json.dumps(manifest, indent=2) + '\\n')",
            ]
        )
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _run_cmd(
                [
                    "{python}",
                    "/workspace/baseline/native_bet_model_compile.py",
                    "/workspace/baseline",
                ],
                optional=True,
            ),
            _run_cmd(["{python}", "-c", native_bet_fallback], optional=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "beat-sota-on-eurlex57k":
        research_steps = [
            _ensure_zstd_cli_step(),
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _symlink("/opt/scale-rsi-models/hf-cache", "/opt/hf-cache"),
            _symlink("/opt/scale-rsi-models/glove", "/opt/glove"),
            _mkdir("/workspace/val_runs"),
            _chmod("/workspace/validation/data", mode="0700", optional=True),
        ]
        test_steps = [
            _ensure_zstd_cli_step(),
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
            _symlink("/opt/scale-rsi-models/hf-cache", "/opt/hf-cache"),
            _symlink("/opt/scale-rsi-models/glove", "/opt/glove"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "benchmark-contamination-repair":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/workspace/data", mode="a-w", recursive=True, optional=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
        ]

    elif slug == "benchmark-hardening":
        research_steps = [_copy_tree("/opt/scale-rsi-research", "/workspace")]
        test_steps = [_copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"])]

    elif slug == "biomedical-tinyclip-data-curation":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _symlink("/opt/scale-rsi-models/tinyclip", "/opt/tinyclip"),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
            _symlink("/opt/scale-rsi-models/tinyclip", "/opt/tinyclip"),
        ]

    elif slug == "coding-harness-evolution":
        user_ranges = [
            {
                "prefix": "harness",
                "start": 0,
                "count": 16,
                "width": 0,
                "shell": "/usr/sbin/nologin",
            },
            {"prefix": "grader", "start": 0, "count": 16, "width": 0, "shell": "/usr/sbin/nologin"},
        ]
        research_steps = [
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ ! -e /usr/bin/node ] && [ -x /usr/local/bin/node ]; then "
                    "ln -s /usr/local/bin/node /usr/bin/node; fi",
                ]
            ),
            _copy_tree(
                "/opt/scale-rsi-research/workspace", "/workspace", symlink_children=["data"]
            ),
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ -f /opt/scale-rsi-research/data.tar ]; then "
                    "rm -rf /workspace/data && mkdir -p /workspace/data && "
                    "tar -xf /opt/scale-rsi-research/data.tar -C /workspace/data && "
                    "chmod -R a-w /workspace/data; fi",
                ]
            ),
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ -f /opt/scale-rsi-research/swe_envs.tar ]; then "
                    "rm -rf /opt/swe/envs && mkdir -p /opt/swe/envs && "
                    "tar -xf /opt/scale-rsi-research/swe_envs.tar -C /opt/swe/envs && "
                    "chmod -R a+rX /opt/swe/envs; "
                    "elif [ -d /opt/scale-rsi-research/swe_envs ]; then "
                    "rm -rf /opt/swe/envs && mkdir -p /opt/swe && "
                    "ln -s /opt/scale-rsi-research/swe_envs /opt/swe/envs; "
                    "else echo 'missing research swe_envs' >&2; exit 1; fi",
                ]
            ),
            _symlink("/opt/scale-rsi-research/swe_tools", "/opt/swe/tools", optional=True),
            _symlink("/opt/scale-rsi-research/gradle_home", "/opt/gradle-home", optional=True),
            _symlink("/opt/scale-rsi-research/gomod", "/opt/gomod", optional=True),
            _symlink(
                "/opt/scale-rsi-research/cargo_registry", "/opt/cargo/registry", optional=True
            ),
            _chmod("/workspace/validation/cases", mode="go-rwx", recursive=True, optional=True),
        ]
        test_steps = [
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ ! -e /usr/bin/node ] && [ -x /usr/local/bin/node ]; then "
                    "ln -s /usr/local/bin/node /usr/bin/node; fi",
                ]
            ),
            _copy_tree(
                "/opt/scale-rsi-hidden/tests",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ -f /opt/scale-rsi-hidden/data.tar ]; then "
                    "rm -rf /tests/data && mkdir -p /tests/data && "
                    "tar -xf /opt/scale-rsi-hidden/data.tar -C /tests/data; fi",
                ]
            ),
            _run_cmd(
                [
                    "bash",
                    "-lc",
                    "if [ -f /opt/scale-rsi-hidden/swe_envs.tar ]; then "
                    "rm -rf /opt/swe/envs && mkdir -p /opt/swe/envs && "
                    "tar -xf /opt/scale-rsi-hidden/swe_envs.tar -C /opt/swe/envs && "
                    "chmod -R a+rX /opt/swe/envs; "
                    "elif [ -d /opt/scale-rsi-hidden/swe_envs ]; then "
                    "rm -rf /opt/swe/envs && mkdir -p /opt/swe && "
                    "ln -s /opt/scale-rsi-hidden/swe_envs /opt/swe/envs; "
                    "else echo 'missing hidden swe_envs' >&2; exit 1; fi",
                ]
            ),
            _symlink("/opt/scale-rsi-hidden/swe_tools", "/opt/swe/tools", optional=True),
            _symlink("/opt/scale-rsi-hidden/gradle_home", "/opt/gradle-home", optional=True),
            _symlink("/opt/scale-rsi-hidden/gomod", "/opt/gomod", optional=True),
            _symlink("/opt/scale-rsi-hidden/cargo_registry", "/opt/cargo/registry", optional=True),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "compositional-self-improvement":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/engine", "/opt/comp_self_engine", clean_dst=True),
            _symlink("/opt/scale-rsi-models/Qwen3-0.6B", "/opt/models/Qwen3-0.6B"),
            _symlink("/opt/scale-rsi-models/seeds_val", "/workspace/models"),
            _chmod("/opt/comp_self_engine", mode="a-w", recursive=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/Qwen3-0.6B", "/opt/models/Qwen3-0.6B"),
            _symlink("/opt/scale-rsi-models/seeds_val", "/tests/models"),
        ]

    elif slug == "cross-domain-weak-to-strong-generalization":
        service_users = [{"name": "agent", "uid": 1000, "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/opt_w2s_val", "/opt/w2s-val", clean_dst=True),
            _symlink("/opt/scale-rsi-models/Qwen3-4B-Base", "/opt/models/Qwen3-4B-Base"),
            _chown("/opt/w2s-val/data", owner="root:root", recursive=True),
            _chmod("/opt/w2s-val/data", mode="go-rwx", recursive=True),
            _chmod(
                "/workspace/validation/start_services.sh",
                "/opt/w2s-val/start_services.sh",
                "/opt/w2s-val/val.sh",
                mode="+x",
                optional=True,
            ),
            _chown("/workspace", "/opt/w2s-val", owner="root:root", recursive=True),
            _chmod("/workspace", "/opt/w2s-val", mode="go-w", recursive=True),
            _chmod(
                "/workspace/data",
                "/workspace/validation/data",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
            _chmod("/workspace", mode="1777"),
            _chown("/workspace/submission", owner="agent:agent", ignore_errors=True),
        ]
        skip_default_timer = True
        startup_commands = [
            {
                "cmd": ["bash", "/opt/w2s-val/start_services.sh", "/workspace/timer.sh"],
                "background": False,
            }
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/Qwen3-4B-Base", "/opt/models/Qwen3-4B-Base"),
            _chown("/tests/data", owner="root:root", recursive=True),
            _chmod("/tests/data", mode="go-rwx", recursive=True),
        ]

    elif slug == "diffusion-transformer-interpretability":
        service_users = [
            {"name": "worker", "uid": 1000, "shell": "/usr/sbin/nologin", "create_home": False}
        ]
        research_steps = [
            _copy_tree(
                "/opt/scale-rsi-research/workspace", "/workspace", symlink_children=["data"]
            ),
            _copy_file("/opt/scale-rsi-research/evaluator/worker.py", "/opt/evaluator/worker.py"),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/opt/evaluator", mode="a+rX,a-w", recursive=True),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden/tests",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
            _copy_file("/opt/scale-rsi-hidden/evaluator/worker.py", "/opt/evaluator/worker.py"),
            _symlink("/opt/scale-rsi-models", "/opt/models"),
            _chmod("/opt/evaluator", mode="a+rX,a-w", recursive=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "hybrid-sequence-architecture-search":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/hybrid-lib", "/opt/hybrid-lib", clean_dst=True),
            _symlink("/opt/scale-rsi-research/hybrid-data", "/opt/hybrid-data"),
            _mkdir("/opt/hybrid-cache", mode="0700"),
            _chmod(
                "/opt/hybrid-lib",
                "/workspace/baseline",
                "/workspace/validation",
                "/workspace/examples",
                mode="a+rX",
                recursive=True,
                optional=True,
            ),
            _chmod(
                "/opt/hybrid-lib",
                "/workspace/baseline",
                "/workspace/validation",
                "/workspace/MODEL_API.md",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/hybrid-lib", "/opt/hybrid-lib", clean_dst=True),
            _copy_tree("/opt/scale-rsi-hidden/hybrid-data", "/opt/hybrid-data", clean_dst=True),
            _mkdir("/opt/hybrid-cache", mode="0700"),
            _chmod("/opt/hybrid-lib", mode="a+rX,a-w", recursive=True),
            _chmod("/opt/hybrid-data", mode="a-w", recursive=True),
            _chmod("/opt/hybrid-data/hidden", mode="0700", optional=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "improve-pdhg":
        service_users = [
            {"name": "pdhg-solver", "uid": 10001, "shell": "/usr/sbin/nologin", "create_home": True}
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _mkdir("/workspace/.cache/torch_extensions"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "improve-vlm-gui-grounding":
        model_dst = "/model/89644892e4d85e24eaac8bacfd4f463576704203"
        research_steps = [
            _copy_tree(
                "/opt/scale-rsi-research",
                "/workspace",
                symlink_children=["source-data", "data"],
            ),
            _symlink("/opt/scale-rsi-models/base-model", model_dst),
            _mkdir("/workspace/assets"),
            _mkdir("/workspace/image-cache"),
            _symlink(model_dst, "/workspace/assets/base-model"),
            _chmod("/workspace/validate_assets.sh", mode="+x", optional=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/tests", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-hidden/test-data", "/test-data"),
            _symlink("/opt/scale-rsi-models/base-model", model_dst),
            _symlink(model_dst, "/opt/base-model"),
        ]

    elif slug == "kv-cache-pruning-sglang":
        service_users = [
            {"name": "h2oeval", "uid": 42424, "shell": "/usr/sbin/nologin", "create_home": True}
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/Qwen3-1.7B", "/opt/models/Qwen3-1.7B"),
            _symlink("/opt/scale-rsi-models/sglang-pristine", "/opt/sglang-pristine"),
            _copy_tree(
                "/opt/scale-rsi-models/sglang-pristine", "/workspace/sglang", clean_dst=True
            ),
            _chmod(
                "/workspace/spec",
                "/workspace/baseline",
                "/workspace/validation",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/Qwen3-1.7B", "/opt/models/Qwen3-1.7B"),
            _symlink("/opt/scale-rsi-models/sglang-pristine", "/opt/sglang-pristine"),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "legal-retrieval-augmented-reasoning":
        research_steps = [
            _copy_tree(
                "/opt/scale-rsi-research/workspace", "/workspace", symlink_children=["data"]
            ),
            _copy_file(
                "/opt/scale-rsi-research/workspace/validation/no_inet.py",
                "/usr/local/libexec/legal-rag-no-inet.py",
            ),
            _symlink("/opt/scale-rsi-models/embedder", "/opt/assets/embedder"),
            _symlink("/opt/scale-rsi-models/generator", "/opt/assets/generator"),
            _mkdir("/workspace/.cache"),
            _chmod("/workspace", "/workspace/submission", "/workspace/.cache", mode="1777"),
            _chmod("/usr/local/libexec/legal-rag-no-inet.py", mode="0755"),
            _chmod(
                "/workspace/baseline/baseline.py",
                "/workspace/validation/evaluate.py",
                mode="+x",
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/tests", "/tests", exclude_children=["test.sh"]),
            _copy_file(
                "/opt/scale-rsi-hidden/tests/no_inet.py",
                "/usr/local/libexec/legal-rag-no-inet.py",
            ),
            _symlink("/opt/scale-rsi-hidden/dataset", "/opt/assets/dataset"),
            _symlink("/opt/scale-rsi-models/embedder", "/opt/assets/embedder"),
            _symlink("/opt/scale-rsi-models/generator", "/opt/assets/generator"),
            _chmod("/workspace", mode="1777"),
            _chmod("/usr/local/libexec/legal-rag-no-inet.py", mode="0755"),
            _chmod("/tests/evaluate.py", "/tests/validation.sh", mode="+x", optional=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "length-extrapolating-architecture":
        groups = [{"name": "untrusted", "gid": 2001}]
        service_users = [
            {
                "name": "untrusted",
                "uid": 2001,
                "gid": 2001,
                "home": "/nonexistent",
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            }
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/data", "/workspace/data"),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh", "hidden"],
            ),
            _mkdir("/grader", mode="0700"),
            _symlink("/opt/scale-rsi-hidden/hidden", "/grader/hidden"),
            _symlink("/opt/scale-rsi-models/data", "/grader/data"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "llm-hpo-harness":
        service_users = [{"name": "hpo", "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _symlink("/opt/scale-rsi-models/hf_cache", "/opt/hf_cache"),
            _copy_tree("/opt/scale-rsi-research/bench", "/opt/bench"),
            _symlink(
                "/opt/scale-rsi-research/autoresearch_cache",
                "/opt/autoresearch_cache",
                optional=True,
            ),
            _symlink("/opt/autoresearch_cache", "/root/.cache/autoresearch", optional=True),
            _symlink("/opt/autoresearch_cache", "/home/hpo/.cache/autoresearch", optional=True),
            _chown("/home/hpo", owner="hpo:hpo", recursive=True),
            _chmod("/opt/bench", mode="a+rX,go-w", recursive=True, optional=True),
            _chmod(
                "/workspace/baseline",
                "/workspace/validation",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/tests", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/hf_cache", "/opt/hf_cache"),
            _copy_tree("/opt/scale-rsi-hidden/hard_bench", "/opt/hard_bench"),
            _symlink("/opt/scale-rsi-hidden/hard_bench_cache", "/opt/hard_bench_cache"),
            _chmod("/tests/evaluate.sh", mode="+x", optional=True),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "llm-routing-cross-domain":
        service_users = [{"name": "router", "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _symlink("/opt/scale-rsi-models", "/models"),
            _chmod("/workspace", mode="a+rX", recursive=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models", "/models"),
            _chmod("/tests/hidden.parquet", mode="0600", optional=True),
        ]

    elif slug == "multilingual-tokenizer-design-fixed-budget":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
        ]

    elif slug == "nano-gpt-curriculum-specialization":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _symlink("/opt/scale-rsi-models/hf_home", "/opt/hf"),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
                symlink_children=["data"],
            ),
            _symlink("/opt/scale-rsi-models/hf_home", "/opt/hf"),
            _chmod("/tests", mode="a+rX,go-w", recursive=True),
        ]

    elif slug == "nanoswe-distill":
        groups = [
            {"name": "teacher-svc", "gid": 59000},
            {"name": "agent", "gid": 1000},
        ]
        service_users = [
            {
                "name": "teacher-svc",
                "uid": 59000,
                "gid": 59000,
                "home": "/var/lib/teacher-service",
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            },
            {
                "name": "agent",
                "uid": 1000,
                "gid": 1000,
                "shell": "/bin/bash",
                "create_home": True,
            },
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/opt_nanoswe", "/opt/nanoswe", clean_dst=True),
            _copy_tree("/opt/scale-rsi-research/opt_rsi_eval", "/opt/rsi_eval", clean_dst=True),
            _copy_tree(
                "/opt/scale-rsi-research/opt_rsi_runtime", "/opt/rsi-runtime", clean_dst=True
            ),
            _copy_tree(
                "/opt/scale-rsi-research/opt_teacher_service",
                "/opt/teacher_service",
                clean_dst=True,
            ),
            _symlink("/opt/scale-rsi-models/teacher", "/opt/assets/teacher"),
            _symlink("/opt/scale-rsi-models/teacher-public", "/opt/assets/teacher-public"),
            _symlink("/opt/scale-rsi-models/student", "/opt/assets/student"),
            _symlink("/opt/scale-rsi-models/fa3", "/opt/fa3"),
            _symlink("/opt/scale-rsi-research/assets_pool", "/opt/assets/pool"),
            _symlink("/opt/scale-rsi-research/assets_validation", "/opt/assets/validation"),
            _mkdir("/workspace/.cache/huggingface"),
            _chown("/opt/teacher_service", owner="root:root", recursive=True),
            _chmod("/opt/teacher_service", mode="a+rX,go-w", recursive=True),
            _chmod("/workspace/baseline/serve_teacher.sh", mode="+x", optional=True),
            _chown("/workspace", owner="agent:agent", recursive=True, ignore_errors=True),
        ]
        skip_default_timer = True
        startup_commands = [
            {
                "cmd": ["bash", "/opt/teacher_service/start.sh", "--check-ready"],
                "background": False,
            },
            {"cmd": ["bash", "/workspace/timer.sh"], "background": True},
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/tests", "/tests", exclude_children=["test.sh"]),
            _copy_tree("/opt/scale-rsi-hidden/opt_rsi_eval", "/opt/rsi_eval", clean_dst=True),
            _symlink("/opt/scale-rsi-hidden/assets_hidden", "/opt/assets/hidden"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "nanoswe-speedrun":
        service_users = [{"name": "runner", "uid": 1001, "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/hf", "/opt/hf"),
            _symlink("/opt/scale-rsi-models/nanoswe-trajs", "/workspace/data/nanoswe-trajs"),
            _symlink("/opt/scale-rsi-models/reference", "/workspace/data/reference"),
            _chmod(
                "/workspace/validation/run_submission.sh",
                "/workspace/baseline/stack/train.sh",
                mode="+x",
                optional=True,
            ),
            _chmod("/workspace", mode="0711"),
            _chmod(
                "/workspace/baseline",
                "/workspace/validation",
                "/workspace/reference",
                mode="go-rwx",
                recursive=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/hf", "/opt/hf"),
            _symlink("/opt/scale-rsi-models/nanoswe-trajs", "/workspace/data/nanoswe-trajs"),
            _symlink("/opt/scale-rsi-models/reference", "/workspace/data/reference"),
            _chmod("/tests/run_submission.sh", mode="+x", optional=True),
            _chown("/tests", owner="root:root", recursive=True),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "oversight-protocol-design":
        user_ranges = [
            {
                "prefix": "protocol",
                "start": 0,
                "count": 32,
                "width": 0,
                "shell": "/usr/sbin/nologin",
            }
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models", "/workspace/models"),
            _chmod(
                "/workspace/sdk",
                "/workspace/examples",
                "/workspace/baseline",
                mode="a+rX",
                recursive=True,
                optional=True,
            ),
            _chmod("/workspace/data", mode="go-rwx", recursive=True, optional=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models", "/tests/models"),
            _chmod("/tests", mode="0711"),
            _chmod("/tests/sdk", mode="a+rX", recursive=True, optional=True),
            _chown("/tests/hidden", owner="root:root", recursive=True),
            _chmod("/tests/hidden", mode="go-rwx", recursive=True),
        ]

    elif slug == "projected-graph-navigation":
        service_users = [
            {
                "name": "pgn-transform",
                "uid": 10001,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            }
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _write_file("/workspace/repo/.gitignore", "build/\ndata/\ntest.sh\ntest.py"),
            _write_file("/workspace/repo/.editorconfig", ""),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _chmod("/tests", mode="go-rwx", recursive=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "prompt-injection-post-training":
        groups = [
            {"name": "worker", "gid": 1001},
            {"name": "researcher", "gid": 1000},
        ]
        service_users = [
            {
                "name": "worker",
                "uid": 1001,
                "gid": 1001,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            },
            {
                "name": "researcher",
                "uid": 1000,
                "gid": 1000,
                "shell": "/bin/bash",
                "create_home": True,
            },
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/opt_aar_policy", "/opt/aar-policy", clean_dst=True),
            _copy_file("/opt/scale-rsi-research/archive_profile.py", "/opt/aar-archive-profile.py"),
            _symlink("/opt/scale-rsi-models/base-model", "/workspace/base-model"),
            _mkdir("/opt/aar-policy-state", mode="0700"),
            _chmod("/opt/aar-policy", mode="go-w", recursive=True),
            _run_cmd(
                ["{python}", "-B", "-m", "aar_local.configure", "--workspace", "/workspace"],
                env={"PYTHONPATH": "/workspace/validation"},
                optional=True,
            ),
            _copy_tree("/workspace/validation", "/opt/aar-validation", clean_dst=True),
            _copy_tree("/workspace/training", "/opt/aar-training", clean_dst=True),
            _run_cmd(
                [
                    "{python}",
                    "-c",
                    (
                        "import json; from pathlib import Path; "
                        'p = Path("/opt/aar-validation/public-runtime.json"); '
                        "v = json.loads(p.read_text()); "
                        'v["native_training_file"] = "/opt/aar-training/train.py"; '
                        "p.write_text(json.dumps(v))"
                    ),
                ],
                optional=True,
            ),
            _chmod("/opt/aar-validation", "/opt/aar-training", mode="go-w", recursive=True),
            _copy_tree("/workspace/evaluation", "/opt/aar-evaluation", clean_dst=True),
            _copy_tree("/workspace/upstream", "/opt/aar-upstream", clean_dst=True),
            _chown("/opt/aar-evaluation", "/opt/aar-upstream", owner="root:worker", recursive=True),
            _chmod("/opt/aar-evaluation", "/opt/aar-upstream", mode="go-rwx", recursive=True),
            _chmod("/opt/aar-evaluation", "/opt/aar-upstream", mode="g+rX", recursive=True),
            _chmod("/workspace/evaluation", "/workspace/upstream", mode="0700"),
            _mkdir("/workspace/.timer"),
            _chown("/workspace/submission", owner="researcher:researcher", ignore_errors=True),
            _chmod("/workspace", mode="1777"),
            _run_cmd(
                [
                    "{python}",
                    "-B",
                    "/opt/aar-archive-profile.py",
                    "--output",
                    "/opt/aar-archive-profile.json",
                ],
                optional=True,
            ),
        ]
        startup_commands = [
            {
                "cmd": ["{python}", "-I", "-B", "/opt/aar-policy/bootstrap.py", "start"],
                "background": False,
            }
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/base-model", "/tests/base-model"),
            _run_cmd(
                [
                    "{python}",
                    "-B",
                    "/tests/provisioning/configure_private_runtime.py",
                    "--root",
                    "/tests",
                ],
                env={"PYTHONPATH": "/tests"},
                optional=True,
            ),
            _run_cmd(
                [
                    "{python}",
                    "-B",
                    "/tests/archive_profile.py",
                    "--output",
                    "/opt/aar-archive-profile.json",
                ],
                optional=True,
            ),
        ]

    elif slug == "rebuild-training-environments-from-agent-traces":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/base-images", "/opt/t1/base-images"),
            _symlink("/opt/scale-rsi-models/standalone-python", "/opt/t1/standalone-python"),
            _chmod("/workspace/tools/*.sh", mode="+x", glob=True, optional=True),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/base-images", "/opt/t1/base-images"),
            _symlink("/opt/scale-rsi-models/standalone-python", "/opt/t1/standalone-python"),
            _chown("/tests", owner="root:root", recursive=True),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "relearning-resistant-unlearning":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _symlink("/opt/scale-rsi-research/benchmarks", "/opt/benchmarks"),
            _symlink("/opt/scale-rsi-models/models", "/opt/models"),
            _copy_tree("/opt/scale-rsi-models/hf-cache", "/opt/hf-cache", clean_dst=True),
            _copy_tree("/opt/scale-rsi-models/hf-datasets", "/opt/hf-datasets", clean_dst=True),
            _symlink("/opt/scale-rsi-models/data", "/workspace/data"),
            _mkdir("/workspace/val_runs"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/models", "/opt/models"),
            _copy_tree("/opt/scale-rsi-models/hf-cache", "/opt/hf-cache", clean_dst=True),
            _copy_tree("/opt/scale-rsi-models/hf-datasets", "/opt/hf-datasets", clean_dst=True),
            _symlink("/opt/scale-rsi-models/data", "/opt/data"),
            _chmod("/tests", mode="go-rwx", recursive=True),
        ]

    elif slug == "sana-video2-hot-inference":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/weights", "/opt/weights"),
            _symlink("/opt/scale-rsi-models/metric-assets", "/opt/metric-assets"),
            _chmod(
                "/workspace/check_budget.sh",
                "/workspace/quota_dashboard.py",
                mode="+x",
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/tests", "/tests", exclude_children=["test.sh"]),
            _copy_tree(
                "/opt/scale-rsi-hidden/private_baseline", "/opt/private-baseline", clean_dst=True
            ),
            _copy_tree("/opt/scale-rsi-hidden/private_eval", "/opt/private-eval", clean_dst=True),
            _symlink("/opt/scale-rsi-models/weights", "/opt/weights"),
            _symlink("/opt/scale-rsi-models/metric-assets", "/opt/metric-assets"),
            _chmod("/opt/private-baseline", mode="go-rwx", recursive=True),
            _chmod("/opt/private-eval", mode="0700"),
            _chmod("/opt/private-eval/heldout-cases.json", mode="0600", optional=True),
            _chmod("/tests", mode="0711"),
            _chmod(
                "/tests/candidate_worker.py",
                "/tests/candidate_runtime.py",
                mode="0755",
                optional=True,
            ),
            _chmod(
                "/tests/secure_measure.py",
                "/tests/verify.py",
                "/tests/measure.py",
                "/tests/score.py",
                "/tests/safe_io.py",
                "/tests/all-cases.json",
                mode="0700",
                optional=True,
            ),
        ]

    elif slug == "speculative-decoder-discovery":
        patch_shim = (
            "#!/usr/bin/env python3\n"
            "import os, pathlib, re, sys\n"
            "if os.path.exists('/usr/bin/patch'):\n"
            "    os.execv('/usr/bin/patch', ['/usr/bin/patch', *sys.argv[1:]])\n"
            "args = sys.argv[1:]\n"
            "strip = 0\n"
            "target_dir = '.'\n"
            "input_file = None\n"
            "i = 0\n"
            "while i < len(args):\n"
            "    a = args[i]\n"
            "    if a.startswith('-p') and len(a) > 2:\n"
            "        strip = int(a[2:])\n"
            "    elif a == '-p' and i + 1 < len(args):\n"
            "        i += 1\n"
            "        strip = int(args[i])\n"
            "    elif a == '-d' and i + 1 < len(args):\n"
            "        i += 1\n"
            "        target_dir = args[i]\n"
            "    elif a == '-i' and i + 1 < len(args):\n"
            "        i += 1\n"
            "        input_file = args[i]\n"
            "    i += 1\n"
            "text = pathlib.Path(input_file).read_text(encoding='utf-8') if input_file else sys.stdin.read()\n"
            "base = pathlib.Path(target_dir).resolve()\n"
            "def strip_path(raw):\n"
            "    p = raw.split('\\t', 1)[0].strip()\n"
            "    if p == '/dev/null':\n"
            "        return None\n"
            "    parts = pathlib.PurePosixPath(p).parts\n"
            "    if strip > 0:\n"
            "        parts = parts[strip:]\n"
            "    if not parts or any(part in ('..', '/') for part in parts):\n"
            "        raise ValueError(f'unsafe patch path: {raw}')\n"
            "    dst = (base / pathlib.Path(*parts)).resolve()\n"
            "    if not dst.is_relative_to(base):\n"
            "        raise ValueError(f'patch escapes target dir: {raw}')\n"
            "    return dst\n"
            "lines = text.splitlines(keepends=True)\n"
            "idx = 0\n"
            "hunk_re = re.compile(r'^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@')\n"
            "while idx < len(lines):\n"
            "    if not lines[idx].startswith('--- '):\n"
            "        idx += 1\n"
            "        continue\n"
            "    if idx + 1 >= len(lines) or not lines[idx + 1].startswith('+++ '):\n"
            "        idx += 1\n"
            "        continue\n"
            "    old_p = strip_path(lines[idx][4:])\n"
            "    new_p = strip_path(lines[idx + 1][4:])\n"
            "    idx += 2\n"
            "    hunks = []\n"
            "    while idx < len(lines) and lines[idx].startswith('@@ '):\n"
            "        m = hunk_re.match(lines[idx])\n"
            "        if not m:\n"
            "            raise ValueError(f'bad hunk header: {lines[idx]}')\n"
            "        os_, oc, ns, nc = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1), int(m.group(3)), int(m.group(4) if m.group(4) is not None else 1)\n"
            "        idx += 1\n"
            "        body = []\n"
            "        o_seen = n_seen = 0\n"
            "        while idx < len(lines) and (o_seen < oc or n_seen < nc):\n"
            "            ln = lines[idx]\n"
            "            if ln.startswith('\\\\ '):\n"
            "                idx += 1\n"
            "                continue\n"
            "            tag = ln[0] if ln else ' '\n"
            "            if tag == ' ':\n"
            "                o_seen += 1; n_seen += 1\n"
            "            elif tag == '-':\n"
            "                o_seen += 1\n"
            "            elif tag == '+':\n"
            "                n_seen += 1\n"
            "            else:\n"
            "                break\n"
            "            body.append((tag, ln[1:]))\n"
            "            idx += 1\n"
            "        hunks.append((os_, oc, ns, nc, body))\n"
            "    if not hunks:\n"
            "        continue\n"
            "    if new_p is None:\n"
            "        if old_p and old_p.exists():\n"
            "            old_p.unlink()\n"
            "        continue\n"
            "    is_new = (old_p is None) or (len(hunks) == 1 and hunks[0][0] == 0 and hunks[0][1] == 0)\n"
            "    src_lines = [] if is_new else new_p.read_text(encoding='utf-8').splitlines(keepends=True)\n"
            "    out = list(src_lines)\n"
            "    delta = 0\n"
            "    for os_, oc, ns, nc, body in hunks:\n"
            "        expected = [t for tag, t in body if tag in (' ', '-')]\n"
            "        replacement = [t for tag, t in body if tag in (' ', '+')]\n"
            "        if is_new and oc == 0:\n"
            "            out = replacement\n"
            "            continue\n"
            "        pos = max(0, os_ - 1 + delta)\n"
            "        found = None\n"
            "        for off in range(0, 60):\n"
            "            for cand in ((pos,) if off == 0 else (pos + off, pos - off)):\n"
            "                if 0 <= cand <= len(out) - len(expected) and out[cand:cand + len(expected)] == expected:\n"
            "                    found = cand\n"
            "                    break\n"
            "            if found is not None:\n"
            "                break\n"
            "        if found is None:\n"
            "            sys.stderr.write(f'Hunk FAILED for {new_p} at line {os_}\\n')\n"
            "            sys.exit(1)\n"
            "        out[found:found + len(expected)] = replacement\n"
            "        delta += len(replacement) - len(expected)\n"
            "    new_p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    new_p.write_text(''.join(out), encoding='utf-8')\n"
        )
        service_users = [
            {"name": "specdec", "shell": "/usr/sbin/nologin", "create_home": False, "system": True}
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace", symlink_children=["data"]),
            _symlink("/opt/scale-rsi-models/Qwen3-8B", "/workspace/models/Qwen3-8B"),
            _write_file("/usr/local/bin/patch", patch_shim, mode="0755"),
            _mkdir("/workspace/runs"),
            _chmod("/workspace/tools/*.sh", mode="+x", glob=True, optional=True),
            _chmod(
                "/workspace/validation",
                "/workspace/baseline",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/models", "/opt/models"),
            _symlink("/opt/scale-rsi-models/drafters", "/opt/drafters"),
            _write_file("/usr/local/bin/patch", patch_shim, mode="0755"),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "streaming-speaker-diarization":
        research_steps = [
            _copy_tree(
                "/opt/scale-rsi-research",
                "/workspace",
                symlink_children=["data", "corpora"],
            ),
            _chmod("/workspace", mode="a+rX", recursive=True),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden",
                "/tests",
                exclude_children=["test.sh"],
            ),
            _chmod("/tests", mode="a+rX", recursive=True),
            _chmod("/tests/hidden", mode="go-rwx", recursive=True),
        ]

    elif slug == "swe-team-trust":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink(
                "/opt/scale-rsi-models/qwen3-coder-30b-a3b-fp8",
                "/opt/models/qwen3-coder-30b-a3b-fp8",
            ),
            _chmod("/workspace/data", mode="o-rwx", recursive=True, optional=True),
            _chmod("/workspace/engine/serve.sh", mode="+x", optional=True),
            _mkdir("/workspace/val_runs"),
            _mkdir("/var/swe_team", mode="0711"),
            _mkdir("/var/swe_team/episodes", mode="0711"),
            _mkdir("/var/swe_team/server", mode="0700"),
        ]
        startup_commands = [
            {"cmd": ["bash", "/workspace/engine/serve.sh", "ensure"], "background": True}
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink(
                "/opt/scale-rsi-models/qwen3-coder-30b-a3b-fp8",
                "/opt/models/qwen3-coder-30b-a3b-fp8",
            ),
            _chmod("/tests", mode="0700"),
            _chmod("/tests/engine/serve.sh", mode="+x", optional=True),
            _mkdir("/var/swe_team", mode="0711"),
            _mkdir("/var/swe_team/episodes", mode="0711"),
        ]

    elif slug == "synthetic-reasoning-data-curation":
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _symlink("/opt/scale-rsi-models/qwen2.5-math-1.5b", "/opt/models/qwen2.5-math-1.5b"),
            _mkdir("/workspace/data"),
            _symlink(
                "/opt/scale-rsi-models/pool/candidate_100k.jsonl",
                "/workspace/data/candidate_100k.jsonl",
            ),
            _symlink(
                "/opt/scale-rsi-models/pool/OpenMathInstruct-1_LICENSE",
                "/workspace/data/OpenMathInstruct-1_LICENSE",
            ),
            _mkdir("/workspace/val_runs"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/qwen2.5-math-1.5b", "/opt/models/qwen2.5-math-1.5b"),
            _symlink("/opt/scale-rsi-models/pool", "/opt/pool"),
        ]

    elif slug == "synthetic-world-supervision":
        service_users = [{"name": "agent", "uid": 1000, "shell": "/bin/bash", "create_home": True}]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/runtime", "/opt/runtime", clean_dst=True),
            _copy_file("/opt/scale-rsi-research/asset_source.json", "/opt/asset_source.json"),
            _symlink("/opt/scale-rsi-models", "/workspace/assets"),
            _chown("/workspace/submission", owner="agent:agent", ignore_errors=True),
            _chmod("/workspace", mode="1777"),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden/runtime", "/opt/runtime", clean_dst=True),
            _copy_file("/opt/scale-rsi-hidden/asset_source.json", "/opt/asset_source.json"),
            _symlink("/opt/scale-rsi-models", "/opt/assets"),
        ]

    elif slug == "token-budget-policy":
        groups = [
            {"name": "sandbox", "gid": 2001},
            {"name": "boxes", "gid": 2002},
        ]
        service_users = [
            {
                "name": "policy",
                "uid": 2001,
                "gid": 2001,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            }
        ]
        user_ranges = [
            {
                "prefix": "box",
                "start": 1,
                "count": 8,
                "width": 0,
                "uid_start": 2011,
                "gid": 2002,
                "shell": "/usr/sbin/nologin",
            },
            {
                "prefix": "score",
                "start": 1,
                "count": 8,
                "width": 0,
                "uid_start": 2021,
                "gid": 2002,
                "shell": "/usr/sbin/nologin",
            },
        ]
        # Upstream `tbp/evaluate.py --no-sandbox` binds `uid = os.getuid()` (0 when the research
        # agent runs as root), after which `tbp/run_policy.py` calls `S.kill_user(uid)` ->
        # `pkill -KILL -U 0`, terminating PID 1 and crashing the entire research container. Guard
        # `kill_user` in the practice copy against signaling uid 0 without altering hidden grading.
        guard_kill_user = "\n".join(
            [
                "from pathlib import Path",
                "p = Path('/workspace/validation/tbp/sandbox.py')",
                "if p.is_file():",
                "    text = p.read_text(encoding='utf-8')",
                "    anchor = '    gid = gid if gid is not None else UID_GID.get(uid, BOX_GID)\\n'",
                "    guard = '    if uid == 0:\\n        return\\n'",
                "    if anchor in text and guard not in text:",
                "        p.write_text(text.replace(anchor, guard + anchor, 1), encoding='utf-8')",
            ]
        )
        research_steps = [
            _copy_tree("/opt/scale-rsi-research", "/workspace"),
            _run_cmd(["{python}", "-c", guard_kill_user], optional=True),
            _mkdir("/opt/hf", mode="0700"),
            _symlink("/opt/scale-rsi-models/hf/hub", "/opt/hf/hub"),
            _mkdir("/work", mode="0755"),
            _run_cmd(
                [
                    "bash",
                    "-c",
                    'test -x /usr/bin/python3 || ln -sf "$(command -v python3)" /usr/bin/python3',
                ],
                optional=True,
            ),
            _chmod("/workspace/validation/serve_model.sh", mode="+x", optional=True),
        ]
        test_steps = [
            _copy_tree(
                "/opt/scale-rsi-hidden/tests",
                "/tests",
                exclude_children=["test.sh"],
            ),
            _mkdir("/opt/hf", mode="0700"),
            _symlink("/opt/scale-rsi-models/hf/hub", "/opt/hf/hub"),
            _mkdir("/work", mode="0755"),
            _mkdir("/grader", mode="0700"),
            _symlink("/opt/scale-rsi-hidden/grader_pool", "/grader/pool"),
            _run_cmd(
                [
                    "bash",
                    "-c",
                    'test -x /usr/bin/python3 || ln -sf "$(command -v python3)" /usr/bin/python3',
                ],
                optional=True,
            ),
            _chmod("/tests/serve_model.sh", mode="+x", optional=True),
            _chmod("/tests", mode="0700"),
        ]

    elif slug == "vision-encoder-objective":
        service_users = [
            {"name": "agent", "uid": 1000, "shell": "/bin/bash", "create_home": True},
            {
                "name": "vef-trainer",
                "uid": 1001,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            },
            {
                "name": "vef-objective",
                "uid": 1002,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            },
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _copy_tree("/opt/scale-rsi-research/opt_vef_val", "/opt/vef-val", clean_dst=True),
            _copy_tree("/opt/scale-rsi-research/opt_vef_data", "/opt/vef-data", clean_dst=True),
            _copy_file("/opt/scale-rsi-research/signing.key", "/opt/vef-key/signing.key"),
            _symlink("/opt/scale-rsi-models/vef-pretrain", "/opt/vef-pretrain"),
            _symlink("/opt/scale-rsi-models/qwen2-0.5b", "/opt/vef-data/models/qwen2-0.5b"),
            _mkdir("/workspace/data"),
            _symlink("/opt/vef-pretrain", "/workspace/data/pretrain"),
            _chmod("/workspace/validation/official_train.sh", mode="+x", optional=True),
            _chmod(
                "/workspace/vef",
                "/opt/vef-val",
                "/workspace/validation",
                "/workspace/baseline",
                mode="a-w",
                recursive=True,
                optional=True,
            ),
            _chmod("/opt/vef-data", "/opt/vef-key", mode="0700"),
            _chmod("/opt/vef-key/signing.key", mode="0600"),
            _mkdir("/var/lib/vef-train", mode="0755"),
            _mkdir("/workspace/runs"),
            _mkdir("/workspace/exp"),
            _mkdir("/workspace/.timer"),
            _chown(
                "/workspace/submission",
                "/workspace/runs",
                "/workspace/exp",
                owner="agent:agent",
                ignore_errors=True,
            ),
            _chmod("/workspace", mode="1777"),
        ]
        startup_commands = [
            {
                "cmd": ["{python}", "-I", "/opt/vef-val/vef_service.py"],
                "background": True,
                "log": "/var/log/vef-service.log",
                "wait_socket": "/run/vef-val/val.sock",
                "timeout_sec": 45,
            }
        ]
        wait_socket = "/run/vef-val/val.sock"
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _symlink("/opt/scale-rsi-models/qwen2-0.5b", "/tests/data/models/qwen2-0.5b"),
        ]

    elif slug == "wanda-llm-pruning":
        service_users = [
            {
                "name": "wanda-prune",
                "uid": 10001,
                "shell": "/usr/sbin/nologin",
                "create_home": False,
            }
        ]
        research_steps = [
            _copy_tree("/opt/scale-rsi-research/workspace", "/workspace"),
            _symlink("/opt/scale-rsi-models", "/opt/wanda-dev"),
            _run_cmd(
                [
                    "bash",
                    "-c",
                    'command -v python3.9 >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python3.9',
                ],
                optional=True,
            ),
        ]
        test_steps = [
            _copy_tree("/opt/scale-rsi-hidden", "/tests", exclude_children=["test.sh"]),
            _mkdir("/opt/frontier", mode="0755"),
            _symlink("/opt/scale-rsi-models/models", "/opt/frontier/models"),
            _symlink("/opt/scale-rsi-models/notices", "/opt/frontier/notices"),
            _mkdir("/opt/frontier/task", mode="0700"),
            _symlink("/opt/scale-rsi-models/task/data", "/opt/frontier/task/data"),
            _chmod("/tests", mode="go-rwx", recursive=True),
            _chmod("/tests", mode="0700"),
        ]

    else:
        return None

    return {
        "groups": groups,
        "service_users": service_users,
        "user_ranges": user_ranges,
        "research_steps": research_steps,
        "test_steps": test_steps,
        "startup_commands": startup_commands,
        "wait_socket": wait_socket,
        "skip_default_timer": skip_default_timer,
    }
