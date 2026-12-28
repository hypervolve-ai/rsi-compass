"""Declarative Dockerfile bootstrap parser and remote container materializer.

Allows prebuilt cluster images to execute task `environment/` overlays (`ENV`, `COPY`, `WORKDIR`,
`mkdir`/`chmod`/`ln -s`, and `ENTRYPOINT`) without running a local or remote `docker build`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import stat
import yaml

_VAR_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


@dataclass(frozen=True)
class BootstrapCopy:
    """One host file or directory copied into a prebuilt container during startup bootstrap."""

    source: Path
    target: str
    executable: bool = False


@dataclass(frozen=True)
class BootstrapChmod:
    """Explicit mode applied to a container path during startup bootstrap."""

    mode: str
    target: str


@dataclass(frozen=True)
class BootstrapSymlink:
    """Symbolic link created inside the container during startup bootstrap."""

    target_path: str
    link_path: str


@dataclass(frozen=True)
class BootstrapSpec:
    """Declarative subset of a task Dockerfile needed to bootstrap a prebuilt container image."""

    base_image: str | None = None
    env: dict[str, str] = None  # type: ignore[assignment]
    workdir: str | None = None
    copies: tuple[BootstrapCopy, ...] = ()
    mkdirs: tuple[str, ...] = ()
    chmods: tuple[BootstrapChmod, ...] = ()
    symlinks: tuple[BootstrapSymlink, ...] = ()
    entrypoint: tuple[str, ...] = ()
    entrypoint_is_daemon: bool = False
    extra_commands: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.env is None:
            object.__setattr__(self, "env", {})


def _expand_vars(text: str, variables: Mapping[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return variables.get(name, match.group(0))

    return _VAR_RE.sub(_replace, text)


def _logical_dockerfile_lines(text: str) -> list[str]:
    """Join backslash-continued Dockerfile lines and strip comments and empty lines."""
    lines: list[str] = []
    current = ""
    for raw in text.splitlines():
        stripped = raw.strip()
        if not current:
            if not stripped or stripped.startswith("#"):
                continue
        else:
            if stripped.startswith("#"):
                continue
        if stripped.endswith("\\"):
            current += stripped[:-1] + " "
        else:
            current += stripped
            lines.append(current.strip())
            current = ""
    if current.strip():
        lines.append(current.strip())
    return lines


def _parse_env_instruction(rest: str, variables: Mapping[str, str]) -> dict[str, str]:
    tokens = shlex.split(rest)
    if not tokens:
        return {}
    if "=" not in tokens[0]:
        # Legacy two-token form: `ENV KEY value with spaces`
        key, _, value = rest.partition(" ")
        raw_val = value.strip()
        if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ("'", '"'):
            raw_val = raw_val[1:-1]
        return {key.strip(): _expand_vars(raw_val, variables)}
    parsed: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        if key:
            parsed[key] = _expand_vars(value, variables)
    return parsed


def _parse_json_or_shell_exec(rest: str) -> tuple[str, ...]:
    stripped = rest.strip()
    if stripped.startswith("["):
        loaded = json.loads(stripped)
        if isinstance(loaded, list) and all(isinstance(item, str) for item in loaded):
            return tuple(loaded)
    return tuple(shlex.split(stripped))


def _extract_run_fs_ops(
    rest: str,
    mkdirs: list[str],
    chmods: list[BootstrapChmod],
    symlinks: list[BootstrapSymlink],
) -> None:
    """Extract safe directory-creation, chmod, and symlink operations from `RUN` lines.

    Package-manager installations (`apt-get`, `pip install`, etc.) are intentionally skipped because
    remote cluster images are prebuilt.
    """
    segments = [part.strip() for part in re.split(r"&&|;", rest) if part.strip()]
    for segment in segments:
        try:
            tokens = shlex.split(segment)
        except ValueError:
            continue
        if not tokens:
            continue
        cmd = tokens[0]
        if cmd == "mkdir":
            for arg in tokens[1:]:
                if not arg.startswith("-") and arg.startswith("/"):
                    mkdirs.append(arg)
        elif cmd == "chmod":
            args = [arg for arg in tokens[1:] if not arg.startswith("-")]
            if len(args) >= 2:
                mode = args[0]
                for target in args[1:]:
                    if target.startswith("/"):
                        chmods.append(BootstrapChmod(mode=mode, target=target))
        elif cmd == "ln":
            flags = [arg for arg in tokens[1:] if arg.startswith("-")]
            args = [arg for arg in tokens[1:] if not arg.startswith("-")]
            if any("s" in flag for flag in flags) and len(args) == 2:
                src, dst = args
                if src.startswith("/") and dst.startswith("/"):
                    symlinks.append(BootstrapSymlink(target_path=src, link_path=dst))


def resolve_build_context(environment_dir: Path) -> Path:
    """Resolve the Docker build context directory for either `environment/` or `tests/`."""
    env_dir = Path(environment_dir).resolve()
    dockerfile = env_dir / "Dockerfile"
    if dockerfile.is_file():
        return env_dir
    compose_path = env_dir / "docker-compose.yaml"
    if compose_path.is_file():
        data = yaml.safe_load(compose_path.read_text()) or {}
        build = data.get("services", {}).get("main", {}).get("build")
        if isinstance(build, dict) and isinstance(build.get("context"), str):
            raw_ctx = build["context"].replace("${CONTEXT_DIR}", str(env_dir))
            candidate = (env_dir / raw_ctx).resolve()
            if (candidate / "Dockerfile").is_file():
                return candidate
        elif isinstance(build, str):
            raw_ctx = build.replace("${CONTEXT_DIR}", str(env_dir))
            candidate = (env_dir / raw_ctx).resolve()
            if (candidate / "Dockerfile").is_file():
                return candidate
    sibling = (env_dir.parent / "environment").resolve()
    if (sibling / "Dockerfile").is_file():
        return sibling
    return env_dir


def _is_wrapper_entrypoint(entrypoint: tuple[str, ...], copies: Sequence_copies) -> bool:
    """Return True when the entrypoint script delegates to `exec "$@"` (runs once and exits)."""
    if not entrypoint:
        return False
    target = entrypoint[0]
    for item in copies:
        if item.target == target and item.source.is_file():
            try:
                content = item.source.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return False
            return 'exec "$@"' in content or "exec $@" in content
    return False


Sequence_copies = tuple[BootstrapCopy, ...] | list[BootstrapCopy]


def parse_dockerfile_bootstrap(
    environment_dir: Path,
    *,
    build_args: Mapping[str, str] | None = None,
) -> BootstrapSpec:
    """Parse the deterministic bootstrap directives of a task's `Dockerfile`."""
    context_dir = resolve_build_context(environment_dir)
    dockerfile = context_dir / "Dockerfile"
    if not dockerfile.is_file():
        return BootstrapSpec()

    args: dict[str, str] = {}
    provided_args = {str(k): str(v) for k, v in (build_args or {}).items()}
    base_image: str | None = None
    env: dict[str, str] = {}
    workdir: str | None = None
    copies: list[BootstrapCopy] = []
    mkdirs: list[str] = []
    chmods: list[BootstrapChmod] = []
    symlinks: list[BootstrapSymlink] = []
    entrypoint: tuple[str, ...] = ()

    for line in _logical_dockerfile_lines(dockerfile.read_text(encoding="utf-8")):
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        directive, rest = parts[0].upper(), parts[1].strip()
        if directive == "ARG":
            if "=" in rest:
                name, default = rest.split("=", 1)
                name = name.strip()
                args[name] = provided_args.get(name, default.strip().strip('"').strip("'"))
            else:
                name = rest.strip()
                if name in provided_args:
                    args[name] = provided_args[name]
        elif directive == "FROM":
            tokens = [tok for tok in shlex.split(rest) if not tok.startswith("--")]
            if tokens:
                base_image = _expand_vars(tokens[0], {**args, **provided_args})
        elif directive == "ENV":
            env.update(_parse_env_instruction(rest, {**args, **provided_args, **env}))
        elif directive == "WORKDIR":
            workdir = _expand_vars(shlex.split(rest)[0], {**args, **provided_args, **env})
        elif directive == "COPY":
            tokens = [tok for tok in shlex.split(rest) if not tok.startswith("--")]
            if len(tokens) < 2:
                continue
            *sources, raw_dest = tokens
            dest = _expand_vars(raw_dest, {**args, **provided_args, **env})
            dest_is_dir = dest.endswith("/") or len(sources) > 1
            for src_rel in sources:
                src_path = (context_dir / src_rel).resolve()
                if not src_path.is_relative_to(context_dir):
                    raise ValueError(f"Dockerfile COPY escapes build context: {src_rel}")
                if not src_path.exists():
                    continue
                if dest_is_dir:
                    target = str(PurePosixPath(dest) / src_path.name)
                else:
                    target = str(PurePosixPath(dest))
                is_exec = (
                    bool(src_path.stat().st_mode & stat.S_IXUSR)
                    or src_path.suffix == ".sh"
                    or target.startswith("/usr/local/bin/")
                )
                copies.append(BootstrapCopy(source=src_path, target=target, executable=is_exec))
        elif directive == "RUN":
            _extract_run_fs_ops(rest, mkdirs, chmods, symlinks)
        elif directive == "ENTRYPOINT":
            entrypoint = _parse_json_or_shell_exec(rest)

    entrypoint_is_daemon = bool(entrypoint) and not _is_wrapper_entrypoint(entrypoint, copies)
    return BootstrapSpec(
        base_image=base_image,
        env=env,
        workdir=workdir,
        copies=tuple(copies),
        mkdirs=tuple(dict.fromkeys(mkdirs)),
        chmods=tuple(chmods),
        symlinks=tuple(symlinks),
        entrypoint=entrypoint,
        entrypoint_is_daemon=entrypoint_is_daemon,
    )


APPLY_BOOTSTRAP_SCRIPT = '''#!/usr/bin/env python3
"""Apply a staged BootstrapSpec inside a remote prebuilt container."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _apply_mode(target: Path, mode_spec: str) -> None:
    if mode_spec.isdigit():
        os.chmod(target, int(mode_spec, 8))
    elif mode_spec == "+x":
        os.chmod(target, target.stat().st_mode | 0o111)


def main() -> int:
    bundle_dir = Path(sys.argv[1]).resolve()
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))

    # Mark standard container runtime sentinel so container-only safety guards
    # (such as finish_research.py) recognize Kubernetes/containerd pods.
    sentinel = Path("/run/.containerenv")
    if not sentinel.exists() and not Path("/.dockerenv").exists():
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        try:
            sentinel.touch()
        except OSError:
            pass

    for directory in manifest.get("mkdirs", []):
        path = Path(directory)
        if path.exists():
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError:
            if not path.exists():
                raise

    for entry in manifest.get("copies", []):
        src = bundle_dir / entry["staged"]
        dst = Path(entry["target"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            if dst.exists() and not dst.is_dir():
                dst.unlink()
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
            if entry.get("executable"):
                os.chmod(dst, dst.stat().st_mode | 0o755)

    for entry in manifest.get("chmods", []):
        target = Path(entry["target"])
        if target.exists():
            try:
                _apply_mode(target, entry["mode"])
            except OSError:
                pass

    for entry in manifest.get("symlinks", []):
        link = Path(entry["link_path"])
        target = entry["target_path"]
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        os.symlink(target, link)

    run_env = dict(os.environ)
    run_env.update(manifest.get("env", {}))
    cwd = manifest.get("workdir") or None
    if cwd:
        Path(cwd).mkdir(parents=True, exist_ok=True)

    for command in manifest.get("extra_commands", []):
        result = subprocess.run(
            ["/bin/bash", "-c", command],
            cwd=cwd,
            env=run_env,
            check=False,
        )
        if result.returncode != 0:
            return result.returncode

    entrypoint = manifest.get("entrypoint") or []
    if entrypoint:
        if manifest.get("entrypoint_is_daemon"):
            log_path = bundle_dir / "entrypoint-daemon.log"
            with log_path.open("wb") as log_file:
                proc = subprocess.Popen(
                    entrypoint,
                    cwd=cwd,
                    env=run_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            time.sleep(0.5)
            if proc.poll() is not None:
                sys.stderr.write(log_path.read_text(encoding="utf-8", errors="replace"))
                return proc.returncode or 1
        else:
            result = subprocess.run(
                [*entrypoint, "true"],
                cwd=cwd,
                env=run_env,
                check=False,
            )
            if result.returncode != 0:
                return result.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def stage_bootstrap_bundle(
    spec: BootstrapSpec,
    staging_dir: Path,
    *,
    runtime_env: Mapping[str, str] | None = None,
) -> Path:
    """Materialize a self-contained bootstrap bundle on shared storage for container startup."""
    staging = Path(staging_dir).resolve()
    if staging.exists():
        shutil.rmtree(staging)
    files_dir = staging / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    staged_copies = []
    for idx, item in enumerate(spec.copies):
        rel = f"files/{idx:02d}-{item.source.name}"
        dest = staging / rel
        if item.source.is_dir():
            shutil.copytree(item.source, dest)
        else:
            shutil.copy2(item.source, dest)
        staged_copies.append(
            {
                "staged": rel,
                "target": item.target,
                "executable": bool(item.executable),
            }
        )

    merged_env = {**spec.env, **{str(k): str(v) for k, v in (runtime_env or {}).items()}}
    manifest = {
        "base_image": spec.base_image,
        "env": merged_env,
        "workdir": spec.workdir,
        "copies": staged_copies,
        "mkdirs": list(spec.mkdirs),
        "chmods": [{"mode": item.mode, "target": item.target} for item in spec.chmods],
        "symlinks": [
            {"target_path": item.target_path, "link_path": item.link_path} for item in spec.symlinks
        ],
        "entrypoint": list(spec.entrypoint),
        "entrypoint_is_daemon": bool(spec.entrypoint_is_daemon),
        "extra_commands": list(spec.extra_commands),
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    script_path = staging / "apply_bootstrap.py"
    script_path.write_text(APPLY_BOOTSTRAP_SCRIPT, encoding="utf-8")
    os.chmod(script_path, 0o755)
    for root, dirs, files in os.walk(staging):
        os.chmod(root, 0o755)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o755)
        for name in files:
            path = os.path.join(root, name)
            mode = os.stat(path).st_mode
            os.chmod(path, mode | 0o444)
    return staging
