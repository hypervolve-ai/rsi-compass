"""Shared-filesystem mount validation and rendering for remote cluster backends."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path, PurePosixPath
import shutil

from infra.task_environment import RuntimeMount


def _normalize_target(raw_target: str) -> str:
    """Validate and normalize an absolute POSIX container mount target."""
    if not isinstance(raw_target, str) or not raw_target.strip():
        raise ValueError(f"Mount target must be a non-empty path, got {raw_target!r}")
    target = PurePosixPath(raw_target)
    if not target.is_absolute():
        raise ValueError(f"Mount target must be absolute, got {raw_target!r}")
    if ".." in target.parts:
        raise ValueError(f"Mount target cannot contain '..': {raw_target!r}")
    if len(target.parts) < 2:
        raise ValueError(f"Mount target cannot be '/': {raw_target!r}")
    return target.as_posix()


def _paths_overlap(left: str, right: str) -> bool:
    """Return True if two POSIX paths are equal or one is nested inside the other."""
    a, b = PurePosixPath(left), PurePosixPath(right)
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _stage_readonly_dir(source: Path, staging_dir: Path, index: int) -> Path:
    """Copy a read-only host directory into shared storage so remote pods can mount it."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in source.name)
    dest = (staging_dir / f"{index:02d}-{safe_name or 'mount'}").resolve()
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(source, dest, symlinks=False)
    for root, dirs, files in os.walk(dest):
        os.chmod(root, 0o755)
        for name in dirs:
            os.chmod(os.path.join(root, name), 0o755)
        for name in files:
            path = os.path.join(root, name)
            mode = os.stat(path).st_mode
            os.chmod(path, (mode | 0o444) & ~0o222)
    return dest


def normalize_remote_mounts(
    mounts: Sequence[RuntimeMount],
    *,
    storage_root: Path | str | None = None,
    staging_dir: Path | str | None = None,
    reserved_targets: Sequence[str] = (),
    ensure_writable_dirs: bool = False,
) -> tuple[RuntimeMount, ...]:
    """Validate, canonicalize, and deduplicate directory mounts for remote cluster pods.

    Enforces cluster-safe invariants shared by Kubernetes PVC subPath mounts and volume binds:
    - Directory-only mounts (single-file sources are rejected because cluster pods cannot bind
      regular files reliably across storage drivers).
    - Symlink-free canonical host paths via `Path.resolve()` (avoids kubelet `O_NOFOLLOW`
      subPath failures).
    - Non-overlapping container targets: exact redundant inner mounts with matching mode and
      relative source path are dropped; conflicting nested mounts raise `ValueError`.
    - Shared-storage confinement under `storage_root` when configured; read-only host directories
      outside `storage_root` may be staged into `staging_dir` if `staging_dir` is under
      `storage_root`, whereas writable directories outside `storage_root` always fail loudly.
    """
    resolved_root = Path(storage_root).expanduser().resolve() if storage_root is not None else None
    resolved_staging = Path(staging_dir).expanduser().resolve() if staging_dir is not None else None
    if (
        resolved_root is not None
        and resolved_staging is not None
        and not resolved_staging.is_relative_to(resolved_root)
    ):
        raise ValueError(
            f"staging_dir {resolved_staging} must reside inside storage_root {resolved_root}"
        )

    normalized_reserved = tuple(_normalize_target(path) for path in reserved_targets if path)
    canonical: list[RuntimeMount] = []

    for idx, mount in enumerate(mounts):
        target = _normalize_target(mount.target)
        for reserved in normalized_reserved:
            if _paths_overlap(target, reserved):
                raise ValueError(
                    f"Mount target {target} conflicts with reserved backend path {reserved}"
                )

        raw_source = Path(mount.source).expanduser()
        if ensure_writable_dirs and not mount.read_only and not raw_source.exists():
            raw_source.mkdir(parents=True, exist_ok=True)
        if not raw_source.exists():
            raise ValueError(f"Mount source does not exist: {raw_source} -> {target}")
        resolved_source = raw_source.resolve()
        if resolved_source.is_file() or not resolved_source.is_dir():
            raise ValueError(
                f"Remote cluster mounts support directories only, got {resolved_source} -> {target}"
            )

        if resolved_root is not None and not resolved_source.is_relative_to(resolved_root):
            if mount.read_only and resolved_staging is not None:
                resolved_source = _stage_readonly_dir(resolved_source, resolved_staging, idx)
            else:
                raise ValueError(
                    f"Mount source {resolved_source} (-> {target}) is outside shared "
                    f"storage_root {resolved_root}"
                )

        canonical.append(
            RuntimeMount(
                source=str(resolved_source),
                target=target,
                read_only=bool(mount.read_only),
            )
        )

    # Sort outermost targets first so an outer mount is evaluated before any nested target.
    kept: list[RuntimeMount] = []
    for mount in sorted(
        canonical, key=lambda item: (PurePosixPath(item.target).parts, item.source)
    ):
        target_path = PurePosixPath(mount.target)
        outer = next(
            (existing for existing in kept if target_path.is_relative_to(existing.target)),
            None,
        )
        if outer is None:
            kept.append(mount)
            continue
        rel = target_path.relative_to(outer.target)
        expected_source = (Path(outer.source) / rel).resolve()
        if outer.read_only == mount.read_only and expected_source == Path(mount.source):
            continue
        outer_mode = "ro" if outer.read_only else "rw"
        inner_mode = "ro" if mount.read_only else "rw"
        raise ValueError(
            f"Nested mount conflict: {mount.source} -> {mount.target} ({inner_mode}) "
            f"conflicts with {outer.source} -> {outer.target} ({outer_mode})"
        )

    return tuple(kept)


def ensure_writable_mount_permissions(
    mounts: Sequence[RuntimeMount],
    *,
    include_readonly_roots: bool = False,
) -> None:
    """Ensure host-owned mount roots remain accessible inside unprivileged userns pods.

    Inside `unshare -rn` (1-uid user namespace mapping container root 0 -> 0), root loses
    `CAP_DAC_OVERRIDE` over host-owned unmapped UIDs. Granting world rwx on writable trial
    storage roots owned by the current host UID lets isolated container workers write cleanly.
    When `include_readonly_roots` is True, non-credential read-only mount roots owned by the
    current host UID also gain `o+rx` so userns pods can traverse `0700` staging/cache roots.
    """
    uid = os.getuid()
    for mount in mounts:
        path = Path(mount.source)
        try:
            stat_info = path.stat()
        except OSError:
            continue
        if stat_info.st_uid != uid:
            continue
        if not mount.read_only:
            os.chmod(path, stat_info.st_mode | 0o777)
        elif include_readonly_roots and "credential" not in mount.target.lower():
            os.chmod(path, stat_info.st_mode | 0o555)


def render_gateway_custom_mounts(
    mounts: Sequence[RuntimeMount],
    *,
    claim_name: str,
    storage_root: Path | str,
    mount_type: str = "pvc",
) -> list[dict[str, object]]:
    """Translate normalized mounts into sandbox-gateway `custom_mounts` PVC descriptors."""
    if not claim_name or not claim_name.strip():
        raise ValueError("claim_name must be a non-empty string")
    if not mounts:
        raise ValueError("Gateway custom_mounts cannot be empty")
    root = Path(storage_root).expanduser().resolve()
    rendered: list[dict[str, object]] = []
    for mount in mounts:
        source = Path(mount.source).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"Mount source {source} is outside storage_root {root}")
        sub_path = source.relative_to(root).as_posix()
        if not sub_path or sub_path == ".":
            raise ValueError(
                f"Refusing to mount entire storage_root {root} directly at {mount.target}"
            )
        rendered.append(
            {
                "type": mount_type,
                "claim_name": claim_name.strip(),
                "sub_path": sub_path,
                "mount_path": mount.target,
                "read_only": bool(mount.read_only),
            }
        )
    return rendered


def render_volume_specs(mounts: Sequence[RuntimeMount]) -> list[str]:
    """Translate normalized mounts into `<host_path>:<container_path>:<ro|rw>` volume specs."""
    return [
        f"{mount.source}:{mount.target}:{'ro' if mount.read_only else 'rw'}" for mount in mounts
    ]
