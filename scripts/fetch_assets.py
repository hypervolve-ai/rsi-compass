#!/usr/bin/env python3
"""Download, SHA-256 verify, and extract RSI-Compass external task assets from Hugging Face.

Downloads pre-verified task assets for all 10 Harbor tasks (`post_training_task_{b,n}`,
`jev_rsi_task_{b,n}`, `dualbrain_harness_task_{b,n}`, `proteingym_task_{b,n}`,
`terminus2opt_task_{b,n}`) into a local mirror of `/hypervolve/share/` (auto-discovered without
manual `source`) and also writes optional per-task shell/dotenv override files.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infra.asset_paths import ASSETS_ENV_VAR, default_assets_dir  # noqa: E402

DEFAULT_MANIFEST = Path(__file__).resolve().with_name("hf_assets_manifest.json")

QWEN_BASE_REPO = "Qwen/Qwen3-1.7B-Base"
QWEN_BASE_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"

WEBARENA_PUBLIC_IMAGES: dict[str, str] = {
    "shopping": "am1n3e/webarena-verified-shopping:latest",
    "shopping_admin": "am1n3e/webarena-verified-shopping_admin:latest",
    "reddit": "am1n3e/webarena-verified-reddit:latest",
    "gitlab": "am1n3e/webarena-verified-gitlab:latest",
}

PROTEINGYM_TASKS: tuple[str, ...] = ("proteingym_task_b", "proteingym_task_n")
TERMINUS2OPT_TASKS: tuple[str, ...] = ("terminus2opt_task_b", "terminus2opt_task_n")

TASK_ALIASES: dict[str, tuple[str, ...]] = {
    "all": (
        "post_training_task_b",
        "post_training_task_n",
        "jev_rsi_task_b",
        "jev_rsi_task_n",
        "dualbrain_harness_task_b",
        "dualbrain_harness_task_n",
        "proteingym_task_b",
        "proteingym_task_n",
        "terminus2opt_task_b",
        "terminus2opt_task_n",
    ),
    "post_training": ("post_training_task_b", "post_training_task_n"),
    "ptb": ("post_training_task_b", "post_training_task_n"),
    "jev": ("jev_rsi_task_b", "jev_rsi_task_n"),
    "dualbrain": ("dualbrain_harness_task_b", "dualbrain_harness_task_n"),
    "proteingym": PROTEINGYM_TASKS,
    "pg": PROTEINGYM_TASKS,
    "terminus2opt": TERMINUS2OPT_TASKS,
    "t2opt": TERMINUS2OPT_TASKS,
}

ALL_TASKS: tuple[str, ...] = TASK_ALIASES["all"]


def bundle_parts(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ordered list of archive parts for either a single- or multi-part bundle."""
    if "parts" in bundle:
        return list(bundle["parts"])
    return [
        {
            "hf_path": bundle["hf_path"],
            "sha256": bundle["sha256"],
            "bytes": bundle["bytes"],
        }
    ]


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load and minimally validate the HF asset bundle manifest."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError(f"Unsupported asset manifest schema_version: {data.get('schema_version')}")
    bundles = data.get("bundles")
    if not isinstance(bundles, dict) or not bundles:
        raise ValueError(f"Asset manifest has no bundles: {path}")
    for bid, entry in bundles.items():
        for field in ("extract_subdir", "tasks"):
            if field not in entry:
                raise ValueError(f"Bundle {bid!r} missing required field {field!r}")
        if "parts" in entry:
            if any(field in entry for field in ("hf_path", "sha256", "bytes")):
                raise ValueError(
                    f"Bundle {bid!r} cannot combine 'parts' with top-level hf_path/sha256/bytes"
                )
            parts = entry["parts"]
            if not isinstance(parts, list) or not parts:
                raise ValueError(f"Bundle {bid!r} field 'parts' must be a non-empty list")
            for idx, part in enumerate(parts):
                for field in ("hf_path", "sha256", "bytes"):
                    if field not in part:
                        raise ValueError(
                            f"Bundle {bid!r} part {idx} missing required field {field!r}"
                        )
        else:
            for field in ("hf_path", "sha256", "bytes"):
                if field not in entry:
                    raise ValueError(f"Bundle {bid!r} missing required field {field!r}")
    return data


def resolve_requested_tasks(tokens: list[str]) -> list[str]:
    """Expand group aliases and validate explicit task names in deterministic order."""
    selected: list[str] = []
    for raw in tokens:
        for item in raw.split(","):
            name = item.strip()
            if not name:
                continue
            if name in TASK_ALIASES:
                expanded = TASK_ALIASES[name]
            elif name in ALL_TASKS:
                expanded = (name,)
            else:
                choices = ", ".join((*sorted(TASK_ALIASES), *ALL_TASKS))
                raise ValueError(f"Unknown task or group {name!r}. Valid choices: {choices}")
            for task_id in expanded:
                if task_id not in selected:
                    selected.append(task_id)
    return selected or list(ALL_TASKS)


def bundles_for_tasks(manifest: dict[str, Any], tasks: list[str]) -> list[dict[str, Any]]:
    """Select the ordered manifest bundles required by the requested tasks."""
    wanted = set(tasks)
    selected: list[dict[str, Any]] = []
    for bid, entry in manifest["bundles"].items():
        if wanted & set(entry["tasks"]):
            selected.append({"id": bid, **entry})
    return selected


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_safe_tar_members(tar: tarfile.TarFile, dest_dir: Path) -> None:
    """Reject path-traversal or absolute member names before extraction."""
    dest_resolved = dest_dir.resolve()
    for member in tar.getmembers():
        raw = member.name
        if not raw or raw in (".", "./"):
            continue
        posix = PurePosixPath(raw)
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"Unsafe tar member path: {raw!r}")
        target = (dest_resolved / raw).resolve()
        if not target.is_relative_to(dest_resolved):
            raise ValueError(f"Tar member escapes destination directory: {raw!r}")
        if member.islnk():
            link_posix = PurePosixPath(member.linkname)
            if link_posix.is_absolute() or ".." in link_posix.parts:
                raise ValueError(f"Unsafe tar hardlink target: {member.linkname!r}")


def _make_dirs_writable(path: Path) -> None:
    """Grant owner rwx on existing directories (skipping symlinks)."""
    for root, dirs, _ in os.walk(path):
        root_path = Path(root)
        os.chmod(root_path, root_path.stat().st_mode | 0o700)
        for name in dirs:
            child = root_path / name
            if not child.is_symlink():
                os.chmod(child, child.stat().st_mode | 0o700)


def _rmtree_readonly(path: Path) -> None:
    """Remove a directory tree that may contain read-only (0555) runtime directories."""
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    # Published runtime tarballs (e.g. Dualbrain CUA/research) preserve 0555 directories;
    # grant owner write/exec top-down (skipping symlinks) so rmtree succeeds on --force.
    _make_dirs_writable(path)
    shutil.rmtree(path)


def nested_bundle_subdirs(manifest: dict[str, Any], bundle: dict[str, Any]) -> tuple[str, ...]:
    """Return relative subdirs of other manifest bundles nested inside `bundle`."""
    parent = PurePosixPath(bundle["extract_subdir"])
    nested: list[str] = []
    for bid, entry in manifest["bundles"].items():
        if bid == bundle["id"]:
            continue
        child = PurePosixPath(entry["extract_subdir"])
        if child != parent and child.is_relative_to(parent):
            nested.append(child.relative_to(parent).as_posix())
    return tuple(sorted(nested))


def _ensure_ancestors_writable(path: Path, stop_at: Path) -> None:
    """Grant owner rwx on existing parent directories between `stop_at` and `path`."""
    stop = stop_at.resolve()
    ancestors: list[Path] = []
    current = path.parent
    while True:
        if current.exists() and not current.is_symlink():
            ancestors.append(current)
        if current.resolve() == stop or current == current.parent:
            break
        current = current.parent
    for directory in reversed(ancestors):
        os.chmod(directory, directory.stat().st_mode | 0o700)


def safe_extract_tar_gz(
    archive_paths: Path | Sequence[Path],
    dest_dir: Path,
    *,
    preserve_subdirs: Sequence[str] = (),
) -> None:
    """Extract one or more .tar.gz archives into a staging dir and atomically swap into dest_dir."""
    archives = [archive_paths] if isinstance(archive_paths, Path) else list(archive_paths)
    if not archives:
        raise ValueError("safe_extract_tar_gz requires at least one archive path")
    for rel in preserve_subdirs:
        posix = PurePosixPath(rel)
        if not rel or posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"Unsafe preserve_subdir path: {rel!r}")
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    for archive_path in archives:
        with tarfile.open(archive_path, mode="r:gz") as tar:
            verify_safe_tar_members(tar, dest_dir)

    staging = Path(tempfile.mkdtemp(prefix=f".extract-{dest_dir.name}-", dir=dest_dir.parent))
    moved: list[tuple[Path, Path, int | None]] = []
    try:
        use_tar = bool(shutil.which("tar"))
        for idx, archive_path in enumerate(archives):
            if idx > 0:
                # Earlier parts may extract 0555 directories; ensure owner write access before
                # overlaying subsequent parts into the same staging tree.
                _make_dirs_writable(staging)
            # Use system `tar` when available for speed and exact POSIX permission/symlink fidelity.
            if use_tar:
                subprocess.run(
                    ["tar", "-xzpf", str(archive_path), "-C", str(staging)],
                    check=True,
                )
            else:
                with tarfile.open(archive_path, mode="r:gz") as tar:
                    tar.extractall(path=staging)
        if dest_dir.exists() and preserve_subdirs:
            for rel in preserve_subdirs:
                src_child = dest_dir / rel
                if not src_child.exists() and not src_child.is_symlink():
                    continue
                _ensure_ancestors_writable(src_child, dest_dir)
                dst_child = staging / rel
                _ensure_ancestors_writable(dst_child, staging)
                dst_child.parent.mkdir(parents=True, exist_ok=True)
                if dst_child.exists() or dst_child.is_symlink():
                    _rmtree_readonly(dst_child)
                # Moving a 0555 directory to another parent updates its `..` entry, which
                # requires temporary owner write access on the directory itself.
                orig_mode: int | None = None
                if src_child.is_dir() and not src_child.is_symlink():
                    mode = stat.S_IMODE(src_child.stat().st_mode)
                    if not (mode & 0o200):
                        orig_mode = mode
                        os.chmod(src_child, mode | 0o700)
                src_child.rename(dst_child)
                if orig_mode is not None:
                    os.chmod(dst_child, orig_mode)
                moved.append((src_child, dst_child, orig_mode))
        if dest_dir.exists():
            _rmtree_readonly(dest_dir)
        staging.rename(dest_dir)
        moved.clear()
    except Exception:
        for src_child, dst_child, orig_mode in reversed(moved):
            try:
                if (dst_child.exists() or dst_child.is_symlink()) and not src_child.exists():
                    src_child.parent.mkdir(parents=True, exist_ok=True)
                    if orig_mode is not None and dst_child.is_dir() and not dst_child.is_symlink():
                        os.chmod(dst_child, orig_mode | 0o700)
                    dst_child.rename(src_child)
                    if orig_mode is not None:
                        os.chmod(src_child, orig_mode)
            except OSError:
                pass
        try:
            _rmtree_readonly(staging)
        except OSError:
            pass
        raise


def stamp_path(assets_dir: Path, bundle_id: str) -> Path:
    return assets_dir / ".stamps" / f"{bundle_id}.json"


def is_bundle_ready(assets_dir: Path, bundle: dict[str, Any]) -> bool:
    dest = assets_dir / bundle["extract_subdir"]
    stamp = stamp_path(assets_dir, bundle["id"])
    if not dest.is_dir() or not stamp.is_file():
        return False
    try:
        recorded = json.loads(stamp.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if recorded.get("extract_subdir") != bundle["extract_subdir"]:
        return False
    if "parts" in bundle:
        return recorded.get("parts") == bundle["parts"]
    return recorded.get("sha256") == bundle["sha256"] and recorded.get("bytes") == bundle["bytes"]


def download_and_extract_bundle(
    bundle: dict[str, Any],
    *,
    assets_dir: Path,
    hf_repo: str,
    hf_repo_type: str,
    hf_endpoint: str | None,
    keep_archives: bool,
    force: bool,
    preserve_subdirs: Sequence[str] = (),
) -> Path:
    """Download one or more tarballs for a bundle from Hugging Face, verify SHA-256, and extract."""
    dest = assets_dir / bundle["extract_subdir"]
    if not force and is_bundle_ready(assets_dir, bundle):
        print(f"[{bundle['id']}] Already extracted and verified at {dest}; skipping.", flush=True)
        return dest

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    archives_dir = assets_dir / ".downloads"
    archives_dir.mkdir(parents=True, exist_ok=True)
    parts = bundle_parts(bundle)
    local_files: list[Path] = []
    verified_parts: list[dict[str, Any]] = []

    for idx, part in enumerate(parts, start=1):
        part_label = f" ({idx}/{len(parts)})" if len(parts) > 1 else ""
        print(
            f"[{bundle['id']}{part_label}] Downloading {part['hf_path']} "
            f"({part['bytes'] / 1e6:.1f} MB) from {hf_repo} ...",
            flush=True,
        )
        kwargs: dict[str, Any] = {
            "repo_id": hf_repo,
            "repo_type": hf_repo_type,
            "filename": part["hf_path"],
            "local_dir": str(archives_dir),
        }
        if hf_endpoint:
            kwargs["endpoint"] = hf_endpoint
        try:
            local_file = Path(hf_hub_download(**kwargs))
        except (GatedRepoError, HfHubHTTPError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(exc, GatedRepoError) or status in (401, 403):
                base = (hf_endpoint or "https://huggingface.co").rstrip("/")
                repo_url = (
                    f"{base}/datasets/{hf_repo}"
                    if hf_repo_type == "dataset"
                    else f"{base}/{hf_repo}"
                )
                raise RuntimeError(
                    f"[{bundle['id']}] Access denied for gated Hugging Face repo '{hf_repo}'. "
                    f"Accept the dataset terms at {repo_url} and authenticate via "
                    "`hf auth login` or by setting HF_TOKEN."
                ) from exc
            raise

        actual_size = local_file.stat().st_size
        if actual_size != part["bytes"]:
            raise ValueError(
                f"[{bundle['id']}] Size mismatch for {local_file}: "
                f"expected {part['bytes']}, got {actual_size}"
            )
        actual_sha = sha256_file(local_file)
        if actual_sha != part["sha256"]:
            raise ValueError(
                f"[{bundle['id']}] SHA-256 mismatch for {local_file}: "
                f"expected {part['sha256']}, got {actual_sha}"
            )
        local_files.append(local_file)
        verified_parts.append(
            {"hf_path": part["hf_path"], "sha256": actual_sha, "bytes": actual_size}
        )

    print(f"[{bundle['id']}] SHA-256 verified. Extracting to {dest} ...", flush=True)
    safe_extract_tar_gz(local_files, dest, preserve_subdirs=preserve_subdirs)
    stamp = stamp_path(assets_dir, bundle["id"])
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp_payload: dict[str, Any] = {
        "id": bundle["id"],
        "hf_repo": hf_repo,
        "extract_subdir": bundle["extract_subdir"],
    }
    if "parts" in bundle:
        stamp_payload["parts"] = verified_parts
        stamp_payload["bytes"] = sum(p["bytes"] for p in verified_parts)
    else:
        stamp_payload["hf_path"] = verified_parts[0]["hf_path"]
        stamp_payload["sha256"] = verified_parts[0]["sha256"]
        stamp_payload["bytes"] = verified_parts[0]["bytes"]
    stamp.write_text(json.dumps(stamp_payload, indent=2) + "\n", encoding="utf-8")
    if not keep_archives:
        for local_file in local_files:
            if local_file.exists():
                local_file.unlink()
    print(f"[{bundle['id']}] Ready at {dest}", flush=True)
    return dest


def verify_qwen_model(model_dir: Path, repo_root: Path = ROOT) -> bool:
    """Verify Qwen3-1.7B-Base files against PTB shared_assets.json SHA-256 locks."""
    shared = json.loads(
        (repo_root / "tasks/post_training_task_n/environment/shared_assets.json").read_text(
            encoding="utf-8"
        )
    )
    expected: dict[str, str] = shared["model_sha256"]
    for rel, want in expected.items():
        path = model_dir / rel
        if not path.is_file() or sha256_file(path) != want:
            return False
    return True


def fetch_qwen_base_model(
    assets_dir: Path, *, hf_endpoint: str | None, force: bool, repo_root: Path = ROOT
) -> Path:
    """Download pinned Qwen/Qwen3-1.7B-Base directly from official Hugging Face Hub."""
    model_dir = assets_dir / "data-refactor" / "models" / "Qwen3-1.7B-Base"
    if not force and verify_qwen_model(model_dir, repo_root=repo_root):
        print(f"[qwen3_1p7b_base] Verified at {model_dir}; skipping.", flush=True)
        return model_dir

    from huggingface_hub import snapshot_download

    model_dir.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[qwen3_1p7b_base] Downloading {QWEN_BASE_REPO}@{QWEN_BASE_REVISION[:12]} -> {model_dir} ...",
        flush=True,
    )
    kwargs: dict[str, Any] = {
        "repo_id": QWEN_BASE_REPO,
        "revision": QWEN_BASE_REVISION,
        "local_dir": str(model_dir),
    }
    if hf_endpoint:
        kwargs["endpoint"] = hf_endpoint
    snapshot_download(**kwargs)
    if not verify_qwen_model(model_dir, repo_root=repo_root):
        raise RuntimeError(
            f"[qwen3_1p7b_base] Downloaded files in {model_dir} do not match "
            "tasks/post_training_task_n/environment/shared_assets.json"
        )
    print(f"[qwen3_1p7b_base] Verified at {model_dir}", flush=True)
    return model_dir


def pull_webarena_images(repo_root: Path = ROOT) -> None:
    """Pull the 4 public WebArena-Verified Docker Hub images and verify locked image IDs."""
    catalog = json.loads(
        (repo_root / "tasks/dualbrain_harness_task_n/environment/site-images.json").read_text(
            encoding="utf-8"
        )
    )
    if not shutil.which("docker"):
        raise RuntimeError("docker CLI not found; required to pull WebArena site images")
    for site_name, spec in catalog["sites"].items():
        want_id = spec["image_id"]
        probe = subprocess.run(
            ["docker", "image", "inspect", want_id], capture_output=True, text=True
        )
        if probe.returncode == 0:
            print(f"[webarena:{site_name}] Already loaded ({want_id[:19]}...)", flush=True)
            continue
        image_ref = WEBARENA_PUBLIC_IMAGES[site_name]
        print(f"[webarena:{site_name}] Pulling {image_ref} ...", flush=True)
        subprocess.run(["docker", "pull", image_ref], check=True)
        check = subprocess.run(
            ["docker", "image", "inspect", want_id], capture_output=True, text=True
        )
        if check.returncode != 0:
            raise RuntimeError(
                f"[webarena:{site_name}] Pulled {image_ref}, but expected image_id {want_id} "
                "was not found in local Docker daemon."
            )
        print(f"[webarena:{site_name}] Verified {want_id[:19]}...", flush=True)


LEGACY_SHARED_TREE_ENV_VARS = frozenset({"PTB_TASK_TREE", "JEV_TASK_TREE"})


def task_env_map(assets_dir: Path) -> dict[str, dict[str, str]]:
    """Build exact host environment variables required by each of the 10 Harbor tasks."""
    root = assets_dir.resolve()
    ptb_shared = {
        "PTB_EVAL_TOOLS": str(root / "tasks/_eval_tools"),
        "PTB_SHARED_MODELS": str(root / "data-refactor/models"),
        "PTB_SHARED_DATASETS": str(root / "data-refactor/hf/datasets"),
    }
    jev_shared = {
        "JEV_TRAIN_ENV": str(root / "env/valen-train-torch210"),
    }
    proteingym_root = root / "tasks/proteingym"
    proteingym_shared = {
        "PROTEINGYM_SHARED_MODELS": str(proteingym_root / "models"),
    }
    terminus2opt_root = root / "tasks/Terminus2OPT"
    research_tree = root / "tasks/task_dualbrain_harness_research"
    web_tree = root / "tasks/task_dualbrain_harness_web"
    ptb_b_tree = str(root / "tasks/posttrainbench/gsm8k/Qwen__Qwen3-1.7B-Base")
    ptb_n_tree = str(root / "tasks/posttrainbench/math500/Qwen__Qwen3-1.7B-Base")
    jev_b_tree = str(root / "tasks/valen_0p8b_training_recipe_1111_v2")
    jev_n_tree = str(root / "tasks/valen_0p8b_v15_training_recipe")
    return {
        "post_training_task_b": {
            "PTB_TASK_B_TREE": ptb_b_tree,
            "PTB_TASK_TREE": ptb_b_tree,
            **ptb_shared,
        },
        "post_training_task_n": {
            "PTB_TASK_N_TREE": ptb_n_tree,
            "PTB_TASK_TREE": ptb_n_tree,
            **ptb_shared,
        },
        "jev_rsi_task_b": {
            "JEV_TASK_B_TREE": jev_b_tree,
            "JEV_TASK_TREE": jev_b_tree,
            **jev_shared,
        },
        "jev_rsi_task_n": {
            "JEV_TASK_N_TREE": jev_n_tree,
            "JEV_TASK_TREE": jev_n_tree,
            **jev_shared,
        },
        "dualbrain_harness_task_b": {
            "RESEARCH_TASK_TREE": str(research_tree),
            "RESEARCH_SCORER_ROOT": str(research_tree / "evaluate"),
            "RESEARCH_RUNTIME": str(research_tree / "assets/infer/envs"),
        },
        "dualbrain_harness_task_n": {
            "CUA_TASK_TREE": str(web_tree),
            "CUA_RUNTIME": str(web_tree / "assets/infer/envs"),
            "CUA_DOCKER_IMAGES": str(web_tree / "assets/infer/webarena-verified/images"),
        },
        "proteingym_task_b": {
            "PROTEINGYM_TASK_B_TREE": str(proteingym_root / "set1"),
            **proteingym_shared,
        },
        "proteingym_task_n": {
            "PROTEINGYM_TASK_N_TREE": str(proteingym_root / "set2"),
            **proteingym_shared,
        },
        "terminus2opt_task_b": {
            "TERMINUS2OPT_TASK_B_ASSETS": str(terminus2opt_root / "bmb_b1_fast40"),
        },
        "terminus2opt_task_n": {
            "TERMINUS2OPT_TASK_N_ASSETS": str(terminus2opt_root / "biomnibench_da_n1"),
        },
    }


def combined_env_map(assets_dir: Path, tasks: list[str]) -> dict[str, str]:
    """Build collision-free env vars for running multi-task campaigns or full validation."""
    mapping = task_env_map(assets_dir)
    merged: dict[str, str] = {}
    for task_id in tasks:
        for key, value in mapping.get(task_id, {}).items():
            if key in LEGACY_SHARED_TREE_ENV_VARS:
                continue
            merged[key] = value
    return merged


def write_env_files(assets_dir: Path, tasks: list[str]) -> list[Path]:
    """Write per-task and combined `.env`/`.sh` files under `<assets_dir>/env/`."""
    env_dir = assets_dir / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    mapping = task_env_map(assets_dir)
    written: list[Path] = []
    selected = [task_id for task_id in tasks if task_id in mapping]
    for task_id in selected:
        vars_dict = mapping[task_id]
        dotenv_path = env_dir / f"{task_id}.env"
        sh_path = env_dir / f"{task_id}.sh"
        header = f"# Generated by scripts/fetch_assets.py for {task_id}\n"
        dotenv_lines = [header, *(f"{k}={v}\n" for k, v in vars_dict.items())]
        sh_lines = [header, *(f'export {k}="{v}"\n' for k, v in vars_dict.items())]
        dotenv_path.write_text("".join(dotenv_lines), encoding="utf-8")
        sh_path.write_text("".join(sh_lines), encoding="utf-8")
        written.extend([dotenv_path, sh_path])
    if len(selected) > 1:
        merged = combined_env_map(assets_dir, selected)
        all_dotenv = env_dir / "all.env"
        all_sh = env_dir / "all.sh"
        header = "# Generated by scripts/fetch_assets.py (collision-free multi-task env)\n"
        all_dotenv.write_text(
            "".join([header, *(f"{k}={v}\n" for k, v in merged.items())]),
            encoding="utf-8",
        )
        all_sh.write_text(
            "".join([header, *(f'export {k}="{v}"\n' for k, v in merged.items())]),
            encoding="utf-8",
        )
        written.extend([all_dotenv, all_sh])
    return written


def verify_external_tasks(assets_dir: Path, tasks: list[str], repo_root: Path = ROOT) -> None:
    """Validate extracted task assets via `infra/validate_tasks.py --external`."""
    mapping = task_env_map(assets_dir)
    validator = repo_root / "infra/validate_tasks.py"
    for task_id in tasks:
        env = {**os.environ, **mapping[task_id]}
        task_path = repo_root / "tasks" / task_id
        print(f"[verify] Checking {task_id} against extracted assets ...", flush=True)
        subprocess.run(
            [sys.executable, str(validator), "--external", str(task_path)],
            check=True,
            env=env,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help=(
            "Tasks or families to fetch: all, post_training, jev, dualbrain, proteingym, "
            "terminus2opt, or exact task names."
        ),
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=default_assets_dir(),
        help="Host destination directory (default: $HYPERVOLVE_ASSETS or ~/.cache/rsi-compass/assets).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to hf_assets_manifest.json.",
    )
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="Override HF dataset repo ID (defaults to manifest hf_repo_id).",
    )
    parser.add_argument(
        "--hf-endpoint",
        default=None,
        help="Optional Hugging Face Hub endpoint URL (e.g. https://huggingface.co).",
    )
    parser.add_argument(
        "--skip-qwen-model",
        action="store_true",
        help="Skip downloading official Qwen/Qwen3-1.7B-Base for Post-training tasks.",
    )
    parser.add_argument(
        "--skip-webarena-images",
        action="store_true",
        help="Skip pulling the 4 public WebArena-Verified Docker Hub images for Dualbrain Task N.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep downloaded .tar.gz archives under <assets_dir>/.downloads after extraction.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if matching stamps already exist.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="After extraction, run infra/validate_tasks.py --external on each selected task.",
    )
    parser.add_argument(
        "--print-env-only",
        action="store_true",
        help="Only write and print per-task env files without downloading anything.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    tasks = resolve_requested_tasks(args.tasks)
    assets_dir = args.assets_dir.expanduser().resolve()
    hf_repo = args.hf_repo or manifest["hf_repo_id"]
    hf_repo_type = manifest.get("hf_repo_type", "dataset")

    if not args.print_env_only:
        bundles = bundles_for_tasks(manifest, tasks)
        for bundle in bundles:
            download_and_extract_bundle(
                bundle,
                assets_dir=assets_dir,
                hf_repo=hf_repo,
                hf_repo_type=hf_repo_type,
                hf_endpoint=args.hf_endpoint,
                keep_archives=args.keep_archives,
                force=args.force,
                preserve_subdirs=nested_bundle_subdirs(manifest, bundle),
            )

        if (
            {"post_training_task_b", "post_training_task_n"} & set(tasks)
        ) and not args.skip_qwen_model:
            fetch_qwen_base_model(assets_dir, hf_endpoint=args.hf_endpoint, force=args.force)

        if "dualbrain_harness_task_n" in tasks:
            images_dir = (
                assets_dir
                / "tasks/task_dualbrain_harness_web/assets/infer/webarena-verified/images"
            )
            images_dir.mkdir(parents=True, exist_ok=True)
            if not args.skip_webarena_images:
                pull_webarena_images()

    written = write_env_files(assets_dir, tasks)
    if args.verify:
        verify_external_tasks(assets_dir, tasks)

    first = tasks[0]
    if args.print_env_only:
        print("\nAsset environment files generated (advanced per-path overrides):")
        for path in written:
            if path.suffix == ".sh":
                print(f"  source {path}")
    elif assets_dir == default_assets_dir():
        print(
            f"\nAssets ready at {assets_dir} "
            "(auto-discovered by all 10 tasks; no `source` required)."
        )
    else:
        print(f"\nAssets ready at {assets_dir}.")
        print(
            "Point all 10 tasks to this directory with a single variable:\n"
            f'  export {ASSETS_ENV_VAR}="{assets_dir}"'
        )
    print("\nExample usage:")
    if not args.print_env_only and assets_dir != default_assets_dir():
        print(f'  export {ASSETS_ENV_VAR}="{assets_dir}"')
    print(f"  uv run python tasks/{first}/run.py --help")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
