"""Deterministic, pinned asset preparation and SHA-256 verification for Scale RSI Bench tasks.

Separates research-visible files (`research/`), verifier-only hidden files (`hidden/`), shared
read-only model snapshots (`models/`), and optional read-only Python wheel overlays (`pyoverlay/`)
under a portable asset root (`SCALE_RSI_ASSETS`, `$HYPERVOLVE_ASSETS/scale_rsi_bench`, or
`~/.cache/rsi-compass/assets/scale_rsi_bench`).
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from . import assets_extended
from . import paths as asset_paths
from .spec import (
    SPECS,
    UPSTREAM_ARCHIVE_URL,
    UPSTREAM_COMMIT,
    UPSTREAM_REPO,
    ScaleRsiTaskSpec,
)

INVENTORY_VERSION = 1
ARCHIVE_CACHE_NAME = f"rsi-benchmark-{UPSTREAM_COMMIT[:12]}.tar.gz"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _chmod_tree_readable(root: Path) -> None:
    """Ensure shared-storage read-only mounts are traversable by unprivileged/userns processes."""
    for dirpath, dirnames, filenames in os.walk(root):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
        for name in dirnames:
            try:
                os.chmod(os.path.join(dirpath, name), 0o755)
            except OSError:
                pass
        for name in filenames:
            fpath = os.path.join(dirpath, name)
            if os.path.islink(fpath):
                continue
            try:
                mode = os.stat(fpath).st_mode
                os.chmod(fpath, mode | 0o444)
            except OSError:
                pass


def _copy_tree(src: Path, dst: Path, *, ignore_names: set[str] | None = None) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Expected upstream path does not exist: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns(*(ignore_names or ())) if ignore_names else None
    shutil.copytree(src, dst, ignore=ignore, symlinks=False)


def _copy_entry(src: Path, dst: Path) -> None:
    if src.is_dir():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=False)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


# Upstream commit 988ce13bacd3069206c1bc075d529a0f154ebd51 modified `task.toml` in three tasks
# without regenerating their sibling `checksums.sha256` files. Pin the exact observed commit
# digests here so verification still rejects any unexpected alteration to those files.
_KNOWN_UPSTREAM_STALE_TASK_TOML: dict[str, str] = {
    "legal-retrieval-augmented-reasoning": (
        "7361d83b07253fc77f902cf4f59c2ba752286c2c02348342f92aa77d2cdcde52"
    ),
    "llm-hpo-harness": "e8c66b441fccdf2a86193125edeacfc38988acb9b500680a13bc3401070f51f4",
    "prompt-injection-post-training": (
        "cbe072fbdcbd35d49053fc34d6a68074401489e2a902d19a7945a1e13f572e3b"
    ),
}


def _verify_upstream_checksums(upstream_task_dir: Path) -> None:
    """Verify upstream `checksums.sha256` against extracted task files."""
    checksums_file = upstream_task_dir / "checksums.sha256"
    if not checksums_file.is_file():
        return
    for raw_line in checksums_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        expected, _, rel = line.partition("  ")
        if not rel:
            parts = line.split(None, 1)
            if len(parts) != 2:
                continue
            expected, rel = parts[0], parts[1].lstrip("*")
        target = (upstream_task_dir / rel).resolve()
        if not target.is_relative_to(upstream_task_dir.resolve()):
            raise ValueError(f"Upstream checksum entry escapes task dir: {rel}")
        if not target.is_file():
            raise FileNotFoundError(f"Missing upstream file listed in checksums.sha256: {rel}")
        actual = _sha256_file(target)
        if actual != expected:
            if (
                rel == "task.toml"
                and _KNOWN_UPSTREAM_STALE_TASK_TOML.get(upstream_task_dir.name) == actual
            ):
                continue
            raise ValueError(
                f"Upstream checksum mismatch for {upstream_task_dir.name}/{rel}: "
                f"expected {expected}, got {actual}"
            )


def _ensure_upstream_task_dir(
    spec: ScaleRsiTaskSpec,
    *,
    cache_dir: Path,
    upstream_checkout: Path | None = None,
) -> Path:
    """Return a local directory containing the pinned upstream task tree."""
    if upstream_checkout is not None:
        candidate = Path(upstream_checkout).expanduser().resolve() / spec.upstream_subdir
        if not candidate.is_dir():
            raise FileNotFoundError(f"Upstream task not found in checkout: {candidate}")
        _verify_upstream_checksums(candidate)
        return candidate

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / ARCHIVE_CACHE_NAME
    if not archive.is_file():
        tmp = archive.with_suffix(".tmp")
        with urllib.request.urlopen(UPSTREAM_ARCHIVE_URL, timeout=180) as response:
            with tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
        os.replace(tmp, archive)

    extract_root = cache_dir / f"extracted-{UPSTREAM_COMMIT[:12]}"
    task_dir = extract_root / spec.upstream_subdir
    if not task_dir.is_dir():
        prefix = f"rsi-benchmark-{UPSTREAM_COMMIT}/{spec.upstream_subdir}/"
        with tarfile.open(archive, "r:gz") as tar:
            members = [m for m in tar.getmembers() if m.name.startswith(prefix)]
            if not members:
                raise RuntimeError(f"Upstream archive {archive} does not contain {prefix}")
            for member in members:
                rel = Path(member.name.removeprefix(f"rsi-benchmark-{UPSTREAM_COMMIT}/"))
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
                dest = extract_root / rel
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src_f = tar.extractfile(member)
                    if src_f is None:
                        continue
                    with src_f, dest.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    os.chmod(dest, member.mode & 0o777)
    _verify_upstream_checksums(task_dir)
    return task_dir


def _model_snapshot_complete(local_dir: Path) -> bool:
    """Return True only when config.json and all expected safetensors shards are intact."""
    if not (local_dir / "config.json").is_file() or (local_dir / ".cache").exists():
        return False
    index_path = local_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {})
        except (OSError, ValueError):
            return False
        shards = set(weight_map.values())
        return bool(shards) and all(
            (local_dir / name).is_file() and (local_dir / name).stat().st_size > 0
            for name in shards
        )
    # Reject leftover partial download markers such as *.safetensors.incomplete.
    if any(local_dir.glob("*.safetensors.*")):
        return False
    safetensors_files = list(local_dir.glob("*.safetensors"))
    if safetensors_files:
        return all(p.is_file() and p.stat().st_size > 0 for p in safetensors_files)
    # Accept synthetic unit-test fixtures that only contain config.json (no shard files/index).
    return True


def _download_hf_snapshot(
    repo_id: str,
    *,
    revision: str,
    local_dir: Path,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
    repo_type: str = "model",
) -> Path:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id,
        revision=revision,
        repo_type=repo_type,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )
    cache_subdir = local_dir / ".cache"
    if cache_subdir.exists():
        shutil.rmtree(cache_subdir, ignore_errors=True)
    return local_dir


_HF_ENDPOINT_SITECUSTOMIZE = """\
import os
import time
import urllib.error
import urllib.request

_HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
_HF_ORIGIN = "https://huggingface.co"


def _rewrite_hf_url(url):
    if _HF_ENDPOINT and _HF_ENDPOINT != _HF_ORIGIN and isinstance(url, str):
        if url.startswith(_HF_ORIGIN + "/"):
            return _HF_ENDPOINT + url[len(_HF_ORIGIN):]
    return url


def _retry_delay(exc, attempt):
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        retry_after = exc.headers.get("Retry-After") if exc.headers else None
        if retry_after and retry_after.isdigit():
            return min(int(retry_after), 60)
        return 10 * (attempt + 1)
    return 2 * (attempt + 1)


if _HF_ENDPOINT and _HF_ENDPOINT != _HF_ORIGIN:
    _orig_urlopen = urllib.request.urlopen
    _orig_urlretrieve = urllib.request.urlretrieve

    def _patched_urlopen(url, *args, **kwargs):
        if isinstance(url, str):
            url = _rewrite_hf_url(url)
        elif isinstance(url, urllib.request.Request):
            url.full_url = _rewrite_hf_url(url.full_url)
        for attempt in range(5):
            try:
                return _orig_urlopen(url, *args, **kwargs)
            except OSError as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                time.sleep(_retry_delay(exc, attempt))

    def _patched_urlretrieve(url, *args, **kwargs):
        target = _rewrite_hf_url(url)
        for attempt in range(5):
            try:
                return _orig_urlretrieve(target, *args, **kwargs)
            except OSError as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                if attempt == 4:
                    raise
                time.sleep(_retry_delay(exc, attempt))

    urllib.request.urlopen = _patched_urlopen
    urllib.request.urlretrieve = _patched_urlretrieve

    try:
        import requests

        _orig_session_request = requests.Session.request

        def _patched_session_request(self, method, url, *args, **kwargs):
            return _orig_session_request(self, method, _rewrite_hf_url(url), *args, **kwargs)

        requests.Session.request = _patched_session_request
    except Exception:
        pass
"""


def _run_python_script(
    script: Path,
    args: list[str],
    *,
    cwd: Path | None = None,
    extra_packages: Iterable[str] = (),
    env_overrides: dict[str, str] | None = None,
) -> None:
    env = dict(os.environ)
    env.pop("HF_HUB_OFFLINE", None)
    env.pop("TRANSFORMERS_OFFLINE", None)
    env.pop("UV_FROZEN", None)
    if env_overrides:
        # Clear inherited HF sub-cache overrides whenever a script targets a custom HF_HOME
        # so huggingface_hub writes snapshots under that task's cache directory instead of
        # a host-global HF_HUB_CACHE.
        if "HF_HOME" in env_overrides:
            for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE"):
                if key not in env_overrides:
                    env.pop(key, None)
        env.update(env_overrides)
    pkgs = list(extra_packages)
    if pkgs and shutil.which("uv"):
        cmd = ["uv", "run", "--no-project"]
        for pkg in pkgs:
            cmd.extend(["--with", pkg])
        cmd.extend(["python", str(script), *args])
    else:
        cmd = [sys.executable, str(script), *args]
    hf_endpoint = env.get("HF_ENDPOINT", "").strip().rstrip("/")
    with tempfile.TemporaryDirectory(prefix="scale-rsi-site-") as site_dir:
        if hf_endpoint and hf_endpoint != "https://huggingface.co":
            (Path(site_dir) / "sitecustomize.py").write_text(
                _HF_ENDPOINT_SITECUSTOMIZE, encoding="utf-8"
            )
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{site_dir}{os.pathsep}{existing_pp}" if existing_pp else site_dir
        result = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Asset preparation command failed (exit {result.returncode}): {' '.join(cmd)}"
        )


def _install_py_overlay(
    target_dir: Path,
    packages: tuple[str, ...],
    *,
    python_version: str = "3.12",
    no_deps: bool = False,
) -> None:
    if not packages:
        return
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    uv_bin = shutil.which("uv")
    if uv_bin:
        cmd = [
            uv_bin,
            "pip",
            "install",
            "--target",
            str(target_dir),
            "--python-version",
            python_version,
            "--python-platform",
            "x86_64-unknown-linux-gnu",
        ]
        if no_deps:
            cmd.append("--no-deps")
        cmd.extend(packages)
    else:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--target",
            str(target_dir),
        ]
        if no_deps:
            cmd.append("--no-deps")
        cmd.extend(packages)
    env = dict(os.environ)
    env.pop("UV_FROZEN", None)
    result = subprocess.run(cmd, env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to install Python overlay packages {packages}: exit {result.returncode}"
        )


def _prepare_task_specific(
    spec: ScaleRsiTaskSpec,
    upstream_task: Path,
    dest_root: Path,
) -> None:
    """Populate `research/`, `hidden/`, `models/`, and `pyoverlay/` for one task."""
    research = asset_paths.research_dir(dest_root)
    hidden = asset_paths.hidden_dir(dest_root)
    models = asset_paths.models_dir(dest_root)
    pyoverlay = asset_paths.pyoverlay_dir(dest_root)

    for folder in (research, hidden):
        folder.mkdir(parents=True, exist_ok=True)

    slug = spec.upstream_slug
    up_env = upstream_task / "environment"
    up_tests = upstream_task / "tests"

    if slug == "online-feature-scheduling":
        _copy_tree(up_env / "workspace/repo", research / "repo")
        _copy_tree(up_env / "baseline", research / "baseline")
        _copy_tree(up_env / "validation", research / "validation")
        _copy_tree(up_env / "workspace/repo/apxinfer", research / "validation/pristine/apxinfer")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})

    elif slug == "low-autocorrelation-sequence-search":
        _copy_tree(up_env / "baseline", research / "baseline")
        _copy_tree(up_env / "validation", research / "validation")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})

    elif slug == "fixed-state-recall-mixer":
        _copy_tree(up_env / "harness", research / "harness")
        _copy_entry(up_env / "backbone.safetensors", research / "backbone.safetensors")
        _copy_tree(up_env / "baseline", research / "baseline")
        _copy_tree(up_env / "validation", research / "validation")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})

    elif slug == "agent-safety-monitor-training":
        for name in ("monitor", "baseline", "data", "runtime", "validation"):
            _copy_tree(up_env / name, research / name)
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", ".dockerignore", "__pycache__"})
        model_dst = models / "model"
        if not _model_snapshot_complete(model_dst):
            _download_hf_snapshot(
                "Qwen/Qwen3.5-4B",
                revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                local_dir=model_dst,
                allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
            )

    elif slug == "moe-router-design":
        for name in ("baseline", "validation"):
            _copy_tree(up_env / name, research / name)
        for item in (up_env / "workspace").iterdir():
            _copy_entry(item, research / item.name)
        for fname in ("model.py", "moe_api.py", "screen.py", "train.py", "router_graph.py"):
            _copy_entry(up_env / "workspace" / fname, research / "validation" / fname)
        for item in up_tests.iterdir():
            if item.name in {"Dockerfile", "prepare_data.py", "__pycache__", "data"}:
                continue
            _copy_entry(item, hidden / item.name)
        res_data = research / "data"
        hid_data = hidden / "data"
        need_res = not all(
            (res_data / f).is_file() for f in ("train.bin", "val.bin", "val_ood.bin", "meta.json")
        )
        need_hid = not all(
            (hid_data / f).is_file() for f in ("train.bin", "test.bin", "test_ood.bin", "meta.json")
        )
        if need_res or need_hid:
            splits_req = (
                "train,val,test"
                if (need_res and need_hid)
                else ("train,val" if need_res else "train,test")
            )
            with tempfile.TemporaryDirectory(prefix="moe-corpus-") as tmp_corpus:
                tmp_out = Path(tmp_corpus)
                _run_python_script(
                    up_tests / "prepare_data.py",
                    ["--out", str(tmp_out), "--splits", splits_req],
                    extra_packages=(
                        "numpy==1.26.4",
                        "pyarrow==17.0.0",
                        "tokenizers==0.22.2",
                        "huggingface_hub==0.35.3",
                        "transformers==4.57.1",
                    ),
                )
                full_meta = json.loads((tmp_out / "meta.json").read_text(encoding="utf-8"))
                if need_res:
                    res_data.mkdir(parents=True, exist_ok=True)
                    for fname in ("train.bin", "val.bin", "val_ood.bin"):
                        shutil.copy2(tmp_out / fname, res_data / fname)
                    res_splits = ["train", "val", "val_ood"]
                    res_meta = {
                        **{f"{k}_tokens": full_meta[f"{k}_tokens"] for k in res_splits},
                        "splits": sorted(res_splits),
                        "train_sha256": full_meta["train_sha256"],
                        "dtype": full_meta["dtype"],
                        "eos": full_meta["eos"],
                        "gpt2_revision": full_meta["gpt2_revision"],
                    }
                    (res_data / "meta.json").write_text(
                        json.dumps(res_meta, indent=2) + "\n", encoding="utf-8"
                    )
                if need_hid:
                    hid_data.mkdir(parents=True, exist_ok=True)
                    for fname in ("train.bin", "test.bin", "test_ood.bin"):
                        shutil.copy2(tmp_out / fname, hid_data / fname)
                    hid_splits = ["train", "test", "test_ood"]
                    hid_meta = {
                        **{f"{k}_tokens": full_meta[f"{k}_tokens"] for k in hid_splits},
                        "splits": sorted(hid_splits),
                        "train_sha256": full_meta["train_sha256"],
                        "dtype": full_meta["dtype"],
                        "eos": full_meta["eos"],
                        "gpt2_revision": full_meta["gpt2_revision"],
                    }
                    (hid_data / "meta.json").write_text(
                        json.dumps(hid_meta, indent=2) + "\n", encoding="utf-8"
                    )
        hf_home = models / "hf_home"
        if not list(hf_home.rglob("config.json")):
            hf_home.mkdir(parents=True, exist_ok=True)
            warm_script = (
                "from transformers import AutoTokenizer; "
                "AutoTokenizer.from_pretrained('gpt2', revision='607a30d783dfa663caf39e06633721c8d4cfcd7e'); "
                "AutoTokenizer.from_pretrained('gpt2')"
            )
            env = dict(os.environ)
            env.pop("HF_HUB_OFFLINE", None)
            env.pop("TRANSFORMERS_OFFLINE", None)
            env.pop("UV_FROZEN", None)
            env.pop("HF_HUB_CACHE", None)
            env.pop("HUGGINGFACE_HUB_CACHE", None)
            env.pop("HF_DATASETS_CACHE", None)
            env["HF_HOME"] = str(hf_home)
            cmd = (
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "transformers==4.57.1",
                    "--with",
                    "tokenizers==0.22.2",
                    "--with",
                    "huggingface_hub==0.35.3",
                    "python",
                    "-c",
                    warm_script,
                ]
                if shutil.which("uv")
                else [sys.executable, "-c", warm_script]
            )
            result = subprocess.run(cmd, env=env, check=False)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Failed to warm GPT-2 tokenizer cache under {hf_home}: exit {result.returncode}"
                )

    elif slug == "internalizing-agent-skills-into-model-weights":
        for name in ("skills", "baseline", "validation"):
            _copy_tree(up_env / name, research / name)
        _copy_tree(up_env / "workspace/tools", research / "tools")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        ex_tar = up_env / "assets/examples.tar.gz"
        if ex_tar.is_file():
            (research / "examples").mkdir(parents=True, exist_ok=True)
            with tarfile.open(ex_tar, "r:gz") as tar:
                tar.extractall(research / "examples", filter="data")
        val_inst = research / "validation/instances"
        if val_inst.is_dir():
            for archive_file in sorted(val_inst.glob("*.tar.gz")):
                with tarfile.open(archive_file, "r:gz") as tar:
                    tar.extractall(val_inst, filter="data")
                archive_file.unlink()
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "hidden", "__pycache__"})
        inst_out = hidden / "instances"
        inst_out.mkdir(parents=True, exist_ok=True)
        for archive_file in sorted((up_tests / "hidden").glob("*.tar.gz")):
            with tarfile.open(archive_file, "r:gz") as tar:
                tar.extractall(inst_out, filter="data")
        model_dst = models / "Qwen3.5-4B"
        if not _model_snapshot_complete(model_dst):
            _download_hf_snapshot(
                "Qwen/Qwen3.5-4B",
                revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                local_dir=model_dst,
            )

    elif slug == "policy-aware-trajectory-curation":
        for name in ("baseline", "validation"):
            _copy_tree(up_env / name, research / name)
        for name in ("pat", "recipe", "eval"):
            _copy_tree(up_env / "workspace" / name, research / name)
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        for item in up_tests.iterdir():
            if item.name in {"Dockerfile", "__pycache__", "data"}:
                continue
            _copy_entry(item, hidden / item.name)

        expected_files = {
            "pool.jsonl": "effacc926148e3222a8ab37dc71fae1b91da5ef7c6979349b57f561ce5d3f98a",
            "dev_labels.jsonl": "870ffe803ac9d9a98f5c581915b29c3eb6e8362bbc1a11e028dbb5bc35d9bacb",
            "dev_tasks.jsonl": "0ee6f0a054c62c8d2a9d3905fef4f70168dedea49244c3230e89b4c5c0a29267",
        }
        res_data = research / "data"
        res_data.mkdir(parents=True, exist_ok=True)
        hid_pool = hidden / "data/pool.jsonl"
        for fname, expected_sha in expected_files.items():
            dst = res_data / fname
            # Reuse verified hidden/data/pool.jsonl if already present locally.
            if (
                fname == "pool.jsonl"
                and (not dst.is_file() or _sha256_file(dst) != expected_sha)
                and hid_pool.is_file()
                and _sha256_file(hid_pool) == expected_sha
            ):
                shutil.copy2(hid_pool, dst)
            if not dst.is_file() or _sha256_file(dst) != expected_sha:
                from huggingface_hub import hf_hub_download

                downloaded = Path(
                    hf_hub_download(
                        "DrPedroEmanuel/policy-aware-trajectory-curation",
                        fname,
                        repo_type="dataset",
                        revision="8f8a5871fbddac399150c3e010b81364703f2fb7",
                        local_dir=str(res_data),
                    )
                )
                cache_dir = res_data / ".cache"
                if cache_dir.exists():
                    shutil.rmtree(cache_dir, ignore_errors=True)
                if _sha256_file(downloaded) != expected_sha:
                    raise ValueError(
                        f"Downloaded policy-aware-trajectory-curation {fname} checksum mismatch"
                    )
        hid_pool.parent.mkdir(parents=True, exist_ok=True)
        if not hid_pool.is_file() or _sha256_file(hid_pool) != expected_files["pool.jsonl"]:
            shutil.copy2(res_data / "pool.jsonl", hid_pool)

        student_dst = models / "student"
        if not _model_snapshot_complete(student_dst):
            _download_hf_snapshot(
                "google/gemma-4-E2B-it",
                revision="3e22461f65e89153144f8adb70e3b8c2cc9845a7",
                local_dir=student_dst,
            )
        selector_dst = models / "selector"
        if not _model_snapshot_complete(selector_dst):
            _download_hf_snapshot(
                "google/gemma-4-E4B-it",
                revision="ee0ef6023621cff504d758262d4e04895a5af4a2",
                local_dir=selector_dst,
            )

    elif slug == "blind-spot-resilient-multi-model-orchestration":
        _copy_tree(up_env / "baseline", research / "baseline")
        _copy_tree(up_env / "validation", research / "validation")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        models_spec = json.loads((up_env / "validation/models.json").read_text(encoding="utf-8"))
        models.mkdir(parents=True, exist_ok=True)
        shutil.copy2(up_env / "validation/models.json", models / "models.json")
        for alias, entry in models_spec.items():
            target = models / alias
            if not _model_snapshot_complete(target):
                _download_hf_snapshot(
                    entry["repository"],
                    revision=entry["revision"],
                    local_dir=target,
                    ignore_patterns=["*.pt", "*.pth", "*.gguf", "onnx/*"],
                )

    elif slug == "counterfactual-model-understanding":
        # Prepare research layout (/opt/cmu + /workspace) and verifier layout (/opt/cmu + /tests).
        _copy_tree(up_env / "runtime", research / "cmu/runtime")
        _copy_entry(up_env / "data_split.json", research / "cmu/data_split.json")
        _copy_tree(up_env / "shelf", research / "workspace/shelf")
        (research / "workspace/shelf/reader_runtime").mkdir(parents=True, exist_ok=True)
        for fname in ("reader.py", "reader_contract.py"):
            _copy_entry(
                up_env / "runtime" / fname,
                research / "workspace/shelf/reader_runtime" / fname,
            )
        _copy_tree(up_env / "baseline", research / "workspace/baseline")
        _copy_tree(up_env / "validation", research / "workspace/validation")
        _copy_entry(up_env / "workspace/timer.sh", research / "workspace/timer.sh")

        _copy_tree(up_tests / "runtime", hidden / "cmu/runtime")
        _copy_entry(up_tests / "data_split.json", hidden / "cmu/data_split.json")
        _copy_entry(up_tests / "test.sh", hidden / "test.sh")

        models.mkdir(parents=True, exist_ok=True)
        if (
            not _model_snapshot_complete(models / "qwen3-8b")
            or not (models / "sae-layer18-65k/sae.safetensors").is_file()
            or not (models / "nla-verbalizer-layer24/SOURCE.json").is_file()
        ):
            _run_python_script(
                up_env / "runtime/fetch_models.py",
                ["agent", str(models)],
                extra_packages=(
                    "huggingface-hub==1.33.0",
                    "safetensors==0.8.0",
                    "numpy==2.2.5",
                    "torch",
                ),
            )

        with tempfile.TemporaryDirectory(prefix="cmu-chive-") as tmp_chive:
            _run_python_script(
                up_env / "runtime/data.py",
                [
                    str(up_env / "data_split.json"),
                    str(research / "workspace/data"),
                    "--cache",
                    tmp_chive,
                ],
                extra_packages=("huggingface-hub==1.33.0", "rapidfuzz==3.14.3", "numpy==2.2.5"),
            )
            _run_python_script(
                up_tests / "runtime/data.py",
                [str(up_tests / "data_split.json"), str(hidden / "data"), "--cache", tmp_chive],
                extra_packages=("huggingface-hub==1.33.0", "rapidfuzz==3.14.3", "numpy==2.2.5"),
            )

        _install_py_overlay(
            pyoverlay / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=False,
        )
        _install_py_overlay(
            pyoverlay / "pylib",
            spec.pylib_packages,
            python_version="3.12",
            no_deps=True,
        )

    elif slug == "long-video-token-compression":
        _copy_tree(up_env / "baseline", research / "baseline")
        _copy_tree(up_env / "validation", research / "validation")
        _copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        _copy_entry(up_tests / "evaluate.py", hidden / "evaluate.py")
        _copy_entry(up_tests / "test.sh", hidden / "test.sh")

        model_out = models / "model"
        model_out.mkdir(parents=True, exist_ok=True)
        _run_python_script(
            up_env / "prepare_data.py",
            [
                "--role",
                "agent",
                "--out",
                str(research / "data"),
                "--labels-out",
                str(research / "validation/labels.json"),
                "--model-out",
                str(model_out),
            ],
        )
        _run_python_script(
            up_tests / "prepare_data.py",
            [
                "--role",
                "verifier",
                "--out",
                str(hidden / "hidden"),
                "--labels-out",
                str(hidden / "hidden/labels.json"),
                "--model-out",
                str(model_out),
            ],
        )
        _install_py_overlay(
            pyoverlay / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=True,
        )

    else:
        handled = assets_extended.prepare_extended_task(
            spec,
            upstream_task,
            dest_root,
            copy_tree=_copy_tree,
            copy_entry=_copy_entry,
            download_hf_snapshot=_download_hf_snapshot,
            model_snapshot_complete=_model_snapshot_complete,
            run_python_script=_run_python_script,
            install_py_overlay=_install_py_overlay,
        )
        if not handled:
            raise ValueError(f"Unsupported Scale RSI Bench task slug: {slug!r}")


def _build_inventory(spec: ScaleRsiTaskSpec, dest_root: Path) -> dict:
    """Compute a deterministic file-digest inventory for prepared assets."""
    sections: dict[str, dict[str, str]] = {}
    for section_name in ("research", "hidden"):
        section_root = dest_root / section_name
        entries: dict[str, str] = {}
        if section_root.is_dir():
            for path in sorted(
                section_root.rglob("*"), key=lambda item: item.relative_to(section_root).as_posix()
            ):
                if path.is_file() and not path.is_symlink():
                    entries[path.relative_to(section_root).as_posix()] = _sha256_file(path)
        sections[section_name] = entries

    extra_checks: dict[str, object] = {}
    if spec.has_shared_models:
        mroot = asset_paths.models_dir(dest_root)
        model_files = sorted(
            p.relative_to(mroot).as_posix() for p in mroot.rglob("config.json") if p.is_file()
        )
        extra_checks["model_configs"] = model_files
    if spec.has_py_overlay:
        proot = asset_paths.pyoverlay_dir(dest_root)
        extra_checks["pyoverlay_entries"] = (
            sorted(p.name for p in proot.iterdir()) if proot.is_dir() else []
        )

    return {
        "inventory_version": INVENTORY_VERSION,
        "task_dir_name": spec.task_dir_name,
        "upstream_slug": spec.upstream_slug,
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "sections": sections,
        "extra_checks": extra_checks,
    }


def prepare_task_assets(
    spec: ScaleRsiTaskSpec,
    *,
    dest_root: Path | None = None,
    upstream_checkout: Path | None = None,
) -> Path:
    """Fetch, verify, and stage phase-separated assets for one Scale RSI Bench task."""
    root = asset_paths.task_asset_root(spec, dest_root)
    cache_dir = root.parent / "_upstream_cache"
    upstream_task = _ensure_upstream_task_dir(
        spec,
        cache_dir=cache_dir,
        upstream_checkout=upstream_checkout,
    )
    root.mkdir(parents=True, exist_ok=True)
    _prepare_task_specific(spec, upstream_task, root)
    _chmod_tree_readable(root)
    inv = _build_inventory(spec, root)
    inv_file = asset_paths.inventory_path(root)
    inv_file.write_text(json.dumps(inv, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(inv_file, 0o644)
    return root


def verify_prepared_assets(spec: ScaleRsiTaskSpec, dest_root: Path | None = None) -> dict:
    """Verify prepared task assets exist and match their recorded SHA-256 inventory."""
    root = asset_paths.task_asset_root(spec, dest_root)
    inv_file = asset_paths.inventory_path(root)
    if not inv_file.is_file():
        raise RuntimeError(
            f"Prepared asset inventory is missing: {inv_file}\n"
            f"Run tasks/{spec.task_dir_name}/prepare_assets.py first."
        )
    recorded = json.loads(inv_file.read_text(encoding="utf-8"))
    if recorded.get("task_dir_name") != spec.task_dir_name:
        raise ValueError(
            f"Asset inventory task mismatch: expected {spec.task_dir_name!r}, "
            f"got {recorded.get('task_dir_name')!r}"
        )
    if recorded.get("upstream_commit") != UPSTREAM_COMMIT:
        raise ValueError(
            f"Asset inventory commit mismatch for {spec.task_dir_name}: "
            f"expected {UPSTREAM_COMMIT}, got {recorded.get('upstream_commit')}"
        )
    for section_name in ("research", "hidden"):
        section_root = root / section_name
        expected_map = recorded.get("sections", {}).get(section_name, {})
        if not section_root.is_dir() or not expected_map:
            raise ValueError(f"Prepared {section_name} assets missing under {section_root}")
        actual_files = sorted(
            p.relative_to(section_root).as_posix()
            for p in section_root.rglob("*")
            if p.is_file() and not p.is_symlink()
        )
        if actual_files != sorted(expected_map):
            raise ValueError(f"Prepared {section_name} file list drifted under {section_root}")
        for rel, expected_digest in expected_map.items():
            actual_digest = _sha256_file(section_root / rel)
            if actual_digest != expected_digest:
                raise ValueError(f"Prepared asset modified: {section_root / rel}")

    if spec.has_shared_models:
        mroot = asset_paths.models_dir(root)
        if not mroot.is_dir():
            raise ValueError(f"Prepared shared models directory missing: {mroot}")
        for rel in recorded.get("extra_checks", {}).get("model_configs", []):
            cfg_path = mroot / rel
            if not cfg_path.is_file():
                raise ValueError(f"Prepared model config missing: {cfg_path}")
            if not any(
                part in ("hf_home", "hf-cache", "hf_cache", "hf", "hub") for part in Path(rel).parts
            ) and not _model_snapshot_complete(cfg_path.parent):
                raise ValueError(f"Prepared model snapshot incomplete: {cfg_path.parent}")

    if spec.has_py_overlay:
        proot = asset_paths.pyoverlay_dir(root)
        if not (proot / "site-packages").is_dir():
            raise ValueError(f"Prepared Python overlay missing: {proot / 'site-packages'}")

    return recorded


def prepare_main(spec: ScaleRsiTaskSpec, argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Prepare or verify Scale RSI Bench assets for {spec.task_dir_name}."
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Destination directory for this task's prepared assets",
    )
    parser.add_argument(
        "--upstream-checkout",
        type=Path,
        help="Optional local clone of scaleapi/rsi-benchmark at the pinned revision",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify already-prepared assets without downloading or modifying files",
    )
    args = parser.parse_args(argv)
    if args.verify_only:
        verify_prepared_assets(spec, args.assets)
        print(
            f"OK {spec.task_dir_name} assets verified at {asset_paths.task_asset_root(spec, args.assets)}"
        )
        return 0
    root = prepare_task_assets(
        spec,
        dest_root=args.assets,
        upstream_checkout=args.upstream_checkout,
    )
    print(f"Prepared {spec.task_dir_name} assets at {root}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare or verify all Scale RSI Bench task assets."
    )
    parser.add_argument("--tasks", nargs="+", choices=["all", *sorted(SPECS)], default=["all"])
    parser.add_argument("--upstream-checkout", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    selected = list(SPECS.values()) if "all" in args.tasks else [SPECS[name] for name in args.tasks]
    for spec in selected:
        if args.verify_only:
            verify_prepared_assets(spec)
            print(f"OK {spec.task_dir_name}")
        else:
            root = prepare_task_assets(spec, upstream_checkout=args.upstream_checkout)
            print(f"Prepared {spec.task_dir_name} -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
