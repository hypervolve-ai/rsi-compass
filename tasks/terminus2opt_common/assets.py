"""Public asset preparation, SHA-256 verification, and target Docker image builder."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from infra.env_config import add_env_argument, current_environment

from .manifest import load_manifest, manifest_splits
from .paths import (
    SHARED_ASSET_ROOT,
    asset_root,
    da_rubric_path,
    has_asset_tree,
    research_assets_dir,
    verifier_assets_dir,
)
from .protocol import file_sha256, publish, read_json
from .spec import Terminus2OptSpec

HF_API_BASE = "https://huggingface.co/api/datasets"
HF_RAW_BASE = "https://huggingface.co/datasets"


def _hf_endpoints() -> tuple[str, str]:
    env = current_environment()
    custom = (env.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if custom:
        return f"{custom}/api/datasets", f"{custom}/datasets"
    return HF_API_BASE, HF_RAW_BASE


def _hf_token() -> str:
    env = current_environment()
    return (env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN") or "").strip()


def _gated_access_message(spec: Terminus2OptSpec, *, raw_base: str = HF_RAW_BASE) -> str:
    repo_url = f"{raw_base}/{spec.upstream_dataset}"
    return (
        f"{spec.upstream_dataset} is a gated Hugging Face dataset; "
        f"accept its terms at {repo_url} and export HF_TOKEN (or pass --from-local <dir> "
        "or fetch via scripts/fetch_assets.py --tasks terminus2opt)."
    )


def _download_hf_file(
    spec: Terminus2OptSpec,
    rev: str,
    rel_path: str,
    destination: Path,
    *,
    token: str,
    raw_base: str = HF_RAW_BASE,
) -> None:
    quoted_rel = quote(rel_path.lstrip("/"), safe="/")
    url = f"{raw_base}/{spec.upstream_dataset}/resolve/{quote(rev, safe='')}/{quoted_rel}"
    try:
        _download_file(url, destination, token=token)
    except HTTPError as exc:
        if exc.code in (401, 403):
            raise RuntimeError(_gated_access_message(spec, raw_base=raw_base)) from exc
        raise


def _download_file(url: str, destination: Path, *, token: str = "") -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "rsi-compass-terminus2opt/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = Request(url, headers=headers)
    tmp = destination.with_suffix(destination.suffix + ".part")
    try:
        with urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            _link_or_copy(item, target)


def _prepare_bmb_from_local(
    manifest: dict[str, Any], source_root: Path, dest_root: Path
) -> dict[str, str]:
    """Ingest BMB-B1-Fast40 dev/val CSVs and case zips from a local mirror or published tree."""
    splits = manifest_splits(manifest)
    # Support either a published split tree (assets/infer + evaluate) or a flat dataset folder.
    dev_csv_candidates = [
        source_root / "assets" / "infer" / "dev_problems.csv",
        source_root / "bmb_b1_fast40" / "assets" / "infer" / "dev_problems.csv",
        source_root / "problems.csv",
    ]
    val_csv_candidates = [
        source_root / "evaluate" / "val_problems.csv",
        source_root / "bmb_b1_fast40" / "evaluate" / "val_problems.csv",
        source_root / "problems.csv",
    ]
    dev_csv_src = next((p for p in dev_csv_candidates if p.is_file()), None)
    val_csv_src = next((p for p in val_csv_candidates if p.is_file()), None)
    if dev_csv_src is None or val_csv_src is None:
        raise FileNotFoundError(f"Could not find BMB problems CSV under {source_root}")

    rows_by_id: dict[str, dict[str, str]] = {}
    fieldnames: list[str] = []
    for csv_path in (dev_csv_src, val_csv_src):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames and not fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                cid = (row.get("id") or "").strip()
                if cid:
                    rows_by_id[cid] = row

    def _find_zip(cid: str, split: str) -> Path:
        sub = "assets/infer" if split == "development" else "evaluate"
        candidates = [
            source_root / sub / "data_by_case" / cid / f"{cid}.zip",
            source_root / "bmb_b1_fast40" / sub / "data_by_case" / cid / f"{cid}.zip",
            source_root / "data" / f"{cid}.zip",
            source_root / f"{cid}.zip",
        ]
        found = next((p for p in candidates if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"Missing BMB case archive {cid}.zip under {source_root}")
        return found

    digests: dict[str, str] = {}
    for split, out_dir, csv_name in (
        ("development", research_assets_dir(dest_root), "dev_problems.csv"),
        ("validation", verifier_assets_dir(dest_root), "val_problems.csv"),
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / csv_name
        with out_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for cid in splits[split]:
                if cid not in rows_by_id:
                    raise ValueError(f"Case {cid} missing from local problems CSV")
                writer.writerow(rows_by_id[cid])
        for cid in splits[split]:
            src_zip = _find_zip(cid, split)
            dst_zip = out_dir / "data_by_case" / cid / f"{cid}.zip"
            _link_or_copy(src_zip, dst_zip)
            digests[cid] = file_sha256(dst_zip)
    return digests


def _prepare_bmb_from_hf(
    spec: Terminus2OptSpec, manifest: dict[str, Any], dest_root: Path
) -> dict[str, str]:
    """Download only the 33 screened BMB-B1-Fast40 cases from the pinned HF revision."""
    _, raw_base = _hf_endpoints()
    token = _hf_token()
    if spec.upstream_gated and not token:
        raise ValueError(_gated_access_message(spec, raw_base=raw_base))
    splits = manifest_splits(manifest)
    rev = spec.upstream_revision
    downloads = dest_root / "downloads"
    problems_path = downloads / "problems.csv"
    if not problems_path.is_file():
        _download_hf_file(spec, rev, "problems.csv", problems_path, token=token, raw_base=raw_base)

    all_cases = splits["development"] + splits["validation"]

    def _fetch_one(cid: str) -> None:
        target = downloads / "data" / f"{cid}.zip"
        if target.is_file():
            return
        _download_hf_file(spec, rev, f"data/{cid}.zip", target, token=token, raw_base=raw_base)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_fetch_one, cid) for cid in all_cases]
        for fut in as_completed(futs):
            fut.result()
    return _prepare_bmb_from_local(manifest, downloads, dest_root)


def _prepare_da_from_local(
    manifest: dict[str, Any], source_root: Path, dest_root: Path
) -> dict[str, str]:
    """Ingest BiomniBench-DA cases from either a published split tree or upstream tasks dir."""
    splits = manifest_splits(manifest)

    def _find_case(cid: str, split: str) -> tuple[Path, Path, Path]:
        sub = "assets/infer" if split == "development" else "evaluate"
        bases = [source_root, source_root / "biomnibench_da_n1"]
        for base in bases:
            # Published split layout (assets/infer or evaluate).
            split_root = base / sub
            cdir = split_root / "data_by_case" / cid
            if cdir.is_dir():
                inst = cdir / "instruction.md"
                data = cdir / "data"
                rub = (
                    cdir / "rubric.txt"
                    if (cdir / "rubric.txt").is_file()
                    else split_root / "dev_rubrics" / f"{cid}.txt"
                )
                if inst.is_file() and data.is_dir() and rub.is_file():
                    return inst, rub, data
            # Upstream HF/Git layout (tasks/<cid> or tasks_upstream/<cid>).
            for prefix in ("tasks", "tasks_upstream", "."):
                uc = base / prefix / cid
                inst = uc / "instruction.md"
                rub = uc / "tests" / "rubric.txt"
                data = uc / "environment" / "data"
                if inst.is_file() and rub.is_file() and data.is_dir():
                    return inst, rub, data
        raise FileNotFoundError(f"Could not locate BiomniBench-DA case {cid} under {source_root}")

    digests: dict[str, str] = {}
    for split, out_dir in (
        ("development", research_assets_dir(dest_root)),
        ("validation", verifier_assets_dir(dest_root)),
    ):
        for cid in splits[split]:
            inst, rub, data = _find_case(cid, split)
            case_dst = out_dir / "data_by_case" / cid
            case_dst.mkdir(parents=True, exist_ok=True)
            _link_or_copy(inst, case_dst / "instruction.md")
            rubric_dst = (
                out_dir / "dev_rubrics" / f"{cid}.txt"
                if split == "development"
                else case_dst / "rubric.txt"
            )
            _link_or_copy(rub, rubric_dst)
            _copy_tree(data, case_dst / "data")
            digests[cid] = file_sha256(rubric_dst)
    return digests


def _hf_list_tree(
    repo: str,
    rev: str,
    subpath: str,
    token: str,
    *,
    api_base: str = HF_API_BASE,
) -> list[dict[str, Any]]:
    quoted_subpath = quote(subpath.lstrip("/"), safe="/")
    url = f"{api_base}/{repo}/tree/{quote(rev, safe='')}/{quoted_subpath}?recursive=true"
    headers = {"User-Agent": "rsi-compass-terminus2opt/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urlopen(Request(url, headers=headers), timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _prepare_da_from_hf(
    spec: Terminus2OptSpec, manifest: dict[str, Any], dest_root: Path
) -> dict[str, str]:
    """Download only the 32 BiomniBench-DA cases from the pinned Hugging Face revision."""
    api_base, raw_base = _hf_endpoints()
    token = _hf_token()
    if spec.upstream_gated and not token:
        raise ValueError(_gated_access_message(spec, raw_base=raw_base))
    splits = manifest_splits(manifest)
    rev = spec.upstream_revision
    downloads = dest_root / "downloads" / "tasks"
    all_cases = splits["development"] + splits["validation"]

    files_to_fetch: list[tuple[str, Path]] = []
    for cid in all_cases:
        prefix = cid
        try:
            entries = _hf_list_tree(spec.upstream_dataset, rev, prefix, token, api_base=api_base)
        except HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(_gated_access_message(spec, raw_base=raw_base)) from exc
            if exc.code == 404:
                # Compatibility fallback if a mirror places case folders under tasks/<cid>.
                prefix = f"tasks/{cid}"
                try:
                    entries = _hf_list_tree(
                        spec.upstream_dataset, rev, prefix, token, api_base=api_base
                    )
                except HTTPError as fallback_exc:
                    if fallback_exc.code in (401, 403):
                        raise RuntimeError(
                            _gated_access_message(spec, raw_base=raw_base)
                        ) from fallback_exc
                    raise
            else:
                raise
        for entry in entries:
            if entry.get("type") != "file":
                continue
            rel = entry["path"]
            # Only fetch instruction.md, tests/rubric.txt, and environment/data/**.
            sub = rel.removeprefix(f"{prefix}/")
            if sub in ("instruction.md", "tests/rubric.txt") or sub.startswith("environment/data/"):
                dst = downloads / cid / sub
                if not dst.is_file():
                    files_to_fetch.append((rel, dst))

    def _fetch(item: tuple[str, Path]) -> None:
        rel, dst = item
        _download_hf_file(spec, rev, rel, dst, token=token, raw_base=raw_base)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch, item) for item in files_to_fetch]
        for fut in as_completed(futs):
            fut.result()
    return _prepare_da_from_local(manifest, downloads.parent, dest_root)


def verify_prepared_assets(spec: Terminus2OptSpec, root: Path) -> dict[str, Any]:
    """Verify prepared or shared external assets exist, match splits, and pass locked SHA-256s."""
    root = Path(root)
    manifest_path = spec.root / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest_sha = file_sha256(manifest_path)
    splits = manifest_splits(manifest)
    expected_digests: dict[str, str] = manifest.get("case_digests") or {}
    receipt_path = root / "prepared_manifest.json"
    if receipt_path.is_file():
        receipt = read_json(receipt_path)
        if receipt.get("task") != spec.task_dir or receipt.get("manifest_sha256") != manifest_sha:
            raise ValueError(
                f"Prepared assets under {root} do not match the current task manifest; "
                "re-run prepare_assets.py"
            )
    else:
        if not has_asset_tree(root):
            raise FileNotFoundError(
                f"Prepared assets missing under {root}; run tasks/{spec.task_dir}/prepare_assets.py"
            )
        receipt = {
            "task": spec.task_dir,
            "benchmark": spec.benchmark,
            "manifest_sha256": manifest_sha,
            "source": "shared_tree",
        }
    for split, split_dir in (
        ("development", research_assets_dir(root)),
        ("validation", verifier_assets_dir(root)),
    ):
        if spec.scoring_mode == "binary_terra":
            csv_name = "dev_problems.csv" if split == "development" else "val_problems.csv"
            csv_path = split_dir / csv_name
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing {csv_path}")
            with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
                csv_ids = {
                    (row.get("id") or "").strip()
                    for row in csv.DictReader(stream)
                    if (row.get("id") or "").strip()
                }
            missing_rows = [cid for cid in splits[split] if cid not in csv_ids]
            if missing_rows:
                raise ValueError(f"Missing {split} cases in {csv_path}: {missing_rows[:5]}")
            for cid in splits[split]:
                zpath = split_dir / "data_by_case" / cid / f"{cid}.zip"
                if not zpath.is_file():
                    raise FileNotFoundError(f"Missing prepared archive: {zpath}")
                if cid in expected_digests and file_sha256(zpath) != expected_digests[cid]:
                    raise ValueError(f"Archive SHA-256 mismatch for {cid}: {zpath}")
        else:
            for cid in splits[split]:
                cdir = split_dir / "data_by_case" / cid
                rubric_path = da_rubric_path(split_dir, cid)
                for req_path in (cdir / "instruction.md", rubric_path, cdir / "data"):
                    if not req_path.exists():
                        raise FileNotFoundError(f"Missing prepared DA asset: {req_path}")
                if cid in expected_digests and file_sha256(rubric_path) != expected_digests[cid]:
                    raise ValueError(f"Rubric SHA-256 mismatch for {cid}")
    return receipt


def build_target_image(
    spec: Terminus2OptSpec,
    *,
    base_image: str | None = None,
    apt_mirror: str | None = None,
    pip_index_url: str | None = None,
) -> None:
    """Build the public local target Docker image declared under tasks/<task>/target/Dockerfile."""
    target_dir = spec.root / "target"
    dockerfile = target_dir / "Dockerfile"
    if not dockerfile.is_file():
        raise FileNotFoundError(f"Missing target Dockerfile: {dockerfile}")
    cmd = ["docker", "build", "-t", spec.target_image_tag, "-f", str(dockerfile)]
    if base_image:
        cmd.extend(["--build-arg", f"BASE_IMAGE={base_image}"])
    if apt_mirror:
        cmd.extend(["--build-arg", f"APT_MIRROR={apt_mirror}"])
    if pip_index_url:
        cmd.extend(["--build-arg", f"PIP_INDEX_URL={pip_index_url}"])
    env = current_environment()
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"):
        value = env.get(key)
        if value:
            cmd.extend(["--build-arg", f"{key}={value}"])
    if any(
        "127.0.0.1" in (env.get(k) or "") or "localhost" in (env.get(k) or "")
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    ):
        cmd.extend(["--network", "host"])
    cmd.append(str(target_dir))
    subprocess.run(cmd, check=True)


def prepare_assets_cli(spec: Terminus2OptSpec, argv: list[str] | None = None) -> int:
    """CLI entry point for tasks/<task>/prepare_assets.py."""
    parser = argparse.ArgumentParser(
        description=f"Prepare and verify public assets and target Docker image for {spec.task_dir}."
    )
    add_env_argument(parser)
    parser.add_argument(
        "--assets",
        type=Path,
        default=None,
        help=(
            f"Output asset directory (default: ${spec.asset_env_var}, "
            f"$HYPERVOLVE_ASSETS/{spec.shared_tree_relpath}, or "
            f"~/.cache/rsi-compass/assets/{spec.shared_tree_relpath})"
        ),
    )
    parser.add_argument(
        "--from-local",
        type=Path,
        default=None,
        help="Optional local dataset mirror or pre-downloaded directory to ingest instead of downloading from Hugging Face",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing prepared assets and locked SHA-256 checksums without writing",
    )
    parser.add_argument(
        "--skip-docker-build",
        action="store_true",
        help="Skip building the local target Docker image",
    )
    parser.add_argument(
        "--base-image",
        default=None,
        help="Optional pre-cached or mirrored base image tag matching the pinned digest",
    )
    env = current_environment()
    parser.add_argument(
        "--apt-mirror",
        default=env.get("APT_MIRROR") or None,
        help="Optional Debian/Ubuntu APT mirror root URL passed to target/Dockerfile",
    )
    parser.add_argument(
        "--pip-index-url",
        default=env.get("PIP_INDEX_URL") or None,
        help="Optional PyPI index URL passed to pip inside target/Dockerfile",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        dest = asset_root(spec, args.assets)
        verify_prepared_assets(spec, dest)
        print(f"OK {spec.task_dir}: verified prepared assets under {dest}")
        return 0

    dest = asset_root(spec, args.assets, writable=True)
    shared = SHARED_ASSET_ROOT.resolve()
    if dest.is_relative_to(shared):
        raise ValueError(
            f"Refusing to write into read-only shared asset tree: {dest}. "
            "Pass --verify-only or specify a writable --assets directory."
        )

    manifest = load_manifest(spec.root / "manifest.json")
    dest.mkdir(parents=True, exist_ok=True)
    if args.from_local is not None:
        src = args.from_local.expanduser().resolve()
        digests = (
            _prepare_da_from_local(manifest, src, dest)
            if spec.scoring_mode == "continuous_rubric"
            else _prepare_bmb_from_local(manifest, src, dest)
        )
    else:
        digests = (
            _prepare_da_from_hf(spec, manifest, dest)
            if spec.scoring_mode == "continuous_rubric"
            else _prepare_bmb_from_hf(spec, manifest, dest)
        )

    expected_digests = manifest.get("case_digests") or {}
    for cid, expected in expected_digests.items():
        actual = digests.get(cid)
        if actual != expected:
            raise ValueError(
                f"Prepared file SHA-256 mismatch for {cid}: got {actual}, expected {expected}"
            )

    publish(
        dest / "prepared_manifest.json",
        {
            "task": spec.task_dir,
            "benchmark": spec.benchmark,
            "manifest_sha256": file_sha256(spec.root / "manifest.json"),
            "case_digests": digests,
        },
    )
    verify_prepared_assets(spec, dest)
    if not args.skip_docker_build:
        build_target_image(
            spec,
            base_image=args.base_image,
            apt_mirror=args.apt_mirror,
            pip_index_url=args.pip_index_url,
        )
    print(
        f"OK {spec.task_dir}: prepared {len(digests)} cases under {dest}"
        + ("" if args.skip_docker_build else f" and built image {spec.target_image_tag}")
    )
    return 0
