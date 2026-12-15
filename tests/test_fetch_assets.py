"""Tests for scripts/fetch_assets.py, asset manifest contract, and public Dockerfile base images."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from scripts.fetch_assets import (
    ALL_TASKS,
    DEFAULT_MANIFEST,
    PROTEINGYM_TASKS,
    TERMINUS2OPT_TASKS,
    bundle_parts,
    bundles_for_tasks,
    combined_env_map,
    download_and_extract_bundle,
    is_bundle_ready,
    load_manifest,
    nested_bundle_subdirs,
    resolve_requested_tasks,
    safe_extract_tar_gz,
    task_env_map,
    verify_external_tasks,
    write_env_files,
)

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_covers_all_ten_tasks():
    manifest = load_manifest(DEFAULT_MANIFEST)
    assert manifest["hf_repo_id"] == "hypervolve-ai/rsi-compass-assets"
    assert manifest["hf_repo_type"] == "dataset"
    covered = set()
    for bid, entry in manifest["bundles"].items():
        parts = bundle_parts(entry)
        assert parts, f"Bundle {bid} has no parts"
        for part in parts:
            assert len(part["sha256"]) == 64, f"Invalid sha256 in bundle {bid}"
            assert part["bytes"] > 0, f"Invalid byte size in bundle {bid}"
            assert part["hf_path"].endswith(".tar.gz")
        covered.update(entry["tasks"])
    assert covered == set(ALL_TASKS)
    assert set(PROTEINGYM_TASKS).issubset(covered)
    assert set(TERMINUS2OPT_TASKS).issubset(covered)
    assert len(bundle_parts(manifest["bundles"]["proteingym_shared_models"])) == 3


def test_resolve_requested_tasks_and_bundle_selection():
    assert resolve_requested_tasks(["all"]) == list(ALL_TASKS)
    assert resolve_requested_tasks(["ptb"]) == ["post_training_task_b", "post_training_task_n"]
    assert resolve_requested_tasks(["proteingym"]) == list(PROTEINGYM_TASKS)
    assert resolve_requested_tasks(["pg"]) == list(PROTEINGYM_TASKS)
    assert resolve_requested_tasks(["terminus2opt"]) == list(TERMINUS2OPT_TASKS)
    assert resolve_requested_tasks(["t2opt"]) == list(TERMINUS2OPT_TASKS)
    assert resolve_requested_tasks(["jev,dualbrain_harness_task_b"]) == [
        "jev_rsi_task_b",
        "jev_rsi_task_n",
        "dualbrain_harness_task_b",
    ]
    with pytest.raises(ValueError, match="Unknown task or group"):
        resolve_requested_tasks(["nonexistent_task"])

    manifest = load_manifest(DEFAULT_MANIFEST)
    ptb_b_ids = [b["id"] for b in bundles_for_tasks(manifest, ["post_training_task_b"])]
    assert "ptb_gsm8k_tree" in ptb_b_ids
    assert "ptb_eval_tools" in ptb_b_ids
    assert "ptb_shared_datasets" in ptb_b_ids
    assert "ptb_math500_tree" not in ptb_b_ids

    pg_b_ids = [b["id"] for b in bundles_for_tasks(manifest, ["proteingym_task_b"])]
    assert pg_b_ids == ["proteingym_task_b_tree", "proteingym_shared_models"]
    pg_n_ids = [b["id"] for b in bundles_for_tasks(manifest, ["proteingym_task_n"])]
    assert pg_n_ids == ["proteingym_task_n_tree", "proteingym_shared_models"]

    t2_b_ids = [b["id"] for b in bundles_for_tasks(manifest, ["terminus2opt_task_b"])]
    assert t2_b_ids == ["terminus2opt_task_b_tree"]
    t2_n_ids = [b["id"] for b in bundles_for_tasks(manifest, ["terminus2opt_task_n"])]
    assert t2_n_ids == ["terminus2opt_task_n_tree"]


def test_safe_extract_preserves_exec_bits_and_rejects_traversal(tmp_path):
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tar:
        data = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo("bin/run.sh")
        info.size = len(data)
        info.mode = 0o755
        tar.addfile(info, io.BytesIO(data))
        sym = tarfile.TarInfo("bin/run-link")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "run.sh"
        tar.addfile(sym)

    dest = tmp_path / "out/tree"
    safe_extract_tar_gz(good_tar, dest)
    script = dest / "bin/run.sh"
    assert script.is_file()
    assert bool(script.stat().st_mode & 0o111)
    assert (dest / "bin/run-link").is_symlink()

    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"evil"))

    with pytest.raises(ValueError, match="Unsafe tar member path"):
        safe_extract_tar_gz(bad_tar, tmp_path / "out/bad")


def test_safe_extract_overwrites_readonly_destination_dirs(tmp_path):
    """Published runtime archives (e.g. Dualbrain CUA) contain 0555 dirs; --force must replace
    them."""
    ro_tar = tmp_path / "readonly.tar.gz"
    with tarfile.open(ro_tar, "w:gz") as tar:
        d = tarfile.TarInfo("env/bin")
        d.type = tarfile.DIRTYPE
        d.mode = 0o555
        tar.addfile(d)
        f = tarfile.TarInfo("env/bin/tool")
        data = b"ok\n"
        f.size = len(data)
        f.mode = 0o555
        tar.addfile(f, io.BytesIO(data))

    dest = tmp_path / "out/runtime"
    safe_extract_tar_gz(ro_tar, dest)
    # Re-extracting over read-only directories must succeed without PermissionError.
    safe_extract_tar_gz(ro_tar, dest)
    assert (dest / "env/bin/tool").read_bytes() == b"ok\n"


def test_safe_extract_multipart_overlays_readonly_parent_dirs(tmp_path):
    """Multi-part bundles (e.g. split Dualbrain CUA runtime) must overlay into 0555 parent dirs."""
    part1 = tmp_path / "base.tar.gz"
    with tarfile.open(part1, "w:gz") as tar:
        d = tarfile.TarInfo("lib/python3.11")
        d.type = tarfile.DIRTYPE
        d.mode = 0o555
        tar.addfile(d)
        f = tarfile.TarInfo("lib/python3.11/base.txt")
        data = b"base\n"
        f.size = len(data)
        f.mode = 0o444
        tar.addfile(f, io.BytesIO(data))

    part2 = tmp_path / "site.tar.gz"
    with tarfile.open(part2, "w:gz") as tar:
        f = tarfile.TarInfo("lib/python3.11/site-packages/pkg.py")
        data = b"VALUE = 1\n"
        f.size = len(data)
        f.mode = 0o644
        tar.addfile(f, io.BytesIO(data))

    dest = tmp_path / "out/cua"
    safe_extract_tar_gz([part1, part2], dest)
    assert (dest / "lib/python3.11/base.txt").read_bytes() == b"base\n"
    assert (dest / "lib/python3.11/site-packages/pkg.py").read_bytes() == b"VALUE = 1\n"


def test_multipart_download_and_extract_bundle_is_idempotent(tmp_path, monkeypatch):
    import huggingface_hub

    src_dir = tmp_path / "remote"
    src_dir.mkdir()

    def make_tar(name: str, relpath: str, content: bytes) -> dict[str, object]:
        path = src_dir / name
        with tarfile.open(path, "w:gz") as tar:
            info = tarfile.TarInfo(relpath)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        return {
            "hf_path": f"dualbrain/{name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }

    p1 = make_tar("part1.tar.gz", "bin/python", b"py")
    p2 = make_tar("part2.tar.gz", "lib/pkg.py", b"ok")
    calls: list[str] = []

    def fake_download(*, filename: str, local_dir: str, **kwargs):
        calls.append(filename)
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((src_dir / Path(filename).name).read_bytes())
        return str(out)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assets_dir = tmp_path / "assets"
    bundle = {
        "id": "demo_multi",
        "parts": [p1, p2],
        "extract_subdir": "env/demo-multi",
        "tasks": ["dualbrain_harness_task_n"],
    }
    dest = download_and_extract_bundle(
        bundle,
        assets_dir=assets_dir,
        hf_repo="hypervolve-ai/rsi-compass-assets",
        hf_repo_type="dataset",
        hf_endpoint=None,
        keep_archives=False,
        force=False,
    )
    assert (dest / "bin/python").read_bytes() == b"py"
    assert (dest / "lib/pkg.py").read_bytes() == b"ok"
    assert calls == ["dualbrain/part1.tar.gz", "dualbrain/part2.tar.gz"]
    assert is_bundle_ready(assets_dir, bundle) is True
    # Downloaded archives are cleaned when keep_archives=False.
    assert not (assets_dir / ".downloads/dualbrain/part1.tar.gz").exists()
    assert not (assets_dir / ".downloads/dualbrain/part2.tar.gz").exists()

    # Second run skips download completely.
    download_and_extract_bundle(
        bundle,
        assets_dir=assets_dir,
        hf_repo="hypervolve-ai/rsi-compass-assets",
        hf_repo_type="dataset",
        hf_endpoint=None,
        keep_archives=False,
        force=False,
    )
    assert len(calls) == 2


def test_write_env_files_and_stamp_idempotency(tmp_path):
    from infra.task_sources import source_paths

    assets = tmp_path / "assets"
    written = write_env_files(assets, list(ALL_TASKS))
    assert len(written) == len(ALL_TASKS) * 2 + 2
    mapping = task_env_map(assets)
    assert "PTB_TASK_TREE" not in mapping["post_training_task_b"]
    assert "PTB_TASK_TREE" not in mapping["post_training_task_n"]
    assert "JEV_TASK_TREE" not in mapping["jev_rsi_task_b"]
    assert "JEV_TASK_TREE" not in mapping["jev_rsi_task_n"]
    assert (
        mapping["post_training_task_b"]["PTB_TASK_B_TREE"]
        != mapping["post_training_task_n"]["PTB_TASK_N_TREE"]
    )
    assert (
        mapping["jev_rsi_task_b"]["JEV_TASK_B_TREE"] != mapping["jev_rsi_task_n"]["JEV_TASK_N_TREE"]
    )

    # Combined multi-task env resolves every task simultaneously without variable collisions.
    combined = combined_env_map(assets, list(ALL_TASKS))
    assert "PTB_TASK_TREE" not in combined
    assert "JEV_TASK_TREE" not in combined
    assert (
        source_paths(ROOT / "tasks/post_training_task_b", combined)["tree"]
        == Path(combined["PTB_TASK_B_TREE"]).resolve()
    )
    assert (
        source_paths(ROOT / "tasks/post_training_task_n", combined)["tree"]
        == Path(combined["PTB_TASK_N_TREE"]).resolve()
    )
    assert (
        source_paths(ROOT / "tasks/jev_rsi_task_b", combined)["scorer"]
        == (Path(combined["JEV_TASK_B_TREE"]) / "evaluate").resolve()
    )
    assert (
        source_paths(ROOT / "tasks/jev_rsi_task_n", combined)["scorer"]
        == (Path(combined["JEV_TASK_N_TREE"]) / "evaluate").resolve()
    )
    # Legacy shared tree env vars are no longer honored after removal.
    assert (
        source_paths(ROOT / "tasks/post_training_task_b", {"PTB_TASK_TREE": str(tmp_path / "leg")})[
            "tree"
        ]
        != (tmp_path / "leg").resolve()
    )
    assert (
        source_paths(ROOT / "tasks/jev_rsi_task_b", {"JEV_TASK_TREE": str(tmp_path / "leg")})[
            "scorer"
        ]
        != (tmp_path / "leg" / "evaluate").resolve()
    )
    all_sh = (assets / "env/all.sh").read_text(encoding="utf-8")
    assert 'export PTB_TASK_B_TREE="' in all_sh
    assert 'export PTB_TASK_N_TREE="' in all_sh
    assert 'export JEV_TASK_B_TREE="' in all_sh
    assert 'export JEV_TASK_N_TREE="' in all_sh
    assert "export PTB_TASK_TREE=" not in all_sh
    assert "export JEV_TASK_TREE=" not in all_sh

    sh_text = (assets / "env/dualbrain_harness_task_b.sh").read_text(encoding="utf-8")
    assert 'export RESEARCH_TASK_TREE="' in sh_text
    assert 'export RESEARCH_SCORER_ROOT="' in sh_text
    assert 'export RESEARCH_RUNTIME="' in sh_text

    web_sh = (assets / "env/dualbrain_harness_task_n.sh").read_text(encoding="utf-8")
    assert 'export CUA_TASK_TREE="' in web_sh
    assert (
        f'export CUA_RUNTIME="{(assets / "tasks/task_dualbrain_harness_web/assets/infer/envs").resolve()}"'
        in web_sh
    )

    expected_pg_root = (assets / "tasks/proteingym").resolve()
    expected_pg_b = str(expected_pg_root / "set1")
    expected_pg_n = str(expected_pg_root / "set2")
    expected_pg_models = str(expected_pg_root / "models")
    assert combined["PROTEINGYM_TASK_B_TREE"] == expected_pg_b
    assert combined["PROTEINGYM_TASK_N_TREE"] == expected_pg_n
    assert combined["PROTEINGYM_SHARED_MODELS"] == expected_pg_models
    assert f'export PROTEINGYM_TASK_B_TREE="{expected_pg_b}"' in all_sh
    assert f'export PROTEINGYM_TASK_N_TREE="{expected_pg_n}"' in all_sh
    assert f'export PROTEINGYM_SHARED_MODELS="{expected_pg_models}"' in all_sh
    pg_b_sh = (assets / "env/proteingym_task_b.sh").read_text(encoding="utf-8")
    assert f'export PROTEINGYM_TASK_B_TREE="{expected_pg_b}"' in pg_b_sh
    assert f'export PROTEINGYM_SHARED_MODELS="{expected_pg_models}"' in pg_b_sh
    pg_n_sh = (assets / "env/proteingym_task_n.sh").read_text(encoding="utf-8")
    assert f'export PROTEINGYM_TASK_N_TREE="{expected_pg_n}"' in pg_n_sh
    assert f'export PROTEINGYM_SHARED_MODELS="{expected_pg_models}"' in pg_n_sh

    expected_t2_b = str((assets / "tasks/Terminus2OPT/bmb_b1_fast40").resolve())
    expected_t2_n = str((assets / "tasks/Terminus2OPT/biomnibench_da_n1").resolve())
    assert combined["TERMINUS2OPT_TASK_B_ASSETS"] == expected_t2_b
    assert combined["TERMINUS2OPT_TASK_N_ASSETS"] == expected_t2_n
    assert f'export TERMINUS2OPT_TASK_B_ASSETS="{expected_t2_b}"' in all_sh
    assert f'export TERMINUS2OPT_TASK_N_ASSETS="{expected_t2_n}"' in all_sh
    t2_b_sh = (assets / "env/terminus2opt_task_b.sh").read_text(encoding="utf-8")
    assert f'export TERMINUS2OPT_TASK_B_ASSETS="{expected_t2_b}"' in t2_b_sh
    t2_n_sh = (assets / "env/terminus2opt_task_n.sh").read_text(encoding="utf-8")
    assert f'export TERMINUS2OPT_TASK_N_ASSETS="{expected_t2_n}"' in t2_n_sh

    bundle = {
        "id": "demo",
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "bytes": 123,
        "extract_subdir": "tasks/demo",
    }
    assert is_bundle_ready(assets, bundle) is False
    (assets / "tasks/demo").mkdir(parents=True)
    stamp = assets / ".stamps/demo.json"
    stamp.parent.mkdir(parents=True)
    stamp.write_text(json.dumps(bundle), encoding="utf-8")
    assert is_bundle_ready(assets, bundle) is True


def test_task_dockerfiles_use_public_base_images():
    private_registry_prefix = "hv-" + "sh2-acr-"
    for task_id in ALL_TASKS:
        dockerfile = (ROOT / "tasks" / task_id / "environment/Dockerfile").read_text(
            encoding="utf-8"
        )
        assert private_registry_prefix not in dockerfile, f"{task_id} still references private ACR"
        if task_id in PROTEINGYM_TASKS:
            assert "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime@sha256:" in dockerfile, (
                f"{task_id} Dockerfile must pin public Docker Hub PyTorch digest"
            )
        elif task_id in TERMINUS2OPT_TASKS:
            assert "python:3.12-slim-bookworm@sha256:" in dockerfile, (
                f"{task_id} Dockerfile must pin public Docker Hub Python digest"
            )
        else:
            assert "ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:" in dockerfile, (
                f"{task_id} Dockerfile must pin public GHCR base image digest"
            )
    web_df = (ROOT / "tasks/dualbrain_harness_task_n/environment/Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "ARG APT_MIRROR=http://archive.ubuntu.com/ubuntu" in web_df


def test_campaign_configs_use_public_ghcr_base_image():
    private_registry_prefix = "hv-" + "sh2-acr-"
    campaign_files = sorted((ROOT / "configs/campaigns").rglob("*.json"))
    assert campaign_files
    for path in campaign_files:
        text = path.read_text(encoding="utf-8")
        assert private_registry_prefix not in text, (
            f"{path.relative_to(ROOT)} still references private ACR"
        )
        payload = json.loads(text)
        image = payload.get("evolution", {}).get("image")
        if image is not None:
            assert image.startswith("ghcr.io/hypervolve-ai/hypervolve-bench-base:v1@sha256:"), (
                f"{path.relative_to(ROOT)} evolution.image must pin public GHCR base image digest"
            )


def test_fetch_assets_cli_help_and_print_env_only(tmp_path):
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
    env.update(HOME=str(tmp_path), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "scripts/fetch_assets.py"),
            "--print-env-only",
            "--assets-dir",
            str(tmp_path / "assets"),
            "--tasks",
            "ptb",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert (tmp_path / "assets/env/post_training_task_b.sh").is_file()
    assert (tmp_path / "assets/env/post_training_task_n.sh").is_file()
    assert "source " in out.stdout


def test_fetch_assets_default_output_omits_source_spam(tmp_path, monkeypatch, capsys):
    from scripts import fetch_assets as fa

    xdg = tmp_path / "xdg"
    default_dir = (xdg / "rsi-compass/assets").resolve()
    monkeypatch.delenv("HYPERVOLVE_ASSETS", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    monkeypatch.setattr(fa, "download_and_extract_bundle", lambda *args, **kwargs: default_dir)

    assert fa.main(["--tasks", "proteingym"]) == 0
    captured = capsys.readouterr().out
    assert "auto-discovered" in captured
    assert "source " not in captured

    custom_dir = (tmp_path / "custom-disk").resolve()
    assert fa.main(["--tasks", "proteingym", "--assets-dir", str(custom_dir)]) == 0
    captured_custom = capsys.readouterr().out
    assert f'export HYPERVOLVE_ASSETS="{custom_dir}"' in captured_custom
    assert "source " not in captured_custom


def test_download_and_extract_bundle_reports_actionable_gated_repo_hint(tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    class FakeResponse:
        status_code = 403
        headers: dict[str, str] = {}
        request = None

    def fail_download(**kwargs):
        raise GatedRepoError("403 Forbidden", response=FakeResponse())

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail_download)
    bundle = {
        "id": "ptb_eval_tools",
        "hf_path": "ptb/eval_tools.tar.gz",
        "sha256": "0" * 64,
        "bytes": 123,
        "extract_subdir": "tasks/_eval_tools",
    }
    with pytest.raises(RuntimeError) as exc_info:
        download_and_extract_bundle(
            bundle,
            assets_dir=tmp_path / "assets",
            hf_repo="hypervolve-ai/rsi-compass-assets",
            hf_repo_type="dataset",
            hf_endpoint=None,
            keep_archives=False,
            force=True,
        )
    message = str(exc_info.value)
    assert "https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets" in message
    assert "HF_TOKEN" in message
    assert "hf auth login" in message


def test_verify_external_tasks_runs_proteingym_digest_verifier(tmp_path, monkeypatch):
    calls: list[tuple[list[str], str | None, str | None]] = []

    def fake_run(cmd, *, check, env):
        assert check is True
        calls.append(
            (list(cmd), env.get("PROTEINGYM_TASK_B_TREE"), env.get("PROTEINGYM_SHARED_MODELS"))
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assets = tmp_path / "assets"
    verify_external_tasks(assets, ["proteingym_task_b"], repo_root=ROOT)
    expected_root = (assets / "tasks/proteingym").resolve()
    expected_tree = str(expected_root / "set1")
    expected_models = str(expected_root / "models")
    assert calls == [
        (
            [
                sys.executable,
                str(ROOT / "infra/validate_tasks.py"),
                "--external",
                str(ROOT / "tasks/proteingym_task_b"),
            ],
            expected_tree,
            expected_models,
        ),
    ]


def test_safe_extract_preserves_nested_bundle_subdirs_on_parent_reextract(tmp_path):
    manifest = load_manifest(DEFAULT_MANIFEST)
    web_tree_bundle = {"id": "dualbrain_web_tree", **manifest["bundles"]["dualbrain_web_tree"]}
    assert nested_bundle_subdirs(manifest, web_tree_bundle) == (
        "assets/infer/envs/cua",
        "assets/infer/envs/ms-playwright",
    )

    parent_tar_v1 = tmp_path / "web_v1.tar.gz"
    parent_tar_v2 = tmp_path / "web_v2.tar.gz"
    child_tar = tmp_path / "cua.tar.gz"
    for archive, member_name, payload in (
        (parent_tar_v1, "README.txt", b"v1"),
        (parent_tar_v2, "README.txt", b"v2"),
        (child_tar, "bin/python", b"#!/bin/sh\n"),
    ):
        with tarfile.open(archive, "w:gz") as tar:
            info = tarfile.TarInfo(member_name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    dest = tmp_path / "assets/tasks/task_dualbrain_harness_web"
    nested_rel = ("assets/infer/envs/cua", "assets/infer/envs/ms-playwright")
    safe_extract_tar_gz(parent_tar_v1, dest, preserve_subdirs=nested_rel)
    cua_dir = dest / "assets/infer/envs/cua"
    safe_extract_tar_gz(child_tar, cua_dir)
    # Mirror published 0555 read-only permissions on the nested runtime dir.
    os.chmod(cua_dir, 0o555)
    try:
        safe_extract_tar_gz(parent_tar_v2, dest, preserve_subdirs=nested_rel)
        assert (dest / "README.txt").read_bytes() == b"v2"
        assert (cua_dir / "bin/python").read_bytes() == b"#!/bin/sh\n"
        assert (cua_dir.stat().st_mode & 0o777) == 0o555
    finally:
        if cua_dir.exists():
            os.chmod(cua_dir, 0o755)
