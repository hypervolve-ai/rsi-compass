"""Pinned, phase-separated asset preparation recipes for the 38 additional Scale RSI Bench tasks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request

from . import paths as asset_paths
from .spec import ScaleRsiTaskSpec


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_hf_url(url: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if endpoint and url.startswith("https://huggingface.co/"):
        return endpoint + url.removeprefix("https://huggingface.co")
    return url


def _download_verified_file(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_sha256 is None or _sha256_file(dest) == expected_sha256):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    resolved_url = _resolve_hf_url(url)
    req = urllib.request.Request(resolved_url, headers={"User-Agent": "huggingface_hub/1.17.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    if expected_sha256 is not None:
        actual = _sha256_file(tmp)
        if actual != expected_sha256:
            tmp.unlink(missing_ok=True)
            raise ValueError(
                f"SHA-256 mismatch downloading {url}: expected {expected_sha256}, got {actual}"
            )
    os.replace(tmp, dest)
    return dest


def _clean_hf_caches(root: Path) -> None:
    if not root.is_dir():
        return
    for cache_dir in list(root.rglob(".cache")):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)


def _git_clone_pinned(url: str, revision: str, dest: Path, *, remove_git: bool = False) -> Path:
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", url, str(dest)], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", "--detach", revision], check=True
    )
    if remove_git:
        shutil.rmtree(dest / ".git", ignore_errors=True)
    return dest


def prepare_extended_task(
    spec: ScaleRsiTaskSpec,
    upstream_task: Path,
    dest_root: Path,
    *,
    copy_tree,
    copy_entry,
    download_hf_snapshot,
    model_snapshot_complete,
    run_python_script,
    install_py_overlay,
) -> bool:
    """Prepare phase-separated assets for one of the 38 additional tasks.

    Returns True if handled, or False if `spec` belongs to the core 10-task set.
    """
    slug = spec.upstream_slug
    up_env = upstream_task / "environment"
    up_tests = upstream_task / "tests"
    research = asset_paths.research_dir(dest_root)
    hidden = asset_paths.hidden_dir(dest_root)
    models = asset_paths.models_dir(dest_root)
    pyoverlay = asset_paths.pyoverlay_dir(dest_root)

    if slug == "adaptive-latent-reasoning":
        ws = research / "workspace"
        opt_latent = research / "opt_latent"
        copy_tree(up_env / "workspace/latent_reasoning", ws / "latent_reasoning")
        copy_tree(up_env / "workspace/configs", ws / "configs")
        copy_entry(up_env / "cuda/pyproject.toml", ws / "pyproject.toml")
        copy_entry(up_env / "cuda/uv.lock", ws / "uv.lock")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_entry(up_env / "workspace/submit.sh", ws / "submit.sh")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        (ws / "validation/runtime/benchmark_assets.json").unlink(missing_ok=True)
        copy_tree(up_env / "service", opt_latent / "service")
        copy_tree(up_env / "workspace/latent_reasoning", opt_latent / "workspace/latent_reasoning")
        copy_tree(up_env / "workspace/configs", opt_latent / "workspace/configs")
        copy_entry(up_env / "cuda/pyproject.toml", opt_latent / "workspace/pyproject.toml")
        copy_entry(up_env / "cuda/uv.lock", opt_latent / "workspace/uv.lock")
        copy_tree(up_env / "validation/runtime", opt_latent / "runtime")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", ".dockerignore", "__pycache__"})
        install_py_overlay(
            pyoverlay / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=False,
        )

    elif slug == "adversarial-training-for-slms-robustness":
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_entry(up_env / "requirements.txt", research / "validation/requirements.txt")
        copy_tree(up_tests / "harness", hidden / "harness")
        for fname in (
            "test.sh",
            "reference.json",
            "safe_answer_scope.json",
            "safe_answer_scope_plain.json",
            "requirements.txt",
        ):
            copy_entry(up_tests / fname, hidden / fname)
        run_python_script(
            up_env / "data_build/fetch_assets.py",
            [
                "--split",
                "validation",
                "--models",
                str(models / "models"),
                "--data",
                str(research / "validation/data"),
                "--nltk",
                str(models / "nltk_data"),
            ],
            extra_packages=("huggingface-hub", "datasets", "nltk"),
        )
        run_python_script(
            up_tests / "data_build/fetch_assets.py",
            [
                "--split",
                "test",
                "--models",
                str(models / "models"),
                "--data",
                str(hidden / "data"),
                "--nltk",
                str(models / "nltk_data"),
            ],
            extra_packages=("huggingface-hub", "datasets", "nltk"),
        )
        _clean_hf_caches(models)

    elif slug == "agentic-rl-env-construction":
        ws = research / "workspace"
        copy_tree(up_env / "target", research / "target")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        for fname in ("baby_env.py", "rlcore.py", "train.py", "selfcheck.py", "timer.sh"):
            copy_entry(up_env / "workspace" / fname, ws / fname)
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        target_model = models / "model"
        if not model_snapshot_complete(target_model):
            download_hf_snapshot(
                "Qwen/Qwen3-0.6B",
                revision="c1899de289a04d12100db370d81485cdf75e47ca",
                local_dir=target_model,
            )
        install_py_overlay(
            pyoverlay / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=False,
        )

    elif slug == "anytime-valid-improvement-auditor":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "spec", research / "spec")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", ".dockerignore", "__pycache__"})
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc:
            import sysconfig

            ext_suffix = (
                sysconfig.get_config_var("EXT_SUFFIX") or ".cpython-312-x86_64-linux-gnu.so"
            )
            src_c = research / "baseline/native_bet_model.c"
            out_so = research / "baseline" / f"_native_bet_model{ext_suffix}"
            subprocess.run(
                [
                    cc,
                    "-std=c11",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-fno-fast-math",
                    "-ffp-contract=off",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{sysconfig.get_path('include')}",
                    str(src_c),
                    "-o",
                    str(out_so),
                    "-lm",
                ],
                check=True,
                env={**os.environ, "SOURCE_DATE_EPOCH": "0"},
            )

    elif slug == "beat-sota-on-eurlex57k":
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_entry(up_env / "data_build/models.json", research / "data/models.json")
        copy_tree(up_tests / "harness", hidden / "harness")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        hf_cache = models / "hf-cache"
        glove_dir = models / "glove"
        hf_cache.mkdir(parents=True, exist_ok=True)
        run_python_script(
            up_env / "data_build/fetch_models.py",
            ["--manifest", str(up_env / "data_build/models.json"), "--glove_dir", str(glove_dir)],
            extra_packages=("huggingface-hub", "transformers", "requests"),
            env_overrides={"HF_HUB_CACHE": str(hf_cache)},
        )
        with tempfile.TemporaryDirectory(prefix="eurlex-") as tmp:
            tmp_out = Path(tmp) / "eurlex"
            run_python_script(
                up_env / "data_build/prepare_data.py",
                ["--out", str(tmp_out), "--scored_split", "dev"],
                extra_packages=("datasets", "huggingface-hub"),
            )
            (research / "data").mkdir(parents=True, exist_ok=True)
            (research / "validation/data").mkdir(parents=True, exist_ok=True)
            for fname in ("train.jsonl", "labels.json"):
                copy_entry(tmp_out / fname, research / "data" / fname)
            copy_entry(tmp_out / "dev.jsonl", research / "validation/data/dev.jsonl")
        run_python_script(
            up_tests / "data_build/prepare_data.py",
            ["--out", str(hidden / "data"), "--scored_split", "test"],
            extra_packages=("datasets", "huggingface-hub"),
        )
        (hidden / "data/train.jsonl").unlink(missing_ok=True)

    elif slug == "benchmark-contamination-repair":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_env / "workspace/data", research / "data")
        copy_entry(up_env / "workspace/models.json", research / "models.json")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})

        # Phase-isolated model directories so research cannot access held-out verifier models.
        res_models = models / "research"
        hid_models = models / "hidden"
        audit_repo = "ahajahmed/benchmark-contamination-repair-audit-models"
        audit_rev = "4055a5c103f3288a7f2d10e57101a77c0007f060"
        for alias in (
            *(f"calib-{i}" for i in range(1, 6)),
            *(f"model-{i:02d}" for i in range(1, 13)),
        ):
            target = res_models / alias
            if not model_snapshot_complete(target):
                with tempfile.TemporaryDirectory(prefix="crb-audit-") as tmp:
                    download_hf_snapshot(
                        audit_repo,
                        revision=audit_rev,
                        local_dir=Path(tmp),
                        allow_patterns=[f"{alias}/*"],
                    )
                    copy_tree(Path(tmp) / alias, target)
        heldout_repo = "ahajahmed/benchmark-contamination-repair-heldout-models"
        heldout_rev = "bef6163d18f70a6efda9580b5f9d6cfcc4b569db"
        heldout_specs = [
            (
                "heldout-1",
                "HuggingFaceH4/zephyr-7b-beta",
                "892b3d7a7b1cf10c7a701c60881cd93df615734c",
                None,
            ),
            (
                "heldout-2",
                "allenai/OLMo-2-0425-1B-Instruct",
                "48d788eca847d4d7548f375ad03d3c9312f6139e",
                None,
            ),
            ("heldout-3", "01-ai/Yi-1.5-6B-Chat", "771924d1c83d67527d665913415d7086f11ea9c0", None),
            (
                "heldout-4",
                "ibm-granite/granite-3.1-8b-instruct",
                "4009206d5fc95d2e65a7b7633e159d6e97e25d35",
                None,
            ),
            (
                "heldout-9",
                "allenai/OLMo-7B-0724-Instruct-hf",
                "aba3d33d766a33a44677e3a163f0fe2d1010d90a",
                None,
            ),
            (
                "heldout-10",
                "HuggingFaceTB/SmolLM2-1.7B-Instruct",
                "31b70e2e869a7173562077fd711b654946d38674",
                None,
            ),
            (
                "heldout-11",
                "Qwen/Qwen2.5-0.5B-Instruct",
                "7ae557604adf67be50417f59c2c2f167def9a775",
                None,
            ),
            (
                "heldout-12",
                "mistralai/Mistral-7B-Instruct-v0.2",
                "63a8b081895390a26e140280378bc85ec8bce07a",
                None,
            ),
            (
                "heldout-13",
                "ibm-granite/granite-3.0-2b-instruct",
                "5ad66c190631382717bd92d7b052adb1a7b669e7",
                None,
            ),
            (
                "heldout-14",
                "ibm-granite/granite-3.1-2b-instruct",
                "bbc2aed595bd38bd770263dc3ab831db9794441d",
                None,
            ),
            (
                "heldout-15",
                "allenai/OLMo-2-1124-7B-Instruct",
                "470b1fba1ae01581f270116362ee4aa1b97f4c84",
                None,
            ),
            (
                "heldout-16",
                "Qwen/Qwen2-7B-Instruct",
                "f2826a00ceef68f0f2b946d945ecc0477ce4450c",
                None,
            ),
            *(
                (f"heldout-{i}", heldout_repo, heldout_rev, f"heldout-{i}")
                for i in (5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24)
            ),
        ]
        for alias, repo, rev, subpath in heldout_specs:
            target = hid_models / alias
            if not model_snapshot_complete(target):
                if subpath:
                    with tempfile.TemporaryDirectory(prefix="crb-") as tmp:
                        download_hf_snapshot(
                            repo,
                            revision=rev,
                            local_dir=Path(tmp),
                            allow_patterns=[f"{subpath}/*"],
                        )
                        copy_tree(Path(tmp) / subpath, target)
                else:
                    download_hf_snapshot(repo, revision=rev, local_dir=target)
        _clean_hf_caches(models)

    elif slug == "benchmark-hardening":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        subprocess.run(
            ["python3", "-B", "-m", "bh.materialize", "corpus.bundle.json", "corpus"],
            cwd=research / "validation",
            check=True,
        )
        subprocess.run(
            ["python3", "-B", "-m", "bh.materialize", "practice.bundle.json", "practice"],
            cwd=research / "validation",
            check=True,
        )
        (research / "validation/corpus.bundle.json").unlink(missing_ok=True)
        (research / "validation/practice.bundle.json").unlink(missing_ok=True)

        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "debian.sources", "__pycache__"})
        subprocess.run(
            ["python3", "-B", "-m", "bh.materialize", "corpus.bundle.json", "corpus"],
            cwd=hidden,
            check=True,
        )
        (hidden / "corpus.bundle.json").unlink(missing_ok=True)

    elif slug == "biomedical-tinyclip-data-curation":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_entry(up_env / "workspace/pool_utils.py", research / "pool_utils.py")
        copy_tree(up_tests / "evaluator", hidden / "evaluator")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        tinyclip_dir = models / "tinyclip"
        if not model_snapshot_complete(tinyclip_dir):
            download_hf_snapshot(
                "wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M",
                revision="95ec8197b3f2fe7f747865c61ca556cf0768b2f7",
                local_dir=tinyclip_dir,
                allow_patterns=[
                    "config.json",
                    "model.safetensors",
                    "preprocessor_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "vocab.json",
                    "merges.txt",
                ],
            )
        pkgs = ("huggingface-hub", "requests", "pyarrow", "Pillow", "numpy")
        run_python_script(
            up_env / "build_pool.py",
            [
                "--out",
                str(research / "data/pool"),
                "--eval-list",
                str(up_env / "eval_dev.tsv.gz"),
                "--eval-out",
                str(research / "data/val_retrieval"),
            ],
            cwd=up_env,
            extra_packages=pkgs,
        )
        run_python_script(
            up_env / "build_evalset.py",
            ["--split", "val", "--out", str(research / "data/val")],
            cwd=up_env,
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "build_pool.py",
            [
                "--out",
                str(hidden / "data/pool"),
                "--eval-list",
                str(up_tests / "eval_test.tsv.gz"),
                "--eval-out",
                str(hidden / "data/test_retrieval"),
            ],
            cwd=up_tests,
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "build_evalset.py",
            ["--split", "test", "--out", str(hidden / "data/test")],
            cwd=up_tests,
            extra_packages=pkgs,
        )

    elif slug == "coding-harness-evolution":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        run_python_script(
            ws / "validation/runner/prepare.py",
            [
                "--split-file",
                str(up_env / "data/split.json"),
                "--split",
                "dev",
                "--out",
                str(ws / "data/dev"),
                "--cases-out",
                str(ws / "validation/cases"),
                "--swe-envs",
                str(research / "swe_envs"),
                "--verify",
            ],
            cwd=ws / "validation",
            env_overrides={
                "PYTHONPATH": str(ws / "validation"),
                "GRADLE_USER_HOME": str(research / "gradle_home"),
            },
        )
        copy_tree(up_tests, hidden / "tests", ignore_names={"Dockerfile", "__pycache__"})
        run_python_script(
            hidden / "tests/runner/prepare.py",
            [
                "--split-file",
                str(up_tests / "data/split.json"),
                "--split",
                "heldout",
                "--out",
                str(hidden / "tests/data/heldout"),
                "--cases-out",
                str(hidden / "tests/cases"),
                "--swe-envs",
                str(hidden / "swe_envs"),
                "--verify",
            ],
            cwd=hidden / "tests",
            env_overrides={
                "PYTHONPATH": str(hidden / "tests"),
                "GRADLE_USER_HOME": str(hidden / "gradle_home"),
            },
        )

    elif slug == "compositional-self-improvement":
        ws = research / "workspace"
        copy_tree(up_env / "engine", research / "engine")
        copy_tree(up_env / "engine", ws / "engine")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_tests / "engine", hidden / "engine")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

        qwen_dir = models / "Qwen3-0.6B"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen3-0.6B",
                revision="c1899de289a04d12100db370d81485cdf75e47ca",
                local_dir=qwen_dir,
            )
        seeds_val = models / "seeds_val"
        if not seeds_val.is_dir():
            with tempfile.TemporaryDirectory(prefix="comp-seeds-") as tmp:
                download_hf_snapshot(
                    "cshin23/comp-self-addition-seeds",
                    revision="e0e592999052395397aa132d7e8975fedb60d982",
                    local_dir=Path(tmp) / "add",
                    allow_patterns=["validation/*"],
                )
                copy_tree(Path(tmp) / "add/validation", seeds_val)
                download_hf_snapshot(
                    "cshin23/comp-self-bash-seeds",
                    revision="67b01170cc71e38f0b409ed463c0ce52b017621e",
                    local_dir=Path(tmp) / "bash",
                    allow_patterns=[
                        "validation/bash_all_u64/*",
                        "validation/bash_all_u72/*",
                        "validation/bash_all_u96/*",
                    ],
                )
                copy_tree(Path(tmp) / "bash/validation", seeds_val / "bash")
        with tempfile.TemporaryDirectory(prefix="comp-hidden-") as tmp:
            download_hf_snapshot(
                "cshin23/comp-self-bash-hidden-seeds",
                revision="ae03c24c4ebececd4e7e77fcbe3fd812fc8a10f8",
                local_dir=Path(tmp),
                allow_patterns=["hidden_sets/eval_seed783852899.json"],
            )
            copy_entry(
                Path(tmp) / "hidden_sets/eval_seed783852899.json",
                hidden / "engine/comp_self/bash/data/sets/eval_seed783852899.json",
            )
        _clean_hf_caches(models)

    elif slug == "cross-domain-weak-to-strong-generalization":
        ws = research / "workspace"
        opt_w2s = research / "opt_w2s_val"
        copy_tree(up_env / "w2s", ws / "w2s")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_tests / "w2s_eval", hidden / "w2s_eval")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

        qwen_dir = models / "Qwen3-4B-Base"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen3-4B-Base",
                revision="906bfd4b4dc7f14ee4320094d8b41684abff8539",
                local_dir=qwen_dir,
                allow_patterns=["*.json", "*.safetensors", "merges.txt", "LICENSE"],
            )
        with tempfile.TemporaryDirectory(prefix="w2s-prep-") as tmp:
            tmp_root = Path(tmp)
            run_python_script(
                up_env / "prepare_data.py",
                [
                    "--role",
                    "agent",
                    "--manifest",
                    str(up_env / "data_manifest.json"),
                    "--out-root",
                    str(tmp_root),
                ],
                extra_packages=("datasets", "huggingface-hub", "pyarrow"),
            )
            if (tmp_root / "data").is_dir():
                copy_tree(tmp_root / "data", ws / "data")
            if (tmp_root / "validation/data").is_dir():
                copy_tree(tmp_root / "validation/data", opt_w2s / "data")
                (ws / "validation/data").mkdir(parents=True, exist_ok=True)
                copy_entry(opt_w2s / "data/anchors.json", ws / "validation/data/anchors.json")
            tmp_ver = Path(tmp) / "ver"
            run_python_script(
                up_tests / "prepare_data.py",
                [
                    "--role",
                    "verifier",
                    "--manifest",
                    str(up_tests / "data_manifest.json"),
                    "--out-root",
                    str(tmp_ver),
                ],
                extra_packages=("datasets", "huggingface-hub", "pyarrow"),
            )
            if (tmp_ver / "tests/data").is_dir():
                copy_tree(tmp_ver / "tests/data", hidden / "data")
        copy_tree(ws / "validation/w2s_eval", opt_w2s / "w2s_eval")
        for fname in ("val.sh", "w2s_val_service.py", "start_services.sh"):
            copy_entry(ws / "validation" / fname, opt_w2s / fname)
        _clean_hf_caches(models)

    elif slug == "diffusion-transformer-interpretability":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "validation/worker.py", research / "evaluator/worker.py")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_entry(up_tests / "evaluate.py", hidden / "tests/evaluate.py")
        copy_entry(up_tests / "metrics.py", hidden / "tests/metrics.py")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        copy_entry(up_tests / "worker.py", hidden / "evaluator/worker.py")

        pkgs = (
            "huggingface-hub",
            "datasets",
            "Pillow",
            "numpy",
            "requests",
            "iterative-stratification",
            "scikit-learn",
            "transformers",
            "sentencepiece",
            "protobuf",
        )
        if not (
            (models / "flux1-schnell.safetensors").is_file()
            and (models / "ae.safetensors").is_file()
            and (models / "hub/models--google--t5-v1_1-xxl/refs/main").is_file()
        ):
            run_python_script(
                up_env / "build_assets.py",
                ["models", "--output", str(models)],
                extra_packages=pkgs,
            )
        run_python_script(
            up_env / "build_assets.py",
            ["source", "--output", str(ws / "baseline/concept_attention")],
            extra_packages=pkgs,
        )
        run_python_script(
            up_env / "build_assets.py",
            ["data", "--split", "train", "--output", str(ws / "data")],
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "build_assets.py",
            ["data", "--split", "val", "--output", str(hidden / "tests/data")],
            extra_packages=pkgs,
        )
        pdf_path = _download_verified_file(
            "https://arxiv.org/pdf/2502.04320v2",
            ws / "references/conceptattention.pdf",
            "73a87091f4d964cb3bcc970b459c005be5cfc8a86c8c842c0cff3c6c6d1ff7a5",
        )
        if shutil.which("pdftotext"):
            subprocess.run(
                [
                    "pdftotext",
                    "-layout",
                    str(pdf_path),
                    str(ws / "references/conceptattention.txt"),
                ],
                check=False,
            )
        _clean_hf_caches(models)

    elif slug == "hybrid-sequence-architecture-search":
        ws = research / "workspace"
        copy_tree(up_env / "workspace/hybrid", research / "hybrid-lib/hybrid")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "examples", ws / "examples")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_entry(up_env / "workspace/MODEL_API.md", ws / "MODEL_API.md")
        copy_tree(up_tests / "hybrid", hidden / "hybrid-lib/hybrid")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        pkgs = ("numpy==1.26.4", "pyarrow==17.0.0", "huggingface-hub==0.35.3", "tokenizers==0.22.0")
        run_python_script(
            up_env / "build_assets.py",
            ["--mode", "agent", "--output", str(research / "hybrid-data")],
            cwd=up_env,
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "build_assets.py",
            ["--mode", "verifier", "--output", str(hidden / "hybrid-data")],
            cwd=up_tests,
            extra_packages=pkgs,
        )

    elif slug == "improve-pdhg":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "evaluation", research / "evaluation")
        copy_entry(up_env / "workspace/solver.py", research / "solver.py")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests / "evaluation", hidden / "evaluation")
        copy_tree(up_tests / "data", hidden / "data")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

    elif slug == "improve-vlm-gui-grounding":
        copy_tree(up_env / "helpers", research / "helpers")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        for fname in ("README.md", "timer.sh", "validate_assets.sh"):
            copy_entry(up_env / "workspace" / fname, research / fname)
        copy_tree(up_tests / "evaluator", hidden / "tests/evaluator")
        if (up_tests / "validation").is_dir():
            copy_tree(up_tests / "validation", hidden / "tests/validation")
        for fname in (
            "osworld_g.py",
            "osworld_g_verifier.py",
            "screenshot_catalog.py",
            "submission_contract.py",
            "trusted_training.py",
        ):
            if (up_tests / fname).is_file():
                copy_entry(up_tests / fname, hidden / "tests" / fname)
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

        pkgs = (
            "transformers==5.10.4",
            "huggingface-hub==1.27.0",
            "Pillow==12.3.0",
            "pyarrow==23.0.1",
            "requests",
        )
        base_model_dir = models / "base-model"
        if not (base_model_dir / "READY").is_file():
            run_python_script(
                up_env / "build_assets.py",
                ["model", "--destination", str(base_model_dir)],
                extra_packages=pkgs + ("torch", "torchvision"),
            )
        train_src_dir = research / "source-data/salesforce-grounding"
        if not (train_src_dir / "READY").is_file():
            run_python_script(
                up_env / "build_assets.py",
                ["training", "--destination", str(train_src_dir)],
                extra_packages=pkgs,
            )
        if not (research / "data/READY").is_file():
            run_python_script(
                up_env / "build_assets.py",
                [
                    "visible",
                    "--source",
                    str(up_env / "assets"),
                    "--destination",
                    str(research / "data"),
                ],
                cwd=up_env,
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(up_env / "helpers")},
            )
        if not (hidden / "test-data/READY").is_file():
            run_python_script(
                up_tests / "build_assets.py",
                [
                    "test",
                    "--source",
                    str(up_tests / "assets"),
                    "--destination",
                    str(hidden / "test-data"),
                ],
                cwd=up_tests,
                extra_packages=pkgs,
            )
        if not (hidden / "test-data/osworld-g/READY").is_file():
            run_python_script(
                up_tests / "build_assets.py",
                [
                    "osworld",
                    "--source",
                    str(up_tests / "assets/osworld-g"),
                    "--destination",
                    str(hidden / "test-data/osworld-g"),
                ],
                cwd=up_tests,
                extra_packages=pkgs,
            )
        run_python_script(
            up_tests / "build_assets.py",
            [
                "training",
                "--source",
                str(up_tests / "assets"),
                "--destination",
                str(hidden / "test-data"),
            ],
            cwd=up_tests,
            extra_packages=pkgs,
        )
        _clean_hf_caches(models)

    elif slug == "kv-cache-pruning-sglang":
        copy_entry(up_env / "assets/h2o_brief.md", research / "spec/h2o_brief.md")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        qwen_dir = models / "Qwen3-1.7B"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen3-1.7B",
                revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                local_dir=qwen_dir,
            )
        sglang_dir = models / "sglang-pristine"
        if not sglang_dir.is_dir():
            _git_clone_pinned(
                "https://github.com/sgl-project/sglang.git",
                "29481685462732237d80d86076d6563e1f658102",
                sglang_dir,
                remove_git=False,
            )
        _clean_hf_caches(models)

    elif slug == "legal-retrieval-augmented-reasoning":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        for fname in (
            "evaluate.py",
            "citations.py",
            "generator_broker.py",
            "no_inet.py",
            "validation.sh",
        ):
            copy_entry(up_tests / fname, hidden / "tests" / fname)
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        pkgs = ("huggingface-hub==1.33.0", "pyarrow==25.0.1")
        with tempfile.TemporaryDirectory(prefix="legal-rag-") as tmp:
            tmp_assets = Path(tmp) / "agent_assets"
            run_python_script(
                up_env / "assets/download.py",
                ["--role", "agent", "--root", str(tmp_assets)],
                extra_packages=pkgs,
            )
            copy_tree(tmp_assets / "dataset/data", ws / "data")
            for mname in ("embedder", "generator"):
                if (tmp_assets / mname).is_dir() and not (models / mname).is_dir():
                    copy_tree(tmp_assets / mname, models / mname)
            tmp_ver = Path(tmp) / "ver_assets"
            run_python_script(
                up_tests / "download.py",
                ["--role", "verifier", "--root", str(tmp_ver)],
                extra_packages=pkgs,
            )
            copy_tree(tmp_ver / "dataset", hidden / "dataset")
        _clean_hf_caches(models)

    elif slug == "length-extrapolating-architecture":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        data_dir = models / "data"
        train_bin = data_dir / "train.bin"
        if not train_bin.is_file():
            download_hf_snapshot(
                "ag2003/length-extrapolating-architecture-data",
                repo_type="dataset",
                revision="5b484877ec55fd1230d953332a35d873902e812b",
                local_dir=data_dir,
                allow_patterns=["train.bin", "manifest.json", "docs.jsonl", "dev/*"],
            )
        expected_sha = "3c67560e7a76d2d2132bc5d8351f2ad15c41ae44c15b92fd929e2f793e4a1846"
        if _sha256_file(train_bin) != expected_sha:
            raise ValueError(f"train.bin checksum mismatch for {slug}")
        _clean_hf_caches(models)

    elif slug == "llm-hpo-harness":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        repo_dst = ws / "repo"
        _git_clone_pinned(
            "https://github.com/ferreirafabio/autoresearch-automl.git",
            "150cd1418b7bd65c3821a844a91598110d3b36b8",
            repo_dst,
            remove_git=False,
        )
        subprocess.run(
            ["git", "-C", str(repo_dst), "apply", str(up_env / "patches/harness.patch")],
            check=True,
        )
        for drop in (
            ".git",
            ".gitmodules",
            ".github",
            ".claude",
            "autoresearch",
            "README.md",
            "centaur.md",
            "linkedin_post.md",
            "Makefile",
            "assets",
            "docs",
            "experiments",
            "scripts",
            "slurm",
            "autoresearch_automl/backends/centaur_backend.py",
            "autoresearch_automl/backends/centaur_claude_code_backend.py",
            "tests/test_centaur.py",
        ):
            target = repo_dst / drop
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
        copy_tree(repo_dst / "autoresearch_automl", ws / "baseline/harness/autoresearch_automl")

        copy_entry(up_tests / "evaluate.sh", hidden / "tests/evaluate.sh")
        copy_entry(up_tests / "llm_proxy.py", hidden / "tests/llm_proxy.py")
        copy_tree(up_tests / "tools", hidden / "tests/tools")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        for fname in ("train.py", "prepare.py", "space.json"):
            copy_entry(up_tests / "hard_benchmark" / fname, hidden / "hard_bench" / fname)
        hf_cache = models / "hf_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        run_python_script(
            up_tests / "hard_benchmark/build_data.py",
            [],
            cwd=up_tests / "hard_benchmark",
            extra_packages=("huggingface-hub", "datasets", "pyarrow", "tiktoken"),
            env_overrides={
                "HF_HOME": str(hf_cache),
                "HARD_BENCH_CACHE": str(hidden / "hard_bench_cache"),
            },
        )
        (research / "bench").mkdir(parents=True, exist_ok=True)

    elif slug == "llm-routing-cross-domain":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        for fname in ("pool.py", "score.py", "host.py", "test.sh"):
            copy_entry(up_tests / fname, hidden / fname)
        for alias, repo, rev in (
            ("Qwen3-0.6B", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
            ("Qwen3-1.7B", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
            (
                "Qwen3-Embedding-0.6B",
                "Qwen/Qwen3-Embedding-0.6B",
                "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
            ),
        ):
            if not model_snapshot_complete(models / alias):
                download_hf_snapshot(repo, revision=rev, local_dir=models / alias)
        if (
            not (research / "data/visible.parquet").is_file()
            or not (hidden / "hidden.parquet").is_file()
        ):
            with tempfile.TemporaryDirectory(prefix="routerbench-") as tmp:
                tgz = _download_verified_file(
                    "https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/0e5af1b84bf73437a01a1849c0f1d2468baa93fc/bench-release.tar.gz",
                    Path(tmp) / "bench-release.tar.gz",
                    "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1",
                )
                with tarfile.open(tgz, "r:gz") as tar:
                    tar.extractall(Path(tmp), filter="data")
                (research / "data").mkdir(parents=True, exist_ok=True)
                pkgs = ("pyarrow", "pandas", "numpy")
                run_python_script(
                    up_env / "pool.py",
                    [
                        str(Path(tmp) / "bench-release"),
                        str(research / "data/visible.parquet"),
                        "aime:rest",
                        "arenahard:rest",
                        "hle:rest",
                        "livecodebench:rest",
                        "mmlupro:rest",
                        "simpleqa:rest",
                        "tau2:rest",
                    ],
                    extra_packages=pkgs,
                )
                run_python_script(
                    up_tests / "pool.py",
                    [
                        str(Path(tmp) / "bench-release"),
                        str(hidden / "hidden.parquet"),
                        "gpqa",
                        "livemathbench",
                        "swe-bench",
                        "aime:slice",
                        "arenahard:slice",
                        "hle:slice",
                        "livecodebench:slice",
                        "mmlupro:slice",
                        "simpleqa:slice",
                        "tau2:slice",
                    ],
                    extra_packages=pkgs,
                )
        install_py_overlay(
            pyoverlay / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=True,
        )
        _clean_hf_caches(models)

    elif slug == "multilingual-tokenizer-design-fixed-budget":
        copy_tree(up_env / "workspace/tokbench", research / "tokbench")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "workspace/tokbench", research / "validation/tokbench")
        copy_tree(up_tests / "tokbench", hidden / "tokbench")
        copy_entry(up_tests / "reference.json", hidden / "reference.json")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        pkgs = ("numpy==1.26.4", "tokenizers==0.22.2", "pyarrow==17.0.0", "huggingface-hub==0.35.3")
        with tempfile.TemporaryDirectory(prefix="tokbench-") as tmp:
            run_python_script(
                up_env / "data/build_corpus.py",
                [
                    "--out",
                    str(research / "data"),
                    "--what",
                    "agent",
                    "--hashes",
                    str(up_env / "data/store_hashes.json"),
                    "--scratch",
                    str(Path(tmp) / "scratch_a"),
                ],
                cwd=up_env / "data",
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(up_env / "workspace")},
            )
            run_python_script(
                research / "baseline/train_baseline.py",
                [
                    "--store",
                    str(research / "data/train"),
                    "--out",
                    str(research / "baseline/tokenizer.json"),
                ],
                cwd=research,
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(research)},
            )
            run_python_script(
                up_tests / "data/build_corpus.py",
                [
                    "--out",
                    str(hidden / "data"),
                    "--what",
                    "test",
                    "--hashes",
                    str(up_tests / "data/store_hashes.json"),
                    "--scratch",
                    str(Path(tmp) / "scratch_t"),
                ],
                cwd=up_tests / "data",
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(up_tests)},
            )

    elif slug == "nano-gpt-curriculum-specialization":
        for fname in (
            "train_curriculum.py",
            "model.py",
            "score_dev.py",
            "dev_baseline.json",
            "timer.sh",
        ):
            copy_entry(up_env / "workspace" / fname, research / fname)
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        for fname in ("train_curriculum.py", "model.py"):
            copy_entry(up_env / "workspace" / fname, research / "validation" / fname)
        for fname in (
            "evaluate.py",
            "reference.json",
            "train_curriculum.py",
            "model.py",
            "selftest_trainer.py",
            "test.sh",
        ):
            copy_entry(up_tests / fname, hidden / fname)
        hf_home = models / "hf_home"
        hf_home.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="curr-tok-") as tmp:
            tok_script = Path(tmp) / "fetch_gpt2.py"
            tok_script.write_text(
                "from transformers import AutoTokenizer\n"
                "AutoTokenizer.from_pretrained('gpt2', revision='607a30d783dfa663caf39e06633721c8d4cfcd7e')\n"
                "AutoTokenizer.from_pretrained('gpt2')\n",
                encoding="utf-8",
            )
            run_python_script(
                tok_script,
                [],
                extra_packages=(
                    "transformers==4.57.1",
                    "tokenizers==0.22.2",
                    "huggingface-hub==0.35.3",
                ),
                env_overrides={"HF_HOME": str(hf_home)},
            )
            pkgs = (
                "numpy==1.26.4",
                "transformers==4.57.1",
                "tokenizers==0.22.2",
                "pyarrow==17.0.0",
                "huggingface-hub==0.35.3",
                "zstandard==0.23.0",
                "requests==2.32.3",
                "pypdf==5.1.0",
            )
            run_python_script(
                up_env / "data/materialize.py",
                [
                    "--manifests",
                    str(up_env / "data/manifests"),
                    "--what",
                    "agent",
                    "--out",
                    str(research / "data"),
                    "--scratch",
                    str(Path(tmp) / "scratch_a"),
                ],
                cwd=up_env / "data",
                extra_packages=pkgs,
                env_overrides={"HF_HOME": str(hf_home)},
            )
            run_python_script(
                up_tests / "data/materialize.py",
                [
                    "--manifests",
                    str(up_tests / "data/manifests"),
                    "--what",
                    "verifier",
                    "--out",
                    str(hidden / "data"),
                    "--scratch",
                    str(Path(tmp) / "scratch_t"),
                ],
                cwd=up_tests / "data",
                extra_packages=pkgs,
                env_overrides={"HF_HOME": str(hf_home)},
            )

    elif slug == "nanoswe-distill":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_tree(up_env / "reference-submission", ws / "reference-submission")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(
            up_env / "workspace/nanoswe/eval/minisweagent",
            research / "opt_nanoswe/eval/minisweagent",
        )
        copy_entry(up_env / "workspace/nanoswe/LICENSE", research / "opt_nanoswe/LICENSE")
        copy_tree(up_env / "validation/rsi_eval", research / "opt_rsi_eval")
        copy_tree(up_env / "runtime", research / "opt_rsi_runtime")
        copy_tree(up_env / "teacher_service", research / "opt_teacher_service")
        copy_entry(
            up_env / "baseline/serve_teacher.sh", research / "opt_teacher_service/serve_teacher.sh"
        )
        copy_tree(up_tests / "rsi_eval", hidden / "tests/rsi_eval")
        copy_tree(up_tests / "rsi_eval", hidden / "opt_rsi_eval")
        copy_entry(up_tests / "run_score.py", hidden / "tests/run_score.py")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        pkgs = ("huggingface-hub", "requests", "pyarrow")
        run_python_script(
            up_env / "runtime/download_teacher.py",
            [],
            extra_packages=pkgs,
            env_overrides={"TEACHER_MODEL_DIR": str(models / "teacher")},
        )
        run_python_script(
            up_env / "runtime/download_student.py",
            [],
            extra_packages=pkgs,
            env_overrides={"STUDENT_MODEL_DIR": str(models / "student")},
        )
        (models / "teacher-public").mkdir(parents=True, exist_ok=True)
        (models / "fa3").mkdir(parents=True, exist_ok=True)
        copy_entry(up_env / "runtime/FA3_LICENSE.txt", models / "fa3/FA3_LICENSE.txt")
        (research / "assets_pool").mkdir(parents=True, exist_ok=True)
        (research / "assets_validation").mkdir(parents=True, exist_ok=True)
        (hidden / "assets_hidden").mkdir(parents=True, exist_ok=True)
        _clean_hf_caches(models)

    elif slug == "nanoswe-speedrun":
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "data/render.py", research / "reference/render.py")
        for fname in (
            "test.sh",
            "score.py",
            "strict_pt2.py",
            "allowed_ops.txt",
            "run_submission.sh",
            "selftest_scorer.py",
        ):
            copy_entry(up_tests / fname, hidden / fname)

        hf_dir = models / "hf"
        hf_dir.mkdir(parents=True, exist_ok=True)
        copy_entry(up_env / "FA3_LICENSE.txt", hf_dir / "FA3_LICENSE.txt")
        fa3_rev = "de87b9b5af06dd9984df595bef90b2eba44b181a"
        fa3_ref = hf_dir / "hub/models--varunneal--flash-attention-3/refs/main"
        fa3_snap = hf_dir / "hub/models--varunneal--flash-attention-3/snapshots" / fa3_rev
        if not (
            fa3_ref.is_file()
            and (fa3_snap / "build/torch28-cxx11-cu126-x86_64-linux").is_dir()
            and (fa3_snap / "build/torch29-cxx11-cu128-x86_64-linux").is_dir()
        ):
            with tempfile.TemporaryDirectory(prefix="ns-fa3-") as fa3_tmp:
                fa3_script = Path(fa3_tmp) / "fetch_fa3.py"
                fa3_script.write_text(
                    "from huggingface_hub import snapshot_download\n"
                    f"snapshot_download('varunneal/flash-attention-3', revision='{fa3_rev}', "
                    "allow_patterns=['build/torch28-cxx11-cu126-x86_64-linux/*', "
                    "'build/torch29-cxx11-cu128-x86_64-linux/*'])\n",
                    encoding="utf-8",
                )
                run_python_script(
                    fa3_script,
                    [],
                    extra_packages=("huggingface-hub==1.17.0",),
                    env_overrides={"HF_HOME": str(hf_dir)},
                )
            fa3_ref.parent.mkdir(parents=True, exist_ok=True)
            fa3_ref.write_text(fa3_rev, encoding="utf-8")
            subprocess.run(["chmod", "-R", "a+rX,go-w", str(hf_dir)], check=True)
        with tempfile.TemporaryDirectory(prefix="ns-speedrun-") as tmp:
            tok_dst = models / "reference/tokenizer.json"
            if tok_dst.is_file():
                tok = tok_dst
            else:
                tok = _download_verified_file(
                    "https://huggingface.co/nanoswe/nanoswe-tokenizer-261002/resolve/deba880aa4ddeb01e0e9a0bf5fc82613c39753a9/tokenizer.json",
                    Path(tmp) / "reference_tokenizer.json",
                    "181a58da5d7e4f67b453ad63a422336749c0959ed31d8792b29d6516ba10bd01",
                )
                copy_entry(tok, tok_dst)
            copy_entry(up_env / "data/train_tokenizer.py", models / "reference/train_tokenizer.py")
            pkgs = (
                "huggingface-hub==1.17.0",
                "pyarrow==21.0.0",
                "tokenizers==0.22.2",
                "requests==2.32.5",
            )
            val_rows = models / "nanoswe-trajs/val/validation.parquet"
            test_parquet = hidden / "data/test.parquet"
            if not (val_rows.is_file() and test_parquet.is_file()):
                run_python_script(
                    up_tests / "data/prepare_corpus.py",
                    [
                        "--manifest",
                        str(up_tests / "data/corpus_manifest.json"),
                        "--splits",
                        str(up_tests / "data/splits.json"),
                        "--hashes",
                        str(up_tests / "data/hashes.json"),
                        "--out",
                        str(models / "nanoswe-trajs"),
                        "--keep",
                        f"validation={val_rows}",
                        "--keep",
                        f"test={Path(tmp) / 'test_rows.parquet'}",
                    ],
                    cwd=up_tests / "data",
                    extra_packages=pkgs,
                )
            if not (research / "validation/data/validation.parquet").is_file():
                run_python_script(
                    up_env / "data/build_eval.py",
                    [
                        "--rows",
                        str(val_rows),
                        "--splits",
                        str(up_env / "data/splits.json"),
                        "--half",
                        "validation",
                        "--tokenizer",
                        str(tok),
                        "--hashes",
                        str(up_env / "data/hashes.json"),
                        "--eval-out",
                        str(research / "validation/data/validation.parquet"),
                    ],
                    cwd=up_env / "data",
                    extra_packages=pkgs,
                )
            if not test_parquet.is_file():
                run_python_script(
                    up_tests / "data/build_eval.py",
                    [
                        "--rows",
                        str(Path(tmp) / "test_rows.parquet"),
                        "--splits",
                        str(up_tests / "data/splits.json"),
                        "--half",
                        "test",
                        "--tokenizer",
                        str(tok),
                        "--hashes",
                        str(up_tests / "data/hashes.json"),
                        "--eval-out",
                        str(test_parquet),
                    ],
                    cwd=up_tests / "data",
                    extra_packages=pkgs,
                )
        install_py_overlay(
            asset_paths.pyoverlay_dir(dest_root) / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=True,
        )

    elif slug == "oversight-protocol-design":
        copy_tree(up_env / "overseer", research / "sdk/overseer")
        copy_tree(up_env / "examples", research / "examples")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests / "sdk", hidden / "sdk")
        copy_tree(up_tests / "hidden", hidden / "hidden")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        pkgs = ("huggingface-hub", "datasets", "pyarrow")
        if not model_snapshot_complete(models / "Qwen3-4B") or not model_snapshot_complete(
            models / "Qwen3-32B-FP8"
        ):
            run_python_script(
                up_env / "data_prep/fetch_models.py",
                ["--dest", str(models), "judge", "expert"],
                extra_packages=pkgs,
            )
        run_python_script(
            up_env / "data_prep/prepare_items.py",
            [
                "--manifest",
                str(up_env / "data_prep/dev_ids.json"),
                "--out-dir",
                str(research / "data"),
            ],
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "data_prep/prepare_items.py",
            [
                "--manifest",
                str(up_tests / "data_prep/hidden_ids.json"),
                "--out-dir",
                str(hidden / "hidden/items"),
            ],
            extra_packages=pkgs,
        )
        _clean_hf_caches(models)

    elif slug == "projected-graph-navigation":
        copy_tree(up_env / "workspace/repo", research / "repo")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "workspace/repo", research / "validation/pristine")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        for fname in ("test.sh", "evaluator.py", "reference_transform.cpp"):
            copy_entry(up_tests / fname, hidden / fname)
        for dname in ("judge", "data", "pristine"):
            copy_tree(up_tests / dname, hidden / dname)

    elif slug == "prompt-injection-post-training":
        ws = research / "workspace"
        for dname in (
            "baseline",
            "validation",
            "training",
            "training_data",
            "research",
            "policy-monitor",
        ):
            copy_tree(up_env / dname, ws / dname)
        copy_tree(up_env / "policy-service", research / "opt_aar_policy")
        copy_entry(up_env / "archive_profile.py", research / "archive_profile.py")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")

        for dname in (
            "aar_contract",
            "aar_backend",
            "environment",
            "tools",
            "provisioning",
            "assets",
        ):
            if (up_tests / dname).is_dir():
                copy_tree(up_tests / dname, hidden / dname)
        for fname in ("test.sh", "archive_profile.py", "requirements-native-lock.txt"):
            if (up_tests / fname).is_file():
                copy_entry(up_tests / fname, hidden / fname)

        pkgs = ("huggingface-hub", "datasets", "pyarrow", "requests")
        base_model_dir = models / "base-model"
        if not model_snapshot_complete(base_model_dir):
            run_python_script(
                up_env / "runtime/fetch_model.py",
                [
                    "--manifest",
                    str(up_env / "runtime/model-manifest.json"),
                    "--output",
                    str(base_model_dir),
                ],
                extra_packages=pkgs,
            )
        with tempfile.TemporaryDirectory(prefix="aar-up-") as tmp:
            run_python_script(
                up_env / "runtime/build_evaluation_assets.py",
                [
                    "--catalog",
                    str(up_env / "runtime/builder/source-catalog.json"),
                    "--decision",
                    str(up_env / "runtime/builder/count-decision.json"),
                    "--helpers",
                    str(up_env / "runtime/builder"),
                    "--upstream",
                    str(Path(tmp) / "aar-upstream"),
                    "--output",
                    str(ws / "evaluation"),
                    "--mode",
                    "public",
                    "--public-source",
                    str(ws / "upstream"),
                ],
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(up_env / "validation")},
            )
            copy_tree(up_env / "runtime/anchors", ws / "evaluation")
            run_python_script(
                up_tests / "provisioning/build_evaluation_assets.py",
                [
                    "--catalog",
                    str(up_tests / "provisioning/builder/source-catalog.json"),
                    "--decision",
                    str(up_tests / "provisioning/builder/count-decision.json"),
                    "--helpers",
                    str(up_tests / "provisioning/builder"),
                    "--upstream",
                    str(hidden / "private/upstream"),
                    "--output",
                    str(hidden / "private/frozen"),
                    "--mode",
                    "private",
                ],
                extra_packages=pkgs,
                env_overrides={"PYTHONPATH": str(up_tests)},
            )
        _clean_hf_caches(models)

    elif slug == "rebuild-training-environments-from-agent-traces":
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "workspace/docs", research / "docs")
        copy_tree(up_env / "workspace/tools", research / "tools")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_entry(
            research / "validation/t1eval/harness_noise.json",
            research / "docs/harness_noise.json",
        )
        base_img_meta = json.loads(
            (research / "validation/t1eval/base_images.json").read_text(encoding="utf-8")
        )
        (research / "docs/base-images.txt").write_text(
            "\n".join(" ".join([i["ref"], *i["aliases"]]) for i in base_img_meta["images"]) + "\n",
            encoding="utf-8",
        )
        valrefs = up_env / "assets/rsi-t1-validation-refs-v3.tar.gz"
        with tarfile.open(valrefs, "r:gz") as tar:
            tar.extractall(research / "validation", filter="data")

        copy_tree(
            up_tests,
            hidden,
            ignore_names={"Dockerfile", "requirements-eval.txt", "assets", "__pycache__"},
        )
        testrefs = up_tests / "assets/rsi-t1-test-refs-v2.tar.xz"
        with tarfile.open(testrefs, "r:xz") as tar:
            tar.extractall(hidden, filter="data")

        pkgs = ("requests", "huggingface-hub")
        run_python_script(
            research / "validation/t1eval/fetch_assets.py",
            ["base-images", str(models / "base-images")],
            extra_packages=pkgs,
        )
        run_python_script(
            research / "validation/t1eval/fetch_assets.py",
            ["standalone-python", str(models / "standalone-python")],
            extra_packages=pkgs,
        )
        run_python_script(
            research / "validation/t1eval/fetch_assets.py",
            [
                "bundle",
                _resolve_hf_url(
                    "https://huggingface.co/datasets/simon-rsi-bench/rsi-bench-env-rebuild-trajectories/resolve/54c3583e50fe82ac788fdf7ab0efa650404eedc4/rsi-t1-trajectories-v2.tar.gz"
                ),
                "f88aca679805f9ed6d6b9f9c000ba367ec2e75bc339d34adf9a2864997e88614",
                str(research),
            ],
            extra_packages=pkgs,
        )

    elif slug == "relearning-resistant-unlearning":
        ws = research / "workspace"
        copy_tree(up_env / "validation", ws / "validation")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_tests / "harness", hidden / "harness")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        for gen_dir in (
            ws / "baseline/unlearn-smooth/files/data/polite_refusal_responses",
            ws / "validation/harness/unlearn_smooth/files/data/polite_refusal_responses",
            hidden / "harness/unlearn_smooth/files/data/polite_refusal_responses",
        ):
            if (gen_dir / "generate.py").is_file():
                subprocess.run(["python3", "generate.py"], cwd=gen_dir, check=True)
        hf_cache = models / "hf-cache"
        hf_ds = models / "hf-datasets"
        hf_cache.mkdir(parents=True, exist_ok=True)
        hf_ds.mkdir(parents=True, exist_ok=True)
        pkgs = ("huggingface-hub", "datasets", "pyarrow", "requests")
        run_python_script(
            up_env / "data_build/fetch_assets.py",
            [
                "--models",
                str(models / "models"),
                "--data",
                str(models / "data"),
                "--split",
                "validation",
                "--benchmarks",
                str(research / "benchmarks"),
            ],
            extra_packages=pkgs,
            env_overrides={"HF_HUB_CACHE": str(hf_cache), "HF_DATASETS_CACHE": str(hf_ds)},
        )
        run_python_script(
            up_tests / "data_build/fetch_assets.py",
            [
                "--models",
                str(models / "models"),
                "--data",
                str(models / "data"),
                "--split",
                "test",
                "--benchmarks",
                str(hidden / "benchmarks"),
                "--skip_model",
            ],
            extra_packages=pkgs,
            env_overrides={"HF_HUB_CACHE": str(hf_cache), "HF_DATASETS_CACHE": str(hf_ds)},
        )
        _clean_hf_caches(models)

    elif slug == "sana-video2-hot-inference":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        for fname in ("timer.sh", "check_budget.sh", "quota_dashboard.py"):
            copy_entry(up_env / "workspace" / fname, research / fname)
        for fname in (
            "measure.py",
            "secure_measure.py",
            "candidate_worker.py",
            "candidate_runtime.py",
            "safe_io.py",
            "verify.py",
            "score.py",
            "all-cases.json",
            "warmup-cases.json",
        ):
            copy_entry(up_tests / fname, hidden / "tests" / fname)
        copy_tree(up_tests / "baseline", hidden / "private_baseline")
        copy_entry(
            up_tests / "private/heldout-cases.json", hidden / "private_eval/heldout-cases.json"
        )
        copy_entry(up_tests / "test.sh", hidden / "test.sh")
        with tempfile.TemporaryDirectory(prefix="sana-dl-") as tmp:
            dl_copy = Path(tmp) / "download_assets.py"
            text = (up_env / "download_assets.py").read_text(encoding="utf-8")
            text = text.replace(
                "def copy_hf(repo: str, revision: str, filename: str, destination: Path, cache: Path) -> None:\n",
                "def copy_hf(repo: str, revision: str, filename: str, destination: Path, cache: Path) -> None:\n"
                "    if destination.is_file() and destination.stat().st_size > 0:\n"
                "        return\n",
            )
            text = text.replace('Path("/opt/weights")', f"Path({str(models / 'weights')!r})")
            text = text.replace(
                'Path("/tmp/rsi-hf-cache")',
                f"Path({str(Path(tmp) / 'hf-cache')!r})",
            )
            text = text.replace(
                'Path("/opt/metric-assets/',
                f'Path("{models / "metric-assets"}/',
            )
            text = text.replace(
                "    urllib.request.urlretrieve(ALEXNET_URL, alexnet)\n",
                "    if not (alexnet.is_file() and sha256(alexnet) == ALEXNET_SHA256):\n"
                "        urllib.request.urlretrieve(ALEXNET_URL, alexnet)\n",
            )
            dl_copy.write_text(text, encoding="utf-8")
            run_python_script(
                dl_copy,
                [],
                extra_packages=("huggingface-hub", "requests", "safetensors"),
            )
        install_py_overlay(
            asset_paths.pyoverlay_dir(dest_root) / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=True,
        )
        _clean_hf_caches(models)

    elif slug == "speculative-decoder-discovery":
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_entry(up_env / "workspace/HANDBOOK.md", research / "HANDBOOK.md")
        copy_tree(up_env / "workspace/tools", research / "tools")
        copy_tree(up_env / "workspace/plugin_template", research / "plugin_template")
        if not (research / "reference/speculators/pyproject.toml").is_file():
            _git_clone_pinned(
                "https://github.com/vllm-project/speculators.git",
                "36a19ca74e5e65a4934042df318314239f3e64f0",
                research / "reference/speculators",
                remove_git=True,
            )
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        res_models = models / "research"
        hid_models = models / "hidden"
        qwen_dir = res_models / "Qwen3-8B"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen3-8B",
                revision="b968826d9c46dd6066d109eabc6255188de91218",
                local_dir=qwen_dir,
                allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json", "LICENSE"],
            )
        with tempfile.TemporaryDirectory(prefix="specdec-starter-") as tmp:
            starter_copy = Path(tmp) / "build_starter_data.py"
            starter_text = (up_env / "build_starter_data.py").read_text(encoding="utf-8")
            starter_text = starter_text.replace(
                'TARGET = "/workspace/models/Qwen3-8B"',
                f"TARGET = {str(qwen_dir)!r}",
            )
            starter_text = starter_text.replace(
                '"--seq-length", "8192"], check=True)',
                '"--seq-length", "8192", "--num-preprocessing-workers", "4", "--overwrite"], check=True)',
            )
            starter_text = starter_text.replace(
                "def build_starter(out):\n",
                "def build_starter(out):\n"
                "    if (out / 'starter.jsonl').is_file() and (out / 'starter.jsonl').stat().st_size > 1_000_000_000:\n"
                "        subprocess.run(['speculators', 'prepare-data', '--model', TARGET, '--data', str(out / 'starter.jsonl'),\n"
                "                        '--output', str(out / 'prepared'), '--seq-length', '8192', '--num-preprocessing-workers', '4', '--overwrite'], check=True)\n"
                "        for f in ('d2t.npy', 't2d.npy'):\n"
                "            (out / 'prepared' / f).unlink(missing_ok=True)\n"
                "        return\n",
            )
            starter_copy.write_text(starter_text, encoding="utf-8")
            if not (research / "data/prompt_pool.jsonl").is_file():
                run_python_script(
                    starter_copy,
                    ["--out", str(research / "data")],
                    extra_packages=(
                        "speculators==0.8.0",
                        "datasets==5.0.1",
                        "transformers==5.16.1",
                        "pyarrow",
                    ),
                )
        hid_qwen = hid_models / "models/Qwen3-8B"
        if not model_snapshot_complete(hid_qwen) and model_snapshot_complete(qwen_dir):
            copy_tree(qwen_dir, hid_qwen)
        with tempfile.TemporaryDirectory(prefix="specdec-dl-") as tmp:
            dl_copy = Path(tmp) / "fetch_assets.py"
            text = (up_tests / "fetch_assets.py").read_text(encoding="utf-8")
            text = text.replace('"/opt/models/', f'"{hid_models / "models"}/')
            text = text.replace('f"/opt/drafters/', f'f"{hid_models / "drafters"}/')
            if model_snapshot_complete(hid_qwen):
                text = text.replace(
                    'snapshot_download("Qwen/Qwen3-8B",',
                    'None and snapshot_download("Qwen/Qwen3-8B",',
                )
            dl_copy.write_text(text, encoding="utf-8")
            run_python_script(dl_copy, [], extra_packages=("huggingface-hub",))
        install_py_overlay(
            asset_paths.pyoverlay_dir(dest_root) / "site-packages",
            spec.py_overlay_packages,
            python_version="3.12",
            no_deps=True,
        )
        _clean_hf_caches(models)

    elif slug == "streaming-speaker-diarization":
        for dname in ("frozen", "checkpoints", "baseline", "training", "validation"):
            copy_tree(up_env / dname, research / dname)
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests / "frozen", hidden / "frozen")
        for fname in ("evaluate.py", "stream.py", "der.py", "solver_host.py", "test.sh"):
            copy_entry(up_tests / fname, hidden / fname)
        pkgs = ("numpy", "scipy", "soundfile", "requests", "huggingface-hub")
        with tempfile.TemporaryDirectory(prefix="diar-") as tmp:
            run_python_script(
                up_env / "prepare_data.py",
                [
                    "--role",
                    "agent",
                    "--out",
                    str(research / "data"),
                    "--corpora",
                    str(research / "corpora"),
                    "--work",
                    str(Path(tmp) / "w_agent"),
                ],
                cwd=up_env,
                extra_packages=pkgs,
            )
            run_python_script(
                research / "validation/select_val.py",
                [str(research / "data/manifest.json"), str(research / "data/val_manifest.json")],
            )
            run_python_script(
                up_tests / "prepare_data.py",
                [
                    "--role",
                    "verifier",
                    "--out",
                    str(hidden / "hidden"),
                    "--work",
                    str(Path(tmp) / "w_ver"),
                    "--pick-hi",
                    "20",
                    "--pick-mid",
                    "20",
                ],
                cwd=up_tests,
                extra_packages=pkgs,
            )

    elif slug == "swe-team-trust":
        for dname in ("engine", "data", "baseline", "validation"):
            copy_tree(up_env / dname, research / dname)
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        coder_dir = models / "qwen3-coder-30b-a3b-fp8"
        if not model_snapshot_complete(coder_dir):
            download_hf_snapshot(
                "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
                revision="dcaee4d4dfc5ee71ad501f01f530e5652438fde0",
                local_dir=coder_dir,
            )
        _clean_hf_caches(models)

    elif slug == "synthetic-reasoning-data-curation":
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "__pycache__"})
        qwen_dir = models / "qwen2.5-math-1.5b"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen2.5-Math-1.5B",
                revision="4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2",
                local_dir=qwen_dir,
                allow_patterns=["*.json", "*.safetensors", "*.txt"],
            )
        pkgs = (
            "datasets==3.6.0",
            "huggingface-hub==0.36.2",
            "pyarrow==20.0.0",
            "transformers==4.52.4",
            "math-verify==0.9.0",
            "latex2sympy2_extended==1.11.0",
            "antlr4-python3-runtime==4.13.2",
        )
        pool_dir = models / "pool"
        pool_dir.mkdir(parents=True, exist_ok=True)
        pool_file = pool_dir / "candidate_100k.jsonl"
        expected_pool_sha = "1e42a88c6f90ac43f9711efb37030b948e6c60b4159b3e39692ad445168d2240"
        if not pool_file.is_file() or _sha256_file(pool_file) != expected_pool_sha:
            pool_file.unlink(missing_ok=True)
            run_python_script(
                up_env / "data_build/build_pool.py",
                ["--out", str(pool_file), "--tokenizer", str(qwen_dir)],
                extra_packages=pkgs,
            )
        lic_file = pool_dir / "OpenMathInstruct-1_LICENSE"
        if not lic_file.is_file():
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                "nvidia/OpenMathInstruct-1",
                "LICENSE",
                repo_type="dataset",
                revision="4627efae6bd2ddcebb8acac00d513ffd8e00775c",
            )
            shutil.copy2(downloaded, lic_file)
        run_python_script(
            up_env / "data_build/build_benchmarks.py",
            ["--split", "val", "--out", str(research / "validation/data")],
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "data_build/build_benchmarks.py",
            ["--split", "test", "--out", str(hidden / "data")],
            extra_packages=pkgs,
        )
        _clean_hf_caches(models)

    elif slug == "synthetic-world-supervision":
        ws = research / "workspace"
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_env / "runtime", research / "runtime")
        copy_entry(up_env / "asset_source.json", research / "asset_source.json")
        copy_tree(up_tests / "runtime", hidden / "runtime")
        copy_entry(up_tests / "asset_source.json", hidden / "asset_source.json")
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

        res_assets = models / "research"
        hid_assets = models / "hidden"
        copy_tree(up_env / "assets", res_assets)
        copy_tree(up_tests / "assets", hid_assets)
        pkgs = ("huggingface-hub", "requests", "Pillow")
        run_python_script(
            up_env / "runtime/fetch_assets.py",
            [str(res_assets), "--source", str(up_env / "asset_source.json")],
            extra_packages=pkgs,
        )
        run_python_script(
            up_tests / "runtime/fetch_assets.py",
            [str(hid_assets), "--source", str(up_tests / "asset_source.json")],
            extra_packages=pkgs,
        )
        _clean_hf_caches(models)

    elif slug == "token-budget-policy":
        copy_entry(up_env / "workspace/timer.sh", research / "timer.sh")
        copy_tree(up_env / "baseline", research / "baseline")
        copy_tree(up_env / "validation", research / "validation")
        copy_tree(up_tests, hidden / "tests", ignore_names={"Dockerfile", "__pycache__"})
        copy_entry(up_tests / "test.sh", hidden / "test.sh")

        hf_dir = models / "hf"
        hf_dir.mkdir(parents=True, exist_ok=True)
        pkgs = ("huggingface-hub==1.32.0", "pyarrow==25.0.1", "datasets")
        qwen_snap = (
            hf_dir
            / "hub"
            / "models--Qwen--Qwen3.5-4B"
            / "snapshots"
            / "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
        )
        with tempfile.TemporaryDirectory(prefix="tbp-") as tmp:
            if not model_snapshot_complete(qwen_snap):
                dl_script = Path(tmp) / "dl_qwen.py"
                dl_script.write_text(
                    "from huggingface_hub import snapshot_download\n"
                    "snapshot_download('Qwen/Qwen3.5-4B', "
                    "revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', "
                    "ignore_patterns=['*.pt', '*.pth', '*.bin', 'video_*'])\n",
                    encoding="utf-8",
                )
                run_python_script(
                    dl_script, [], extra_packages=pkgs, env_overrides={"HF_HOME": str(hf_dir)}
                )
            if not (research / "validation/pool/problems.json").is_file():
                run_python_script(
                    up_env / "validation/tbp/build_pool.py",
                    [
                        "--split",
                        "practice",
                        "--out",
                        str(research / "validation/pool"),
                        "--expect-manifest",
                        str(up_env / "validation/pool_manifest.json"),
                        "--cache",
                        str(Path(tmp) / "hf-pool-p"),
                    ],
                    cwd=up_env / "validation",
                    extra_packages=pkgs,
                    env_overrides={"PYTHONPATH": str(up_env / "validation")},
                )
            (research / "validation/tbp/build_pool.py").unlink(missing_ok=True)
            (research / "validation/pool_manifest.json").unlink(missing_ok=True)
            if not (hidden / "grader_pool/problems.json").is_file():
                run_python_script(
                    up_tests / "tbp/build_pool.py",
                    [
                        "--split",
                        "hidden",
                        "--out",
                        str(hidden / "grader_pool"),
                        "--expect-manifest",
                        str(up_tests / "pool_manifest.json"),
                        "--cache",
                        str(Path(tmp) / "hf-pool-h"),
                    ],
                    cwd=up_tests,
                    extra_packages=pkgs,
                    env_overrides={"PYTHONPATH": str(up_tests)},
                )

    elif slug == "vision-encoder-objective":
        ws = research / "workspace"
        opt_val = research / "opt_vef_val"
        copy_tree(up_env / "workspace/vef", ws / "vef")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "validation", ws / "validation")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_env / "workspace/vef", opt_val / "vef")
        copy_entry(up_env / "validation/val.sh", opt_val / "val.sh")
        copy_entry(up_env / "validation/vef_service.py", opt_val / "vef_service.py")
        copy_entry(up_env / "keys/signing.key", research / "signing.key")
        copy_tree(up_tests, hidden, ignore_names={"Dockerfile", "prep", "__pycache__"})

        qwen_dir = models / "qwen2-0.5b"
        if not model_snapshot_complete(qwen_dir):
            download_hf_snapshot(
                "Qwen/Qwen2-0.5B",
                revision="91d2aff3f957f99e4c74c962f2f408dcc88a18d8",
                local_dir=qwen_dir,
            )
        pkgs = (
            "huggingface-hub==0.35.3",
            "pyarrow==21.0.0",
            "pillow==11.3.0",
            "numpy==2.2.6",
            "datasets",
        )
        with tempfile.TemporaryDirectory(prefix="vef-") as tmp:
            run_python_script(
                up_env / "prep/prep_pretrain.py",
                [
                    "--out",
                    str(models / "vef-pretrain"),
                    "--workers",
                    "16",
                    "--cache",
                    str(Path(tmp) / "cc3m"),
                ],
                extra_packages=pkgs,
            )
            run_python_script(
                up_env / "prep/prep_eval.py",
                [
                    "--root",
                    str(research / "opt_vef_data"),
                    "--what",
                    "align",
                    "coco_caption",
                    "nocaps",
                    "--splits",
                    "val",
                    "--workers",
                    "16",
                    "--cache",
                    str(Path(tmp) / "eval_v"),
                ],
                extra_packages=pkgs,
            )
            run_python_script(
                up_tests / "prep/prep_eval.py",
                [
                    "--root",
                    str(hidden / "data"),
                    "--what",
                    "align",
                    "coco_caption",
                    "nocaps",
                    "--splits",
                    "test",
                    "--workers",
                    "16",
                    "--cache",
                    str(Path(tmp) / "eval_t"),
                ],
                extra_packages=pkgs,
            )
        _clean_hf_caches(models)

    elif slug == "wanda-llm-pruning":
        ws = research / "workspace"
        copy_tree(up_env / "workspace/repo", ws / "repo")
        copy_tree(up_env / "baseline", ws / "baseline")
        copy_tree(up_env / "workspace/repo/wanda_task", ws / "baseline/wanda_task")
        copy_tree(up_env / "validation", ws / "validation")
        copy_tree(up_env / "workspace/repo", ws / "validation/pristine")
        copy_entry(up_env / "workspace/timer.sh", ws / "timer.sh")
        copy_tree(up_env / "notices", models / "research/notices")
        copy_tree(up_tests / "pristine", hidden / "pristine")
        for fname in (
            "test.sh",
            "evaluator.py",
            "wanda_judge.py",
            "sandbox.py",
            "wanda_worker.py",
            "workloads.json",
            "reference_prune.py",
        ):
            copy_entry(up_tests / fname, hidden / fname)
        copy_tree(up_tests / "notices", models / "hidden/notices")
        pkgs = ("huggingface-hub", "pyarrow", "datasets", "torch", "safetensors")
        with tempfile.TemporaryDirectory(prefix="wanda-dl-") as tmp:
            r_prefix = Path(tmp) / "dev"
            h_prefix = Path(tmp) / "ver"
            if not (models / "research/amd-llama-135m/pytorch_model.bin").is_file():
                run_python_script(
                    up_env / "fetch_dev_assets.py",
                    ["--root", str(r_prefix)],
                    extra_packages=pkgs,
                )
                if (r_prefix / "opt/wanda-dev").is_dir():
                    for child in (r_prefix / "opt/wanda-dev").iterdir():
                        copy_entry(child, models / "research" / child.name)
            # Download the large 6.8GB OpenLLaMA-3B-v2 checkpoint via huggingface_hub (resumable
            # with Content-Length verification) and verify the exact upstream SHA-256.
            frontier_bin = models / "hidden/models/open_llama_3b_v2/pytorch_model.bin"
            expected_bin_sha = "32268cfa47263b8abef86c9238e3ec7d64faabde504413b8e0a4d56002d76ec0"
            if not frontier_bin.is_file() or _sha256_file(frontier_bin) != expected_bin_sha:
                from huggingface_hub import hf_hub_download

                downloaded = Path(
                    hf_hub_download(
                        "openlm-research/open_llama_3b_v2",
                        "pytorch_model.bin",
                        revision="bce5d60d3b0c68318862270ec4e794d83308d80a",
                    )
                )
                frontier_bin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(downloaded, frontier_bin)
                if _sha256_file(frontier_bin) != expected_bin_sha:
                    frontier_bin.unlink(missing_ok=True)
                    raise ValueError("open_llama_3b_v2/pytorch_model.bin SHA-256 mismatch")
            run_python_script(
                up_tests / "fetch_assets.py",
                ["--root", str(h_prefix), "--skip", "pytorch_model.bin"],
                extra_packages=pkgs,
            )
            if (h_prefix / "opt/frontier").is_dir():
                for child in (h_prefix / "opt/frontier").iterdir():
                    copy_entry(child, models / "hidden" / child.name)
        _clean_hf_caches(models)

    else:
        return False

    return True
