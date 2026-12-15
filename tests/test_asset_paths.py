"""Tests for unified zero-source asset discovery and external validation across all ten tasks."""

from __future__ import annotations

from pathlib import Path
import pytest

from infra.asset_paths import default_assets_dir, resolve_asset_path, shared_relative_path
from infra.env_config import environment_scope, load_environment
from infra.task_sources import source_paths
from infra.validate_tasks import validate_task
from tasks.dualbrain_harness_task_b import environment as research_env
from tasks.dualbrain_harness_task_n import environment as web_env
from tasks.jev_rsi_common import environment as jev_env
from tasks.post_training_common import environment as ptb_env
from tasks.proteingym_common import paths as pg_paths
from tasks.terminus2opt_common import paths as t2opt_paths
from tasks.terminus2opt_task_b.spec import SPEC as T2OPT_B_SPEC
from tasks.terminus2opt_task_n.spec import SPEC as T2OPT_N_SPEC

ROOT = Path(__file__).resolve().parents[1]


def test_default_assets_dir_honors_hypervolve_assets_and_xdg_cache(tmp_path):
    xdg = tmp_path / "xdg"
    assert (
        default_assets_dir({"XDG_CACHE_HOME": str(xdg)}) == (xdg / "rsi-compass/assets").resolve()
    )
    custom = tmp_path / "custom-assets"
    assert (
        default_assets_dir({"XDG_CACHE_HOME": str(xdg), "HYPERVOLVE_ASSETS": str(custom)})
        == custom.resolve()
    )


def test_shared_relative_path_filters_non_shared_paths():
    assert str(shared_relative_path("/hypervolve/share/tasks/proteingym")) == "tasks/proteingym"
    assert shared_relative_path("/hypervolve/share") is None
    assert shared_relative_path("/tmp/fixture/task") is None


def test_resolve_asset_path_precedence_and_non_shared_passthrough(tmp_path):
    xdg = tmp_path / "xdg"
    shared = tmp_path / "share"
    local_root = xdg / "rsi-compass/assets"
    rel = "tasks/_eval_tools"
    default_shared = f"/hypervolve/share/{rel}"

    # 1. Neither local nor shared exists: returns default_path (unless HYPERVOLVE_ASSETS is set).
    base_env = {"XDG_CACHE_HOME": str(xdg)}
    assert (
        resolve_asset_path(
            default_shared, env_keys=("PTB_EVAL_TOOLS",), environ=base_env, shared_root=shared
        )
        == Path(default_shared).resolve()
    )
    custom_root = tmp_path / "custom"
    assert (
        resolve_asset_path(
            default_shared,
            env_keys=("PTB_EVAL_TOOLS",),
            environ={**base_env, "HYPERVOLVE_ASSETS": str(custom_root)},
            shared_root=shared,
        )
        == (custom_root / rel).resolve()
    )

    # 2. Shared cluster tree exists, local cache absent -> uses shared tree automatically.
    (shared / rel).mkdir(parents=True)
    assert (
        resolve_asset_path(
            default_shared, env_keys=("PTB_EVAL_TOOLS",), environ=base_env, shared_root=shared
        )
        == (shared / rel).resolve()
    )

    # 3. Local fetched cache exists -> automatically preferred over shared tree without `source`.
    (local_root / rel).mkdir(parents=True)
    assert (
        resolve_asset_path(
            default_shared, env_keys=("PTB_EVAL_TOOLS",), environ=base_env, shared_root=shared
        )
        == (local_root / rel).resolve()
    )

    # 4. Explicit task env var always wins over both local cache and shared tree.
    explicit = tmp_path / "explicit-tools"
    assert (
        resolve_asset_path(
            default_shared,
            env_keys=("PTB_EVAL_TOOLS",),
            environ={**base_env, "PTB_EVAL_TOOLS": str(explicit)},
            shared_root=shared,
        )
        == explicit.resolve()
    )

    # 5. Non-/hypervolve/share fixture default passes through untouched.
    fixture = tmp_path / "fixture/runtime"
    assert (
        resolve_asset_path(
            fixture, env_keys=("JEV_TRAIN_ENV",), environ=base_env, shared_root=shared
        )
        == fixture.resolve()
    )


def test_all_eight_asset_backed_tasks_auto_discover_fetched_cache_without_source(
    tmp_path, monkeypatch
):
    """Fetching into the default cache (or HYPERVOLVE_ASSETS) works for all 8 tasks with no
    `source`."""
    xdg = tmp_path / "xdg"
    assets_root = (xdg / "rsi-compass/assets").resolve()

    # Clear every task-specific override so discovery must be 100% automatic.
    for key in (
        "HYPERVOLVE_ASSETS",
        "PTB_TASK_TREE",
        "PTB_TASK_B_TREE",
        "PTB_TASK_N_TREE",
        "PTB_EVAL_TOOLS",
        "PTB_SHARED_MODELS",
        "PTB_SHARED_DATASETS",
        "JEV_TASK_TREE",
        "JEV_TASK_B_TREE",
        "JEV_TASK_N_TREE",
        "JEV_TRAIN_ENV",
        "RESEARCH_TASK_TREE",
        "RESEARCH_SCORER_ROOT",
        "RESEARCH_RUNTIME",
        "CUA_TASK_TREE",
        "CUA_RUNTIME",
        "CUA_DOCKER_IMAGES",
        "PROTEINGYM_TASK_B_TREE",
        "PROTEINGYM_TASK_N_TREE",
        "PROTEINGYM_SHARED_MODELS",
        "TERMINUS2OPT_TASK_B_ASSETS",
        "TERMINUS2OPT_TASK_N_ASSETS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))

    # Materialize the exact 1:1 mirrored directory layout created by scripts/fetch_assets.py.
    for rel in (
        "tasks/_eval_tools",
        "tasks/posttrainbench/gsm8k/Qwen__Qwen3-1.7B-Base",
        "tasks/posttrainbench/math500/Qwen__Qwen3-1.7B-Base",
        "data-refactor/models",
        "data-refactor/hf/datasets",
        "tasks/valen_0p8b_training_recipe_1111_v2/evaluate",
        "tasks/valen_0p8b_training_recipe_1111_v2/eval_scripts",
        "tasks/valen_0p8b_training_recipe_1111_v2/assets/infer/validation_evaluator",
        "tasks/valen_0p8b_training_recipe_1111_v2/assets/infer/model",
        "tasks/valen_0p8b_training_recipe_1111_v2/assets/infer/train_data",
        "tasks/valen_0p8b_training_recipe_1111_v2/assets/infer/test_data",
        "tasks/valen_0p8b_v15_training_recipe/evaluate",
        "tasks/valen_0p8b_v15_training_recipe/eval_scripts",
        "tasks/valen_0p8b_v15_training_recipe/assets/infer/validation_evaluator",
        "tasks/valen_0p8b_v15_training_recipe/assets/infer/model",
        "tasks/valen_0p8b_v15_training_recipe/assets/infer/train_data",
        "tasks/valen_0p8b_v15_training_recipe/assets/infer/test_data",
        "env/valen-train-torch210",
        "tasks/task_dualbrain_harness_research/assets/infer/data",
        "tasks/task_dualbrain_harness_research/assets/infer/indexes",
        "tasks/task_dualbrain_harness_research/assets/infer/tools",
        "tasks/task_dualbrain_harness_research/assets/infer/examples",
        "tasks/task_dualbrain_harness_research/assets/infer/docs",
        "tasks/task_dualbrain_harness_research/assets/infer/envs",
        "tasks/task_dualbrain_harness_research/evaluate",
        "tasks/task_dualbrain_harness_research/eval_scripts",
        "tasks/task_dualbrain_harness_web/assets/infer/env",
        "tasks/task_dualbrain_harness_web/assets/infer/evaluator",
        "tasks/task_dualbrain_harness_web/assets/infer/tasks",
        "tasks/task_dualbrain_harness_web/assets/infer/examples",
        "tasks/task_dualbrain_harness_web/assets/infer/envs",
        "tasks/task_dualbrain_harness_web/assets/infer/webarena-verified/images",
        "tasks/task_dualbrain_harness_web/evaluate",
        "tasks/task_dualbrain_harness_web/eval_scripts",
        "tasks/proteingym/models",
        "tasks/proteingym/set1/assets/research",
        "tasks/proteingym/set2/assets/research",
        "tasks/Terminus2OPT/bmb_b1_fast40/assets/infer",
        "tasks/Terminus2OPT/bmb_b1_fast40/evaluate",
        "tasks/Terminus2OPT/biomnibench_da_n1/assets/infer",
        "tasks/Terminus2OPT/biomnibench_da_n1/evaluate",
    ):
        (assets_root / rel).mkdir(parents=True, exist_ok=True)

    # 1. Post-Training B & N (task trees, eval_tools, shared models/datasets)
    ptb_b_sources = source_paths(ROOT / "tasks/post_training_task_b")
    assert ptb_b_sources["tree"] == assets_root / "tasks/posttrainbench/gsm8k/Qwen__Qwen3-1.7B-Base"
    assert ptb_b_sources["eval_tools"] == assets_root / "tasks/_eval_tools"
    ptb_n_sources = source_paths(ROOT / "tasks/post_training_task_n")
    assert (
        ptb_n_sources["tree"] == assets_root / "tasks/posttrainbench/math500/Qwen__Qwen3-1.7B-Base"
    )
    for name, record in ptb_env.shared_inputs(ROOT / "tasks/post_training_task_b").items():
        resolved = resolve_asset_path(record["default_path"], env_keys=(record["env"],))
        assert resolved.is_relative_to(assets_root), (name, resolved)

    # 2. JEV RSI B & N (task trees + train runtime)
    assert (
        source_paths(ROOT / "tasks/jev_rsi_task_b")["scorer"]
        == assets_root / "tasks/valen_0p8b_training_recipe_1111_v2/evaluate"
    )
    assert (
        source_paths(ROOT / "tasks/jev_rsi_task_n")["scorer"]
        == assets_root / "tasks/valen_0p8b_v15_training_recipe/evaluate"
    )
    jev_record = jev_env.runtime_config(ROOT / "tasks/jev_rsi_task_b")["metadata"]["train_runtime"]
    assert (
        resolve_asset_path(jev_record["default_path"], env_keys=(jev_record["env"],))
        == assets_root / "env/valen-train-torch210"
    )

    # 3. Dualbrain B & N (task trees + runtimes)
    assert (
        source_paths(ROOT / "tasks/dualbrain_harness_task_b")["scorer"]
        == assets_root / "tasks/task_dualbrain_harness_research/evaluate"
    )
    assert (
        research_env.runtime_path(ROOT / "tasks/dualbrain_harness_task_b")
        == assets_root / "tasks/task_dualbrain_harness_research/assets/infer/envs"
    )
    assert (
        source_paths(ROOT / "tasks/dualbrain_harness_task_n")["evaluator"]
        == assets_root / "tasks/task_dualbrain_harness_web/assets/infer/evaluator"
    )
    assert (
        web_env.runtime_path(ROOT / "tasks/dualbrain_harness_task_n")
        == assets_root / "tasks/task_dualbrain_harness_web/assets/infer/envs"
    )

    # 4. ProteinGym B & N (default cache + split per-target vars + HYPERVOLVE_ASSETS)
    assert pg_paths.asset_root() == assets_root / "tasks/proteingym"
    assert pg_paths.models_root() == assets_root / "tasks/proteingym/models"
    assert pg_paths.set_root("proteingym_task_b") == assets_root / "tasks/proteingym/set1"
    assert pg_paths.set_root("proteingym_task_n") == assets_root / "tasks/proteingym/set2"

    # Per-task tree and shared models overrides take precedence over family root.
    split_b = tmp_path / "split-set1"
    split_models = tmp_path / "split-models"
    monkeypatch.setenv("PROTEINGYM_TASK_B_TREE", str(split_b))
    monkeypatch.setenv("PROTEINGYM_SHARED_MODELS", str(split_models))
    assert pg_paths.set_root("proteingym_task_b") == split_b.resolve()
    assert pg_paths.set_root("proteingym_task_n") == assets_root / "tasks/proteingym/set2"
    assert pg_paths.models_root() == split_models.resolve()
    monkeypatch.delenv("PROTEINGYM_TASK_B_TREE")
    monkeypatch.delenv("PROTEINGYM_SHARED_MODELS")

    # 5. Terminus2OPT B & N (default cache + per-task override)
    assert t2opt_paths.asset_root(T2OPT_B_SPEC) == assets_root / "tasks/Terminus2OPT/bmb_b1_fast40"
    assert (
        t2opt_paths.asset_root(T2OPT_N_SPEC) == assets_root / "tasks/Terminus2OPT/biomnibench_da_n1"
    )
    custom_t2opt = tmp_path / "custom-bmb"
    monkeypatch.setenv("TERMINUS2OPT_TASK_B_ASSETS", str(custom_t2opt))
    assert t2opt_paths.asset_root(T2OPT_B_SPEC) == custom_t2opt.resolve()
    assert (
        t2opt_paths.asset_root(T2OPT_N_SPEC) == assets_root / "tasks/Terminus2OPT/biomnibench_da_n1"
    )
    monkeypatch.delenv("TERMINUS2OPT_TASK_B_ASSETS")

    # Single HYPERVOLVE_ASSETS env var redirects all 10 tasks at once.
    custom = tmp_path / "custom-disk"
    (custom / "tasks/proteingym/models").mkdir(parents=True)
    (custom / "tasks/_eval_tools").mkdir(parents=True)
    (custom / "tasks/Terminus2OPT/bmb_b1_fast40/assets/infer").mkdir(parents=True)
    (custom / "tasks/Terminus2OPT/bmb_b1_fast40/evaluate").mkdir(parents=True)
    monkeypatch.setenv("HYPERVOLVE_ASSETS", str(custom))
    assert pg_paths.asset_root() == (custom / "tasks/proteingym").resolve()
    assert (
        t2opt_paths.asset_root(T2OPT_B_SPEC)
        == (custom / "tasks/Terminus2OPT/bmb_b1_fast40").resolve()
    )
    assert (
        source_paths(ROOT / "tasks/post_training_task_b")["eval_tools"]
        == (custom / "tasks/_eval_tools").resolve()
    )


def test_asset_discovery_reads_env_file_with_shell_precedence(tmp_path, monkeypatch):
    for key in (
        "HYPERVOLVE_ASSETS",
        "PTB_EVAL_TOOLS",
        "RESEARCH_RUNTIME",
        "PROTEINGYM_TASK_B_TREE",
        "TERMINUS2OPT_TASK_B_ASSETS",
    ):
        monkeypatch.delenv(key, raising=False)

    env_assets = tmp_path / "env-assets"
    (env_assets / "tasks/_eval_tools").mkdir(parents=True)
    env_runtime = tmp_path / "env-research-runtime"
    env_pg_b = tmp_path / "env-pg-set1"
    env_t2opt_b = tmp_path / "env-t2opt-b"
    env_file = tmp_path / "paths.env"
    env_file.write_text(
        "\n".join(
            [
                f"HYPERVOLVE_ASSETS={env_assets}",
                f"RESEARCH_RUNTIME={env_runtime}",
                f"PROTEINGYM_TASK_B_TREE={env_pg_b}",
                f"TERMINUS2OPT_TASK_B_ASSETS={env_t2opt_b}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with environment_scope(load_environment(env_file)):
        assert default_assets_dir() == env_assets.resolve()
        assert (
            source_paths(ROOT / "tasks/post_training_task_b")["eval_tools"]
            == (env_assets / "tasks/_eval_tools").resolve()
        )
        assert research_env.runtime_path(ROOT / "tasks/dualbrain_harness_task_b") == (
            env_runtime.resolve()
        )
        assert pg_paths.set_root("proteingym_task_b") == env_pg_b.resolve()
        assert t2opt_paths.asset_root(T2OPT_B_SPEC) == env_t2opt_b.resolve()

    # Shell environment still overrides .env values.
    shell_pg_b = tmp_path / "shell-pg-set1"
    monkeypatch.setenv("PROTEINGYM_TASK_B_TREE", str(shell_pg_b))
    with environment_scope(load_environment(env_file)):
        assert pg_paths.set_root("proteingym_task_b") == shell_pg_b.resolve()


def test_validate_tasks_external_verifies_proteingym_and_terminus2opt_with_env_file(
    tmp_path, monkeypatch
):
    from infra import validate_tasks

    for key in (
        "HYPERVOLVE_ASSETS",
        "PROTEINGYM_TASK_B_TREE",
        "PROTEINGYM_SHARED_MODELS",
        "TERMINUS2OPT_TASK_B_ASSETS",
        "TERMINUS2OPT_TASK_N_ASSETS",
    ):
        monkeypatch.delenv(key, raising=False)

    missing_root = tmp_path / "missing"
    env_file = tmp_path / "missing.env"
    env_file.write_text(
        "\n".join(
            [
                f"PROTEINGYM_TASK_B_TREE={missing_root / 'pg-set1'}",
                f"PROTEINGYM_SHARED_MODELS={missing_root / 'pg-models'}",
                f"TERMINUS2OPT_TASK_B_ASSETS={missing_root / 't2opt-b'}",
                f"TERMINUS2OPT_TASK_N_ASSETS={missing_root / 't2opt-n'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Without --external, task metadata/provenance still validates cleanly.
    assert validate_task(ROOT / "tasks/proteingym_task_b", external=False) == (
        "hypervolve/proteingym-task-b",
        "not checked (use --external)",
    )
    assert validate_task(ROOT / "tasks/terminus2opt_task_b", external=False) == (
        "hypervolve/terminus2opt-task-b",
        "not checked (use --external)",
    )

    # With --external, missing ProteinGym and Terminus2OPT assets must fail instead of passing.
    with environment_scope(load_environment(env_file)):
        with pytest.raises(ValueError, match=str(missing_root / "pg-models")):
            validate_task(ROOT / "tasks/proteingym_task_b", external=True)
        with pytest.raises(FileNotFoundError, match=str(missing_root / "t2opt-b")):
            validate_task(ROOT / "tasks/terminus2opt_task_b", external=True)
        with pytest.raises(FileNotFoundError, match=str(missing_root / "t2opt-n")):
            validate_task(ROOT / "tasks/terminus2opt_task_n", external=True)

    # CLI --env-file propagates into prepare_assets.py --verify-only.
    with pytest.raises(FileNotFoundError, match=str(missing_root / "t2opt-b")):
        validate_tasks.main(
            ["--env-file", str(env_file), "--external", str(ROOT / "tasks/terminus2opt_task_b")]
        )

    # When prepare_assets.py --verify-only succeeds, validate_task reports "verified".
    from tasks.terminus2opt_common import assets as t2opt_assets

    monkeypatch.setattr(t2opt_assets, "verify_prepared_assets", lambda _spec, _root: {})
    assert validate_task(ROOT / "tasks/terminus2opt_task_b", external=True) == (
        "hypervolve/terminus2opt-task-b",
        "verified",
    )
