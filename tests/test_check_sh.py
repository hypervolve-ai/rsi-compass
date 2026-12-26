"""Deterministic routing and contract tests for scripts/check.sh."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CHECK_SH = ROOT / "scripts/check.sh"


def _run_dry(
    *args: str,
    changed_files: list[str] | None = None,
    untracked_files: list[str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CHECK_DRY_RUN"] = "1"
    if changed_files is not None:
        env["CHECK_CHANGED_FILES"] = "\n".join(changed_files)
    else:
        env.pop("CHECK_CHANGED_FILES", None)
    if untracked_files is not None:
        env["CHECK_UNTRACKED_FILES"] = "\n".join(untracked_files)
    else:
        env["CHECK_UNTRACKED_FILES"] = ""
    return subprocess.run(
        ["bash", str(CHECK_SH), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_check_sh_bash_syntax_is_valid():
    result = subprocess.run(
        ["bash", "-n", str(CHECK_SH)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_all_mode_matches_ci_and_leaderboard_sequence():
    result = _run_dry("all")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("uv lock --check" in line for line in lines)
    assert any("pre-commit run --all-files --show-diff-on-failure" in line for line in lines)
    assert any("python infra/validate_tasks.py" in line for line in lines)
    assert not any("manage.py generate --check" in line for line in lines)
    assert any("python leaderboard/cli.py validate" in line for line in lines)
    assert any("python leaderboard/cli.py render --check" in line for line in lines)
    assert any("pytest -q" in line for line in lines)
    assert any("bash -n <all tracked *.sh>" in line for line in lines)


def test_all_mode_also_checks_untracked_files():
    result = _run_dry("all", untracked_files=["scripts/check.sh", "tests/test_check_sh.py"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(
        "pre-commit run --show-diff-on-failure --files scripts/check.sh tests/test_check_sh.py"
        in line
        for line in lines
    )
    assert any("bash -n scripts/check.sh" in line for line in lines)


def test_subcommands_docs_leaderboard_tasks_shell():
    docs = _run_dry("docs")
    assert docs.returncode == 0, docs.stderr
    assert any(
        "pre-commit run --show-diff-on-failure --files" in line for line in docs.stdout.splitlines()
    )
    assert any(
        "pytest -q tests/test_english_only.py tests/test_public_sanitization.py" in line
        for line in docs.stdout.splitlines()
    )

    lb = _run_dry("leaderboard")
    assert lb.returncode == 0, lb.stderr
    assert any("python leaderboard/cli.py validate" in line for line in lb.stdout.splitlines())
    assert any(
        "python leaderboard/cli.py render --check" in line for line in lb.stdout.splitlines()
    )

    tasks = _run_dry("tasks")
    assert tasks.returncode == 0, tasks.stderr
    assert any("python infra/validate_tasks.py" in line for line in tasks.stdout.splitlines())
    assert any(
        "tests/test_standalone_task_runtime.py" in line for line in tasks.stdout.splitlines()
    )

    shell = _run_dry("shell")
    assert shell.returncode == 0, shell.stderr
    assert any("bash -n <all tracked *.sh>" in line for line in shell.stdout.splitlines())


def test_changed_empty_exits_cleanly():
    result = _run_dry("changed", changed_files=[])
    assert result.returncode == 0, result.stderr
    assert "No changed files" in result.stdout
    assert "[dry-run]" not in result.stdout


def test_changed_docs_only_skips_full_pytest():
    result = _run_dry("changed", changed_files=["AGENTS.md", "docs/dev/repository-checks.md"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(
        "pre-commit run --show-diff-on-failure --files AGENTS.md docs/dev/repository-checks.md"
        in line
        for line in lines
    )
    assert any(
        line.endswith("pytest -q tests/test_english_only.py tests/test_public_sanitization.py")
        for line in lines
    )
    assert not any("validate_tasks.py" in line for line in lines)
    assert not any("uv lock --check" in line for line in lines)


def test_changed_terminus2opt_docs_runs_terminus2opt_tests():
    result = _run_dry("changed", changed_files=["docs/design/terminus2opt-harness-tasks.md"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any(
        "tests/test_terminus2opt_tasks.py" in line
        and "tests/test_english_only.py" in line
        and "tests/test_public_sanitization.py" in line
        for line in lines
    )


def test_changed_deleted_doc_skips_precommit_but_still_runs_english_gate():
    result = _run_dry("changed", changed_files=["docs/deleted-file.md"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert not any("pre-commit" in line for line in lines)
    assert any(
        line.endswith("pytest -q tests/test_english_only.py tests/test_public_sanitization.py")
        for line in lines
    )


def test_changed_leaderboard_only_runs_leaderboard_gates():
    result = _run_dry("changed", changed_files=["leaderboard/cli.py"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("python leaderboard/cli.py validate" in line for line in lines)
    assert any("python leaderboard/cli.py render --check" in line for line in lines)
    assert any(
        "pytest -q tests/test_leaderboard.py tests/test_english_only.py tests/test_public_sanitization.py"
        in line
        for line in lines
    )
    assert not any("validate_tasks.py" in line for line in lines)


def test_changed_proteingym_common_checks_sibling_tasks_and_cross_task_contracts():
    result = _run_dry("changed", changed_files=["tasks/proteingym_common/shared.py"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("python infra/validate_tasks.py" in line for line in lines)
    assert not any("manage.py generate --check" in line for line in lines)
    pytest_line = next(line for line in lines if "pytest -q" in line)
    for expected in (
        "tests/test_proteingym_tasks.py",
        "tests/test_task_runtime_materials.py",
        "tests/test_tasks.py",
        "tests/test_repository_contracts.py",
        "tests/test_standalone_task_runtime.py",
        "tests/test_task_cli_consistency.py",
        "tests/test_task_launcher.py",
    ):
        assert expected in pytest_line


def test_changed_ptb_jev_dualbrain_and_terminus2opt_routing():
    ptb = _run_dry("changed", changed_files=["tasks/post_training_common/launcher.py"])
    assert ptb.returncode == 0, ptb.stderr
    ptb_lines = ptb.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in ptb_lines)
    assert not any("manage.py generate --check" in line for line in ptb_lines)
    assert any("tests/test_ptb_runtime_materials.py" in line for line in ptb_lines)

    jev = _run_dry("changed", changed_files=["tasks/jev_rsi_common/launcher.py"])
    assert jev.returncode == 0, jev.stderr
    jev_lines = jev.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in jev_lines)
    for task in ("jev_rsi_task_b", "jev_rsi_task_n"):
        assert any(f"tests/test_{task}.py" in line for line in jev_lines)

    dualbrain = _run_dry("changed", changed_files=["tasks/dualbrain_harness_task_b/run.py"])
    assert dualbrain.returncode == 0, dualbrain.stderr
    dualbrain_lines = dualbrain.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in dualbrain_lines)
    assert not any("manage.py generate --check" in line for line in dualbrain_lines)
    assert any("tests/test_dualbrain_web.py" in line for line in dualbrain_lines)

    t2opt = _run_dry("changed", changed_files=["tasks/terminus2opt_common/spec.py"])
    assert t2opt.returncode == 0, t2opt.stderr
    t2opt_lines = t2opt.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in t2opt_lines)
    assert not any("manage.py generate --check" in line for line in t2opt_lines)
    assert any("tests/test_terminus2opt_tasks.py" in line for line in t2opt_lines)

    scale_rsi = _run_dry("changed", changed_files=["tasks/scale_rsi_bench/common/spec.py"])
    assert scale_rsi.returncode == 0, scale_rsi.stderr
    scale_rsi_lines = scale_rsi.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in scale_rsi_lines)
    assert any("tests/test_scale_rsi_tasks.py" in line for line in scale_rsi_lines)
    assert any("tests/test_compose_mounts.py" in line for line in scale_rsi_lines)

    scale_rsi_task = _run_dry(
        "changed",
        changed_files=["tasks/scale_rsi_bench/online_feature_scheduling/task.toml"],
    )
    assert scale_rsi_task.returncode == 0, scale_rsi_task.stderr
    scale_rsi_task_lines = scale_rsi_task.stdout.splitlines()
    assert any("infra/validate_tasks.py" in line for line in scale_rsi_task_lines)
    assert any("python leaderboard/cli.py validate" in line for line in scale_rsi_task_lines)
    assert any("tests/test_scale_rsi_tasks.py" in line for line in scale_rsi_task_lines)


def test_changed_task_toml_also_triggers_leaderboard_validation():
    result = _run_dry("changed", changed_files=["tasks/jev_rsi_task_b/task.toml"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("python infra/validate_tasks.py" in line for line in lines)
    assert any("python leaderboard/cli.py validate" in line for line in lines)
    assert any("python leaderboard/cli.py render --check" in line for line in lines)
    pytest_line = next(line for line in lines if "pytest -q" in line)
    for expected in (
        "tests/test_jev_rsi_task_b.py",
        "tests/test_cua_regrade.py",
        "tests/test_leaderboard.py",
        "tests/test_standalone_task_runtime.py",
    ):
        assert expected in pytest_line


def test_changed_check_sh_runs_shell_syntax_and_own_tests():
    result = _run_dry("changed", changed_files=["scripts/check.sh"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("bash -n scripts/check.sh" in line for line in lines)
    assert any(
        "pytest -q tests/test_check_sh.py tests/test_english_only.py" in line for line in lines
    )
    assert not any("uv lock --check" in line for line in lines)


def test_changed_shared_infra_escalates_to_all_including_leaderboard_and_untracked():
    result = _run_dry(
        "changed",
        changed_files=["infra/validate_tasks.py", "leaderboard/cli.py"],
        untracked_files=["scripts/check.sh"],
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert any("uv lock --check" in line for line in lines)
    assert any("pre-commit run --all-files --show-diff-on-failure" in line for line in lines)
    assert any(
        "pre-commit run --show-diff-on-failure --files scripts/check.sh" in line for line in lines
    )
    assert any("python leaderboard/cli.py validate" in line for line in lines)
    assert any("bash -n scripts/check.sh" in line for line in lines)


def test_changed_filename_with_spaces_does_not_break_routing():
    result = _run_dry("changed", changed_files=["docs/with space.md"])
    assert result.returncode == 0, result.stderr
    assert any(
        line.endswith("pytest -q tests/test_english_only.py tests/test_public_sanitization.py")
        for line in result.stdout.splitlines()
    )


def test_unknown_or_extra_arguments_exit_with_usage_error():
    assert _run_dry("bogus-mode").returncode == 2
    assert _run_dry("docs", "extra").returncode == 2
    assert _run_dry("changed", "HEAD", "extra").returncode == 2
