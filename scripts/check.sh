#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "$0")/.."
export PYTHONDONTWRITEBYTECODE="1"

run_cmd() {
    if [[ "${CHECK_DRY_RUN:-0}" == "1" ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        return 0
    fi
    "$@"
}

collect_untracked_files() {
    if [[ -n "${CHECK_UNTRACKED_FILES+x}" ]]; then
        printf '%s\n' "$CHECK_UNTRACKED_FILES" | sed '/^$/d' | sort -u
        return 0
    fi
    git -c core.quotePath=false ls-files --others --exclude-standard 2>/dev/null | sed '/^$/d' | sort -u
}

shell_syntax_all() {
    if [[ "${CHECK_DRY_RUN:-0}" == "1" ]]; then
        printf '[dry-run] bash -n <all tracked *.sh>\n'
    else
        local script
        while IFS= read -r -d '' script; do
            [[ -f "$script" ]] || continue
            bash -n "$script"
        done < <(git -c core.quotePath=false ls-files -z -- '*.sh')
    fi
    local untracked=() f
    while IFS= read -r f; do
        if [[ -n "$f" && "$f" == *.sh && -f "$f" ]]; then
            untracked+=("$f")
        fi
    done < <(collect_untracked_files)
    if (( ${#untracked[@]} > 0 )); then
        shell_syntax_files "${untracked[@]}"
    fi
}

shell_syntax_files() {
    local script
    for script in "$@"; do
        run_cmd bash -n "$script"
    done
}

generated_tasks_all() {
    local manage
    for manage in tasks/*/manage.py; do
        [[ -f "$manage" ]] || continue
        run_cmd uv run --frozen python "$manage" generate --check
    done
}

leaderboard_checks() {
    run_cmd uv run --frozen python leaderboard/cli.py validate
    run_cmd uv run --frozen python leaderboard/cli.py render --check
    run_cmd uv run --frozen pytest -q tests/test_leaderboard.py tests/test_english_only.py tests/test_public_sanitization.py
}

docs_checks() {
    local doc_files=() f
    while IFS= read -r f; do
        [[ -n "$f" && -f "$f" ]] && doc_files+=("$f")
    done < <(git -c core.quotePath=false ls-files -- 'AGENTS.md' 'CLAUDE.md' 'README.md' 'docs/*' '.agents/*' '.claude/*')
    if (( ${#doc_files[@]} > 0 )); then
        run_cmd uv run --frozen pre-commit run --show-diff-on-failure --files "${doc_files[@]}"
    fi
    run_cmd uv run --frozen pytest -q tests/test_english_only.py tests/test_public_sanitization.py
}

tasks_checks() {
    run_cmd uv run --frozen python infra/validate_tasks.py
    generated_tasks_all
    run_cmd uv run --frozen pytest -q \
        tests/test_tasks.py \
        tests/test_repository_contracts.py \
        tests/test_standalone_task_runtime.py \
        tests/test_task_cli_consistency.py \
        tests/test_task_launcher.py \
        tests/test_english_only.py \
        tests/test_public_sanitization.py
}

all_checks() {
    run_cmd uv lock --check
    run_cmd uv run --frozen pre-commit run --all-files --show-diff-on-failure
    local untracked=() f
    while IFS= read -r f; do
        [[ -n "$f" && -f "$f" ]] && untracked+=("$f")
    done < <(collect_untracked_files)
    if (( ${#untracked[@]} > 0 )); then
        run_cmd uv run --frozen pre-commit run --show-diff-on-failure --files "${untracked[@]}"
    fi
    run_cmd uv run --frozen python infra/validate_tasks.py
    generated_tasks_all
    run_cmd uv run --frozen python leaderboard/cli.py validate
    run_cmd uv run --frozen python leaderboard/cli.py render --check
    run_cmd uv run --frozen pytest -q
    shell_syntax_all
}

collect_changed_files() {
    if [[ -n "${CHECK_CHANGED_FILES+x}" ]]; then
        printf '%s\n' "$CHECK_CHANGED_FILES" | sed '/^$/d' | sort -u
        return 0
    fi
    local base_ref="${1:-}"
    if [[ -z "$base_ref" ]]; then
        if git rev-parse --verify -q origin/main >/dev/null; then
            base_ref="origin/main"
        elif git rev-parse --verify -q main >/dev/null; then
            base_ref="main"
        else
            base_ref="HEAD"
        fi
    fi
    {
        if [[ "$base_ref" != "HEAD" ]]; then
            git -c core.quotePath=false diff --name-only "$base_ref...HEAD" 2>/dev/null || true
        fi
        git -c core.quotePath=false diff --name-only HEAD 2>/dev/null || true
        git -c core.quotePath=false ls-files --others --exclude-standard 2>/dev/null || true
    } | sed '/^$/d' | sort -u
}

append_unique() {
    local target_var="$1" item="$2" existing
    eval "for existing in \"\${${target_var}[@]+\"\${${target_var}[@]}\"}\"; do
        [[ \"\$existing\" == \"\$item\" ]] && return 0
    done
    ${target_var}+=(\"\$item\")"
}

append_glob_tests() {
    local pattern="$1" match
    for match in $pattern; do
        if [[ -f "$match" ]]; then
            append_unique pytest_targets "$match"
        fi
    done
}

add_task_manage_check() {
    local task_dir="$1"
    if [[ -f "$task_dir/manage.py" ]]; then
        append_unique manage_targets "$task_dir/manage.py"
    fi
}

add_family_manage_checks() {
    local pattern="$1" manage
    for manage in $pattern; do
        if [[ -f "$manage" ]]; then
            append_unique manage_targets "$manage"
        fi
    done
}

changed_checks() {
    local files=() f
    while IFS= read -r f; do
        [[ -n "$f" ]] && files+=("$f")
    done < <(collect_changed_files "${1:-}")

    if (( ${#files[@]} == 0 )); then
        echo "No changed files; nothing to run."
        return 0
    fi

    local need_all=0 need_leaderboard=0 need_validate_tasks=0 need_english=0
    local precommit_files=() shell_files=() manage_targets=() pytest_targets=()

    for f in "${files[@]}"; do
        if [[ -f "$f" ]]; then
            append_unique precommit_files "$f"
            if [[ "$f" == *.sh ]]; then
                append_unique shell_files "$f"
            fi
        fi

        case "$f" in
            docs/design/terminus2opt-harness-tasks.md)
                need_english=1
                append_glob_tests "tests/test_terminus2opt_*.py"
                ;;
            docs/*|README.md|AGENTS.md|CLAUDE.md|.agents/*|.claude/*)
                need_english=1
                ;;
            leaderboard/*|tests/test_leaderboard.py|.github/workflows/deploy-leaderboard.yml)
                need_leaderboard=1
                need_english=1
                ;;
            scripts/check.sh|tests/test_check_sh.py)
                append_unique pytest_targets "tests/test_check_sh.py"
                need_english=1
                ;;
            scripts/fetch_assets.py|scripts/hf_assets_manifest.json|tests/test_fetch_assets.py)
                append_unique pytest_targets "tests/test_fetch_assets.py"
                need_english=1
                ;;
            tests/test_english_only.py|tests/test_public_sanitization.py)
                need_english=1
                ;;
            tasks/post_training_*/*)
                need_validate_tasks=1
                need_english=1
                if [[ "$f" == tasks/post_training_common/* ]]; then
                    add_family_manage_checks "tasks/post_training_*/manage.py"
                else
                    add_task_manage_check "tasks/$(printf '%s' "$f" | cut -d/ -f2)"
                fi
                append_glob_tests "tests/test_gsm8k*.py"
                append_glob_tests "tests/test_math500.py"
                append_glob_tests "tests/test_post_training_task_names.py"
                append_glob_tests "tests/test_ptb_*.py"
                append_glob_tests "tests/test_compose_mounts.py"
                append_glob_tests "tests/test_env_config.py"
                append_glob_tests "tests/test_audit.py"
                append_glob_tests "tests/test_evaluation.py"
                append_glob_tests "tests/test_fetch_assets.py"
                ;;
            tasks/jev_rsi_*/*)
                need_validate_tasks=1
                need_english=1
                if [[ "$f" == tasks/jev_rsi_common/* ]]; then
                    add_family_manage_checks "tasks/jev_rsi_*/manage.py"
                else
                    add_task_manage_check "tasks/$(printf '%s' "$f" | cut -d/ -f2)"
                fi
                append_glob_tests "tests/test_jev_rsi_*.py"
                append_glob_tests "tests/test_task_runtime_materials.py"
                append_glob_tests "tests/test_compose_mounts.py"
                append_glob_tests "tests/test_env_config.py"
                append_glob_tests "tests/test_cua_regrade.py"
                append_glob_tests "tests/test_fetch_assets.py"
                ;;
            tasks/dualbrain_harness_*/*)
                need_validate_tasks=1
                need_english=1
                add_task_manage_check "tasks/$(printf '%s' "$f" | cut -d/ -f2)"
                append_glob_tests "tests/test_dualbrain_*.py"
                append_glob_tests "tests/test_cua_*.py"
                append_glob_tests "tests/test_task_runtime_materials.py"
                append_glob_tests "tests/test_env_config.py"
                append_glob_tests "tests/test_fetch_assets.py"
                ;;
            tasks/proteingym_*/*)
                need_validate_tasks=1
                need_english=1
                if [[ "$f" == tasks/proteingym_common/* ]]; then
                    add_family_manage_checks "tasks/proteingym_*/manage.py"
                else
                    add_task_manage_check "tasks/$(printf '%s' "$f" | cut -d/ -f2)"
                fi
                append_glob_tests "tests/test_proteingym_*.py"
                append_glob_tests "tests/test_task_runtime_materials.py"
                ;;
            tasks/terminus2opt_*/*)
                need_validate_tasks=1
                need_english=1
                if [[ "$f" == tasks/terminus2opt_common/* ]]; then
                    add_family_manage_checks "tasks/terminus2opt_*/manage.py"
                else
                    add_task_manage_check "tasks/$(printf '%s' "$f" | cut -d/ -f2)"
                fi
                append_glob_tests "tests/test_terminus2opt_*.py"
                ;;
            *)
                need_all=1
                ;;
        esac

        if [[ "$f" == tasks/*/task.toml ]]; then
            need_leaderboard=1
        fi
    done

    if (( need_all )); then
        all_checks
        return 0
    fi

    if (( ${#precommit_files[@]} > 0 )); then
        run_cmd uv run --frozen pre-commit run --show-diff-on-failure --files "${precommit_files[@]}"
    fi
    if (( ${#shell_files[@]} > 0 )); then
        shell_syntax_files "${shell_files[@]}"
    fi
    if (( need_validate_tasks )); then
        run_cmd uv run --frozen python infra/validate_tasks.py
        local manage
        for manage in "${manage_targets[@]+"${manage_targets[@]}"}"; do
            run_cmd uv run --frozen python "$manage" generate --check
        done
        append_unique pytest_targets "tests/test_tasks.py"
        append_unique pytest_targets "tests/test_repository_contracts.py"
        append_unique pytest_targets "tests/test_standalone_task_runtime.py"
        append_unique pytest_targets "tests/test_task_cli_consistency.py"
        append_unique pytest_targets "tests/test_task_launcher.py"
    fi
    if (( need_leaderboard )); then
        run_cmd uv run --frozen python leaderboard/cli.py validate
        run_cmd uv run --frozen python leaderboard/cli.py render --check
        append_unique pytest_targets "tests/test_leaderboard.py"
    fi
    if (( need_english )); then
        append_unique pytest_targets "tests/test_english_only.py"
        append_unique pytest_targets "tests/test_public_sanitization.py"
    fi
    if (( ${#pytest_targets[@]} > 0 )); then
        run_cmd uv run --frozen pytest -q "${pytest_targets[@]}"
    fi
}

usage() {
    echo "Usage: $0 [all|changed [base_ref]|docs|leaderboard|tasks|shell]" >&2
    exit 2
}

mode="${1:-all}"
case "$mode" in
    changed)
        (( $# <= 2 )) || usage
        changed_checks "${2:-}"
        ;;
    all|docs|leaderboard|tasks|shell)
        (( $# <= 1 )) || usage
        case "$mode" in
            all) all_checks ;;
            docs) docs_checks ;;
            leaderboard) leaderboard_checks ;;
            tasks) tasks_checks ;;
            shell) shell_syntax_all ;;
        esac
        ;;
    *)
        usage
        ;;
esac
