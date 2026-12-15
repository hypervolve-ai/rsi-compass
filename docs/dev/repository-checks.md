# Local and CI Checks

[Check tasks](../../.github/workflows/check.yml) runs on pull requests and pushes to `main`.
New commits on the same branch cancel superseded checks; the workflow requires only read access to the repository.
CI uses Python 3.12, uv 0.13.9, the repository's `uv.lock`, and the hook versions pinned in pre-commit, caching uv downloads and pre-commit environments. Dependency changes must commit both `pyproject.toml` and `uv.lock`.

## Running Locally

Use the deterministic wrapper script from the repository root:

```bash
# Fast diff-routed checks during iteration (docs, leaderboard, single task, or automatic escalation)
bash scripts/check.sh changed

# Full CI-equivalent suite before opening a PR
bash scripts/check.sh all

# Scoped subcommands
bash scripts/check.sh docs
bash scripts/check.sh leaderboard
bash scripts/check.sh tasks
bash scripts/check.sh shell
```

`bash scripts/check.sh all` runs the same checks as CI (plus `leaderboard/cli.py validate` and
`render --check`, and `pre-commit`/`bash -n` on any untracked files) from the repository root:

```bash
uv lock --check
uv sync --frozen --group dev
uv run --frozen pre-commit run --all-files --show-diff-on-failure
uv run --frozen python infra/validate_tasks.py
for task in tasks/*/manage.py; do
  uv run --frozen python "$task" generate --check || exit
done
uv run --frozen pytest -q
bash -euo pipefail -c '
  git ls-files -z -- "*.sh" | while IFS= read -r -d "" script; do
    bash -n "$script"
  done
'
```

`uv lock --check` rejects stale lockfiles; `--frozen` uses the existing resolution without rewriting the lockfile.
Locally, the project supports Python 3.12+; to reproduce the CI interpreter, set `UV_PYTHON=3.12` before the uv commands above.
You can also set `UV_PROJECT_ENVIRONMENT=.runs/check-python312` to preserve your existing development environment.

Pre-commit auto-fixes cause the current run to fail; review the edits and re-run until every check passes.
`--all-files` and the shell check enumerate Git-tracked files. New files not yet added to Git must be passed explicitly to `pre-commit run --files <files...>`, and new shell scripts should also be verified with `bash -n <file>`.
Generated-file and provenance checks are read-only. For tasks with templates, use the task maintenance entry point to regenerate files. JEV tasks maintain `instruction.md` and `task.toml` directly. Review any changes to these files and update the corresponding SHA-256 entries in `provenance.json` before running `uv run python infra/validate_tasks.py` (add `--external` and a task path to check installed assets).

## Repository Structural Contracts

[test_repository_contracts.py](../../tests/test_repository_contracts.py) runs with the full pytest suite and can also be run standalone:

```bash
uv run --frozen pytest -q tests/test_repository_contracts.py
```

Covers conventions that are easily broken when moving or renaming files:

- Repository script paths explicitly written in `infra/`, `campaigns/`, `evolution/`, and task-local Python/Shell files still exist (excluding upstream `authoring/`).
- Build directories, Dockerfiles, local bind sources, and explicit `COPY` files for both phases still exist.
- Local Python/Shell script references directly under `/opt/` and `/tests/` are provided by `COPY` or phase mounts. `HB_TASK_TESTS_DIR` points to the frozen copy of task-local tests, whose copy identity is verified separately by existing adapter tests.
- All tasks' `run`, any `manage` and `audit`, and shared validation/audit CLIs return `--help` in a subprocess invoked from outside the repository without `PYTHONPATH` or model credentials.
- Negative test cases for renamed `COPY` inputs must be rejected by the check, covering both shell-form and JSON-form `COPY` syntax.

The `COPY` check covers currently used explicit local files and absolute target paths. When introducing new syntax such as directories, wildcards, build args, or `--from`, extend the check accordingly; it neither replaces full Docker parsing and building nor interprets `.dockerignore`. External material mounts verify only declared targets and do not access shared trees in CPU CI.
These checks do not run CLI research/scoring commands, build images, call models, or use GPUs.
Real images, mount permissions, service connectivity, and complete scoring are still verified through each task's integration acceptance checks.

`tests/test_standalone_task_runtime.py` additionally validates dry-runs, native runtime configs, and adapter imports for all tasks—plus Claude/Codex loading and cleanup of existing experience packages—in a copy lacking `campaigns/` and `evolution/`.
`tests/test_ptb_skills_campaign.py` checks campaign config references, budgets, and recovery rejection after orchestration/evolution code changes.
These CPU tests do not execute formal research, scoring, or evolution, and do not modify existing `jobs/`.

Real Docker acceptance for the two ProteinGym tasks uses `tests/integration/proteingym_trial.py` after preparing assets with `prepare_assets.py`; its three modes check phase isolation, allowlist egress, and the full scoring pipeline, while `--environment cpu-probe` checks contracts only on hosts without an NVIDIA runtime (and does not constitute GPU scores).
See the [development log](proteingym-science-tasks.md) for empirical records.
