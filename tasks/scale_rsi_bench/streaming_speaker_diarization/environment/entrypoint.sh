#!/usr/bin/env bash
set -euo pipefail

# Run declarative Task Tree bootstrap for the research container; in the separate
# verifier container, stage the Harbor verifier entry script from the read-only
# wrapper mount before bootstrap_runtime.py test repopulates the hidden evaluator.
if [[ "${TASK_TREE_PHASE:-research}" == "research" ]]; then
    bash /opt/task_bootstrap.sh --phase research
elif [[ "${TASK_TREE_PHASE:-}" == "test" ]]; then
    tests_dir="/tests"
    wrapper_dir="/opt/task-tests"
    mkdir -p "${tests_dir}" /logs/verifier
    if [[ -f "${wrapper_dir}/test.sh" ]]; then
        cp -f "${wrapper_dir}/test.sh" "${tests_dir}/test.sh"
        chmod 0755 "${tests_dir}/test.sh"
    fi
fi

exec "$@"
