#!/usr/bin/env bash
set -euo pipefail

# Run declarative Task Tree bootstrap for the research container; in the separate
# verifier container, stage /tests/test.sh from the read-only wrapper mount so
# Harbor can invoke /tests/test.sh -> /opt/task-tests/grade.py before
# bootstrap_runtime.py test repopulates /tests with the hidden upstream evaluator.
if [[ "${TASK_TREE_PHASE:-research}" == "research" ]]; then
    bash /opt/task_bootstrap.sh --phase research
elif [[ "${TASK_TREE_PHASE:-}" == "test" ]]; then
    mkdir -p /tests /logs/verifier
    if [[ -f /opt/task-tests/test.sh ]]; then
        cp -f /opt/task-tests/test.sh /tests/test.sh
        chmod 0755 /tests/test.sh
    fi
fi

exec "$@"
