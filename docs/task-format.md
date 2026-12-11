# Task authoring

Use [Harbor's native task format](https://docs.harborframework.com/tasks/overview)
as the public contract. Keep task definitions independent of HyperVolve's
internal runner, cluster endpoints and personal filesystem paths.

Each directory directly under `tasks/` contains one research task. Put the
trainable model, scoring protocol, budget and hardware in its metadata and task
card. Different research-agent models and harnesses are run settings. A change
to the trainable base model or scoring protocol needs an explicit task version
or a separate task rather than silently replacing an existing result definition.

Required repository files:

| File                     | Purpose                                                    |
| ------------------------ | ---------------------------------------------------------- |
| `task.toml`              | Harbor schema, resources, timeouts and collected artifacts |
| `instruction.md`         | Objective, visible assets, submission path and rules       |
| `environment/Dockerfile` | Buildable environment with pinned inputs                   |
| `tests/test.sh`          | Verifier entry point that writes Harbor rewards            |
| `README.md`              | Task card, execution instructions and limitations          |
| `provenance.json`        | Source revisions and checksums for imported files          |

Provide `solution/solve.sh` when a meaningful reference or baseline is available.
State which it is. Preserve upstream license notices alongside imported files.

Each task declares whether auditing is required, its protocol, completion criteria
and aggregation rules in `task.toml` metadata and its README. For example,
[POST-TRAINING TASK B](../tasks/post_training_task_b/README.md#regrade-and-audit) declares
`audit_status = "post_run_required"` and `audit_protocol = "harbor-codex-readonly-v1"`.
These are task metadata, not Harbor lifecycle hooks; document how the required
steps are executed. Other tasks may select different audits or require none.

PTB tasks with their own post-run audit entry points declare `audit_materials` in
`provenance.json`. It points to the locked external subtree containing the
original prompts, helpers and `spec.json` audit context. Trial audits use that
trial’s frozen sources, not a newly copied collection of audit files.
Run the matching task’s `tasks/<task>/audit.py`; use its `reuse` command for an
identical checkpoint. Shared audit mechanisms live in `infra/audit.py`; judge
policies, evidence filters and aggregation rules belong to the task.

Use a [separate verifier](https://docs.harborframework.com/tasks/separate-verifier)
for research tasks. Declare every required submission path in top-level
`artifacts`; the verifier receives it at that same path. Reusing the agent image
in a fresh container is suitable when evaluation assets are already public. Use
`tests/Dockerfile` or `tests/docker-compose.yaml` for an independent verifier
definition. These mark tests as bundled in Harbor 0.26: supply `/tests/test.sh`
through the image or a verifier-only mount; Harbor will not upload it automatically. Private data must never enter the agent build
context.

The test script writes numerical rewards to `/logs/verifier/reward.json` or
`reward.txt`. Keep evaluation errors and audit status in a separate report;
strings and nested audit objects do not belong in Harbor's reward mapping.
Require complete evaluation before accepting a score, and preserve raw metrics.
Document which task data is visible to the agent; a separate verifier alone does
not make a public benchmark hidden.

Validate before submitting a task change:

```bash
uv run python infra/validate_tasks.py
uv run pytest -q
```

These checks do not build GPU images or establish score reproducibility. Run the
task's baseline on its declared hardware before reporting comparative results.
