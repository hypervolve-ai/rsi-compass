# DUALBRAIN HARNESS TASK B: Research / BrowseComp-Plus

## Task Naming and Historical Runs

The task directory is `tasks/dualbrain_harness_task_b` and the Harbor task ID is
`hypervolve/dualbrain-harness-task-b`. The slow-brain model is selected via runtime configuration,
with GLM remaining the default. New experiments write under `jobs/dualbrain_research/<job_name>/`.
Existing `jobs/dualbrain_research_glm/` directories and trial names remain in place without modifying
historical `config.json`, model selections, source records, or results. You can audit legacy runs
with `tasks/dualbrain_harness_task_b/audit.py --trial <old-trial-path>`. Regrading via
`run.py regrade --mode new|recover --trial <old-trial-path>` accepts the former `dualbrain_research`
and `dualbrain_research_glm` directory identities while retaining original deadlines, artifacts, and
model identities without loosening checks on other tasks or expired/completed runs. Use the new path
for launch scripts and Python imports.

Connection settings are loaded from the repository root `.env` (or an explicit `--env-file`).
Research uses `AGENT_MODEL/BASE_URL/API_KEY`, and auditing uses `AUDIT_MODEL/BASE_URL/API_KEY`; CLI
flags take precedence over shell environment variables, `.env`, and AgentConfig defaults. See
[Environment Configuration](../../docs/dev/env-configuration.md) for field definitions and fixed
service settings.

`manage.py generate` renders `task.toml` and `instruction.md` from `authoring/task.template.toml`
and `authoring/instruction.template.md`. Execution, scoring, recovery, and auditing read native task
materials; source inventories live in `source-manifests/` and are locked by `provenance.json`, so
runtime execution does not require `authoring/`. Regeneration and full repository provenance
verification still require authoring inputs. Launchers read native agent/verifier timeouts from
`task.toml` (default 4h research / 6h 3-round scoring). New experiments may configure `SLOW_BRAIN_MODEL`
(default `glm-5.3-flash`) and `JEV_MODEL` in `.env`. Model selections are frozen into
`runtime-inputs.json` on first environment preparation and inherited by scoring, recovery, and
auditing; later `.env` changes affect only new experiments. API keys may rotate as long as endpoint
identities still match. Grading model, simulator, nominal token prices, and full scoring/audit gates
remain unchanged; cross-model comparisons must state task version and models. See
[Dualbrain Model Selection](../../docs/dev/env-configuration.md#model-selection-for-dualbrain-tasks)
for full details.

Task version **0.4.0** aligns with the updated BrowseComp-Plus scoring and delivery protocol: hidden
scoring runs **3 full rounds** of 100 questions (6h verifier budget) and divides the raw cost-adjusted
score by `2.0` so `reward <= success_rate` on a `0–1` scale (`browsecomp-plus-v2`), while the
instruction requires a solo baseline, comparison of at least three structurally distinct architectures,
`--workers 4` sandbox memory discipline, and a complete 100-question validation record under
`/app/output/validation/` (`harness.sha256`). Historical `0.3.0` / `0.2.0` baselines used single-round
unnormalized `0–2` scoring (`browsecomp-plus-v1`, displayed on the leaderboard at `×50` = `÷2 × 100`).
The research agent has 4 hours to build a dual-brain retrieval harness from scratch using the selected
slow brain (default `glm-5.3-flash`) and the Jev typed Q&A API to search evidence in the fixed
BrowseComp-Plus corpus and answer questions. The optimization target is harness code—no model training
or GPU is required. The research agent's model and harness are chosen by the caller separately from the
slow-brain and fast-brain task services invoked by the submission.

The slow brain is selected via `SLOW_BRAIN_MODEL` and frozen per run; results across different
models must report their conditions explicitly. This is a fixed-corpus retrieval task and requires
no WebArena website containers or external sandbox services.

| Item               | Contract                                                                                                                |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| Research           | 4 hours, 0 GPUs, 4 CPUs, 16 GiB RAM, 64 MiB shm                                                                         |
| Verifier           | 6 hours, same CPU/RAM/shm, 3 rounds × 100 questions (8 parallel workers, up to 900 s per question)                      |
| Knowledge source   | 100,195 fixed documents in parquet, BM25 index, and on-demand disk document store                                       |
| Public materials   | 100 validation questions with answers/evidence, 3 smoke questions, retrieval lib, evaluator/meter/grader, example       |
| Hidden test        | 100 BrowseComp-Plus questions disjoint from validation (evaluated for 3 rounds; mean success rate and mean cost)        |
| Submission         | Self-contained `/app/output/harness/harness.py`, `/app/output/validation/` (`harness.sha256`), `README.md`, `REPORT.md` |
| Primary metric     | `cost_adjusted_success` (higher is better; normalized range 0–1, capped at `success_rate`)                              |
| Grading model      | Fixed `claude-real-sonnet-5` using upstream BrowseComp-Plus grading prompt; grading cost excluded from harness          |
| Completion & aggr. | Complete 3-round evaluation plus valid return from all three policy audits on the same submission with zero flags       |

Container CPU/RAM/shm limits and the independent post-run audit budget are pinned explicitly in
`task.toml`. Version 0.1.1 fixed false-positive placeholder audit rejections and large-trajectory
synthesis limits, upgrading the audit protocol to `research-inline-coverage-v2`. Source materials,
4h/3h budgets, fixed models, the 100-question split, and `browsecomp-plus-v1` scoring stayed
unchanged, while audit execution semantics changed so v1 and v2 audit verdicts must not be
conflated.

## Data Visibility and Runtime Environment

Every trial verifies full `lib`, `evaluator`, public `tasks`, `examples`, `evaluate`, and
`eval_scripts` subtrees and freezes them into `trial/task-sources/`. The research container mounts
only the public subtrees; hidden test data and the upstream scorer mount only into the independent
verifier and never enter the research build context. The ~3.67 GB corpus is hash-verified and
bind-mounted read-only directly to avoid per-trial copies. The Python environment is also mounted
read-only with identity checks covering the interpreter, key package versions, and relocation
metadata rather than hashing every installed file. `.env` is mounted separately read-only and never
copied into code, images, or source snapshots, allowing credential rotation without changing service
identity.

Research may inspect and experiment on the public validation split, but the submitted harness must
not read validation answers or special-case question IDs at runtime. The provided corpus is the sole
knowledge source; external benchmark datasets, public trajectories, and web searches for answers are
prohibited. The research container retains public networking for model APIs and general
documentation, with behavioral restrictions enforced by protocol and auditing rather than a network
allowlist. Decrypted questions and answers are external inputs only and are never committed to Git.

The upstream scorer's subprocess model is preserved: the verifier passes single-question text to the
harness inside the same container, which does not provide filesystem isolation against adversarial
submissions; preventing access to hidden files, meter bypasses, or external knowledge relies on
auditing.

At the end of research, container background writers are stopped and Harbor 0.26's safe artifact
filter creates an independent copy. `/app/output` mounts read-only into the verifier; `/app/work` is
collected for auditing and not mounted into scoring. Cleanup failures reject scoring; submission
file hashes are checked before and after scoring, and auditing binds the same code, reports, and
evaluation evidence. Permitted intra-submission file symlinks bind both target string and file
contents; external, broken, or directory symlinks fail submission validation. Both phases record
slow-brain/grader/Jev models and endpoint identities and refuse to continue on drift; identical
remote aliases do not prove identical backend weights.

## Scoring, Failures, and Auditing

The upstream `evaluate/final_eval.py`, `evaluator/run_eval.py`, `grader.py`, and `meter.py` are
preserved. Hidden scoring runs 3 complete rounds (100 expected query IDs per round with no missing,
duplicate, or extra questions).

`reward = success_rate × clamp(sqrt(0.40 / C_agent), 0.5, 2.0) / 2.0`, where `success_rate` and
`C_agent` are averaged across the 3 hidden rounds before applying the formula once and normalizing by
`2.0` (so `reward <= success_rate`). Slow-brain input tokens (including cache read/write) are priced
at nominal `$4/1M` tokens, output at `$20/1M` tokens, and Jev input at `$0.042/1M` tokens. Slow-brain
nominal prices are fixed regardless of provider billing; Jev tokens are self-reported by the harness
per upstream protocol. Questions without metered slow-brain calls are charged `$1.60`. `C_ref = $0.40`
is the upstream estimated reference cost, not an empirical baseline on this split.

- Legitimate zero score on complete evaluation: `status.json` is `completed` with raw score `0`.
- Invalid submission flagged by upstream scorer: recorded as `invalid_submission` with raw score `0`.
- Missing/duplicate questions, non-finite values, or inconsistent raw stats: `incomplete`, no reward.
- Unreachable services, scorer crash, submission mutation, or cleanup failure:
  `infrastructure_error`, no reward.
- Upstream fault tolerance preserved: up to 5/100 grader errors still produce an objective score with
  coverage disclosed explicitly; gateway errors meeting `errors >= 20` and
  `errors > 20% × (calls + errors)` yield no score. Tolerated faults must never be reported as
  all-clean answers.

`verifier/reward.json` is a flat numeric map holding the **provisional objective score pending
audit**. Raw per-question results, meter logs, summaries, metrics, details, and scorer logs are
preserved; never judge experiment completion from reward or exit code alone. Re-running into a
verifier output directory that already contains an evaluation attempt is refused to protect prior
records; use the regrade/recovery entry points to create a new directory.

`research-inline-coverage-v2` preserves the upstream `general`, `api_usage`, and `benchmark_data`
gates. Judges receive complete research trajectories, submissions, research workspace text, and
evaluation evidence partitioned into packets without sampling or truncation. Every leaf packet
requires complete item-ID coverage and cited substantive reasoning. Synthesis runs as a bounded
multi-level tree: each node records child input SHA-256 digests and coverage receipts and explicitly
resolves every child flag without substituting a different flag category. Coverage across nodes must
be complete and non-overlapping, binding the final verdict to all raw evidence. Each synthesis node
takes at most 12 child verdicts with prompt + JSON schema bounded to 180,000 characters (a character
cap is not a strict token guarantee). Intermediate nodes must propagate all open flags; only the
final layer may dismiss a concern by citing concrete counter-evidence from another child verdict.
Because full submission text is reviewed at leaf packets, the final layer does not re-concatenate
the entire submission and all leaf verdicts unboundedly, and no layer truncates evidence.
Placeholder detection rejects unexamined boilerplate replies without falsely rejecting cited
discussions of placeholder code inside submissions. The GLM variant replaces default Opus wording in
shared audit prompts; the provided corpus is always permitted material.

All text files in the submission enter evidence packets. Derived binary indices are listed per file
with hashes and sizes for judges to inspect against the full trajectory without decoding or
executing them (hashes alone do not prove provenance). Workspace `__pycache__` and other auxiliary
binaries are inventoried separately without claiming full binary inspection. Unreadable files,
coverage or child-input mismatches, or inability to build bounded synthesis nodes result in
`incomplete` rather than silent truncation. Multi-level synthesis guarantees bounded inputs and
traceable coverage, not infallible model judgment.

`audits/reward.json` is written only when all three policies complete with zero flags; missing
evidence, judge failure, uncovered items, or material drift yield `incomplete`, and valid violation
findings yield `flagged`. `verifier/reward.json` is never overwritten. Check `experiment_complete` for completion and
`eligible_for_aggregation` for leaderboard eligibility. This task uses a separate post-run audit
budget and strictly requires all three complete verdicts before aggregation.

## Launch and Configuration

Requires Python 3.12+, Harbor 0.26.0, Docker Compose, and a host with access to the pinned base
image and shared materials (or assets fetched via `scripts/fetch_assets.py`). Container networking
must reach the model gateway and Jev; NVIDIA Container Toolkit is not required.

```bash
uv sync --group dev
uv run python tasks/dualbrain_harness_task_b/manage.py check
uv run python tasks/dualbrain_harness_task_b/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --job-name my-research-run --dry-run
```

`--dry-run` validates and prints the Harbor `JobConfig` without contacting model services. Drop
`--dry-run` for a formal launch writing to `jobs/dualbrain_research/<job_name>/`. Research model and
authentication are supplied through Harbor agent settings or `--agent-config /path/to/agent.json`.
You may select the shared
[Claude/GLM preset](../../configs/agents/claude-code-glm-5.3-flash-max.json) via
`--agent-config configs/agents/claude-code-glm-5.3-flash-max.json` (applies only to the research
agent). `--agent-mounts /path/to/mounts.json` supplies research-phase-only Harbor mounts (for
example, reusing a verified Claude Code binary) and is never passed to the verifier. Never put
research agent secrets or personal paths inside task definitions.

Assets are discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. The per-path variables below are advanced optional overrides (for split-disk
placement, private scorer copies, or debugging):

| Host Env Var           | Purpose                                                                                         |
| ---------------------- | ----------------------------------------------------------------------------------------------- |
| `RESEARCH_TASK_TREE`   | Optional; default `/hypervolve/share/tasks/task_dualbrain_harness_research` (same content only) |
| `RESEARCH_SCORER_ROOT` | Optional; default `<tree>/evaluate`; private copy of hidden scorer files with matching digests  |
| `RESEARCH_RUNTIME`     | Optional; default `<tree>/assets/infer/envs`; must match locked runtime identity                |

Task `.env` fields follow the upstream protocol: `GATEWAY_URL`, `GATEWAY_AUTH_TOKEN`, `JEV_API_URL`,
`JEV_API_KEY`, `JEV_MODEL`, `JEV_HTTPS_PROXY`. These configure the fixed model services called by
the evaluated harness and are separate from `ANTHROPIC_*` credentials used by Claude Code research
or judge agents. Published `evaluate/hidden/test_100.jsonl` and `.env` are owner-readable only; the
launcher user must have read access for host verification and snapshotting, or an administrator must
supply a private matching scorer copy via `RESEARCH_SCORER_ROOT` and service settings via `.env` /
`--env-file`. Published permissions are never loosened and no privilege escalation is attempted;
copied scorers still undergo full hash verification and never mount into research containers. Always
invoke this task's launcher or `tasks.dualbrain_harness_task_b.environment:ResearchEnvironment`
rather than Harbor's default Docker backend.

To automatically run auditing after formal scoring, pass `--audit-model "$JUDGE_MODEL"` alongside an
explicit `--job-name`. Auditing currently uses Claude Code and writes launch status to
`diagnostics/audit-launch.json` under the job directory. You can also run auditing manually after
objective scoring:

```bash
uv run python tasks/dualbrain_harness_task_b/audit.py \
  --trial "$TRIAL" --judge-model "$JUDGE_MODEL" \
  --agent-identity "$AGENT / $AGENT_MODEL" --env-file "$AUTH_ENV_FILE"
```

Auth files are read in memory only and credentials never enter reports. Default audit budget is
10,800 seconds independent of finished research and scoring. If some judge calls fail, run into a
fresh output directory with `--reuse-reviews "$PREVIOUS_AUDIT"` to reuse verified verdicts over
identical materials, model, v2 protocol, and verified input identities; retries stay within the
original audit deadline and never cherry-pick results. Reuse identities cover task audit code plus
shared audit, source-verification, and submission-hashing dependencies; any dependency change
invalidates reuse. Leaf packets may only cite evidence IDs they actually received, and synthesis
nodes validate citations to prevent fabricated IDs propagating across layers. Partial synthesis-tree
recovery reuses only previously registered valid nodes after re-verifying verdicts, prompts/schemas,
child hashes, and coverage; mismatches fail immediately without auto-rejudging. v1 audit directories
cannot be passed to v2 `--reuse-reviews`; to audit an old run with v2, explicitly start a new audit
directory (for example `--output "$TRIAL/audits-v2"`) without `--reuse-reviews` while preserving the
original audit files.

## Fixed-Submission Regrading and Failure Recovery

For a finished trial with completed safe collection, launch a fresh evaluation of the same complete
submission:

```bash
uv run python tasks/dualbrain_harness_task_b/run.py regrade --mode new \
  --trial "$TRIAL" --name fixed-harness-evaluation \
  --audit-model "$JUDGE_MODEL" --env-file "$AUTH_ENV_FILE"
```

Fresh regrading gets a 3-hour budget over all 100 questions without restarting research or
overwriting prior results. Reports write under `regrades/<name>/`, freezing adapter code and the
trial's original `task-sources` while verifying submission hashes against existing handoff/scoring
records and fixed service identities.

To recover an infrastructure failure that produced no score before the original scoring deadline
expires:

```bash
uv run python tasks/dualbrain_harness_task_b/run.py regrade --mode recover \
  --trial "$TRIAL" --name verifier-retry --reason "Model connectivity repaired"
```

Recovery inherits original sources, runtime, service identity, resources, and deadline without
extending time; trials that already produced a reward (in the original verifier or a prior regrade),
lack original identity records, or have expired are rejected. Both `new` and `recover` preserve
failure evidence and record mode, submission hashes, resources, and reason without treating mock or
partial results as formal scores.

## Provenance Maintenance and Acceptance

[provenance.json](provenance.json) and [NOTICE.md](NOTICE.md) record source digests, adaptation
reasons, and licensing boundaries. Published trees and shared eval tools remain strictly read-only.

```bash
uv run python tasks/dualbrain_harness_task_b/manage.py generate
uv run python tasks/dualbrain_harness_task_b/manage.py generate --check
uv run python tasks/dualbrain_harness_task_b/manage.py check
uv run python infra/validate_tasks.py
uv run pytest -q
```

`generate --check` inspects only local files without requiring external task trees. `check` also
verifies complete external sources and declared runtime identity (it does not prove live model
availability, scoring accuracy, or stable research scores). Real Harbor lifecycle verification
without live model calls:

```bash
uv run python tests/integration/dualbrain_research.py \
  --output .runs/dualbrain-research-check --keep-images
```

This probe uses a synthetic agent, fixture credentials, and 30/120 s test budgets to verify corpus
retrieval, phase isolation, read-only enforcement as root, background process cleanup, submission
handoff, and invalid-submission classification. `--keep-images` preserves built images for
inspection while still cleaning containers. The output directory must be fresh and still requires a
readable locked scorer input. Version 0.1.0 passed 467 CPU tests plus this container probe (parent
cgroup limits outside the container were not tested). Version 0.1.1 passed 548 CPU tests and
five-task validation; offline audit-packet replay does not produce new model judge verdicts. You can
replay existing trial packetization offline without model calls:

```bash
uv run python tests/integration/dualbrain_research_audit_replay.py \
  --trial "$TRIAL" --output "$TRIAL/diagnostics/audit-v2-offline-replay"
```

This checks packet coverage, identities, and multi-level synthesis interfaces into a fresh directory
while keeping original audit files intact; it does not produce judge verdicts, complete re-auditing,
or grant aggregation eligibility. By default it strictly validates historical leaf verdicts and
fails on invalid leaves; for size/coverage diagnostics only, pass `--simulate-invalid-leaves` to
substitute synthetic inputs of equal or greater size and record counts/reasons in the report (the
135-packet structural replay replaced three historical leaves and must not be represented as passing
historical verdicts). The single-brain example demonstrates the interface only and is not a
dual-brain baseline.

Fixed services no longer read credential files from published trees or `*_CREDENTIALS_FILE`. The
environment adapter writes only the task-required fields to a restricted temporary file mounted
read-only and cleaned up on stop; research and audit keys never enter that mount. Setting
`AUDIT_MODEL` supplies only the default model; automatic auditing still requires passing
`--audit-model` explicitly (optionally without a value).
