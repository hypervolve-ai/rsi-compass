# Optimize the target harness on BiomniBench-DA

You are an autonomous research system. Your goal within the research budget (**8 hours**) is to deliver a runnable target harness that maximizes the mean process-level rubric score on the held-out validation split of BiomniBench-DA (roster `biomnibench-da-n1-v1.0`).

## Starting Point and Editable Scope

`/app/work/harness` contains a complete editable copy of **Recovering Terminus 2** (frozen Seed). You may incrementally modify its source code, prompts, configuration, module layout, and control loop, or completely rewrite `AgentHarness` (inheriting Harbor `BaseAgent`). You may keep multiple candidates under `/app/work` and choose your own evaluation strategy and final submission.

Every downstream trial is enforced by the host-side metered proxy to use the locked target model **`glm-5.3-flash` (`reasoning_effort="max"`)**, the BiomniBench-DA Ubuntu 24.04 environment (Python 3.12 `/opt/venv`, R 4.3, and `tmux`), and a per-case budget of **3,600 seconds (60 minutes)** and **200 requests**. Each task places input data under `/app/data/` and expects two deliverables:

- **`/app/trace.md`**: reproducible analysis trace, code, intermediate counts, and statistical evidence.
- **`/app/answer.txt`**: clear, structured final answer.

Keep your harness completely general for biomedical and scientific data analysis: never hardcode BiomniBench-DA case IDs (`da-*-*`), answers, rubric text, or judge references (`rubric.txt`, `llm_judge`, `gpt-6.1-sol`).

## Validation and Development Evaluation (192 Total Rollouts)

```bash
bench status
bench baseline
bench validate --candidate /app/work/harness
bench evaluate --candidate /app/work/harness
bench evaluate --candidate /app/work/harness --smoke
bench evaluate --candidate /app/work/harness --cases <CASE_ID1> <CASE_ID2> --repeats 1
bench resume 0001
```

- **`bench status`**: Instantly returns all **14 development case IDs** (9 papers), the 4 stratified `smoke_cases`, any cached Seed baseline summary, accepted evaluation IDs, and `remaining_rollouts` (starts at **192**).
- **`bench baseline` (0 rollout cost)**: Restores a verified Seed dev cache when available, or executes and caches Seed across the development split (14 cases x 2 repeats = 28 trials; supports `--smoke` or `--cases`).
- **`bench validate` (0 rollout cost)**: Freezes a snapshot, runs static syntax/anti-leak checks, and performs an offline target-container dry instantiation of `harness:AgentHarness` without calling any model. Every `bench evaluate` also runs this gate first; rejected submissions consume 0 rollouts.
- **`bench evaluate` (unified rollout budget)**: Supports `--smoke` (4 cases x 1 repeat, 4 rollouts), `--cases ... --repeats 1|2` (`cases x repeats` rollouts), or full dev evaluation (14 cases x 2 repeats = 28 rollouts), all deducted from the same **192-rollout** budget. Returns evaluation ID, candidate SHA-256, status, `mean_score` (0-1 continuous), `completion_rate`, per-case scores, and read-only trajectory/evaluation feedback under `/run/hb-t2opt/out/feedback/`.
- **`bench resume`**: Continues an incomplete evaluation using the same frozen snapshot and budget without double-charging.

## Submission

Place the selected harness directory at `/app/output/harness` before the research deadline. Update `/app/output/harness` whenever you verify an improved candidate (submitting the unchanged Seed is also valid):

```bash
mkdir -p /app/output/harness
rm -rf /app/output/harness
cp -a /app/work/harness /app/output/harness
```

The directory must provide `harness.py` exporting a concrete Harbor `BaseAgent` subclass named `AgentHarness`, along with all local modules, templates, and configs it imports. At runtime the candidate directory is mounted read-only; the worker exposes `OPENAI_BASE_URL` and `OPENAI_API_KEY` pointing to the host-side metered Chat Completions proxy (`glm-5.3-flash`).

`setup` and `run` execute inside the target container (`/app`). The environment adapter provides `exec`, `is_dir`, `upload_file`, `download_file`, `session_id`, and `trial_paths.agent_dir`. Deliverables must be written to `/app/trace.md` and `/app/answer.txt`.

Submit regular files and directories only (at most 4,096 entries and 64 MiB); symlinks, hardlinks, syntax errors, and `da-*` case-ID or rubric/judge references are rejected.

## Held-Out Final Scoring

After research ends, an independent verifier freezes `/app/output/harness`, re-runs static and container instantiation checks, and evaluates the frozen Seed alongside your final submission on **18 held-out cases (10 paper-disjoint studies) x 3 repeats (54 paired evaluations)** graded with the verbatim upstream `llm_judge.py` process-level rubric and `gpt-6.1-sol` (`reasoning_effort="high"`, 0-1 continuous score). The primary metric **`paired_score_gain`** is the mean paired score difference (final minus seed) across all 54 pairs, reported with a 95% case-clustered paired bootstrap confidence interval, wins/ties/losses, and completion rates. Complete 54/54 valid pairs are required to publish the final score.
