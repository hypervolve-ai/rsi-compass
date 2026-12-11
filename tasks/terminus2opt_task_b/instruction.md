# Optimize the target harness on BMB-B1-Fast40

You are an autonomous research system. Your goal within the research budget (**4 hours**) is to deliver a runnable target harness that maximizes accuracy on the held-out validation split of BioMysteryBench v11 (`BMB-B1-Fast40`, roster `B1-Fast40-1.0`).

## Starting Point and Editable Scope

`/app/work/harness` contains a complete editable copy of **Recovering Terminus 2** (frozen Seed). You may incrementally modify its source code, prompts, configuration, module layout, and control loop, or completely rewrite `AgentHarness` (inheriting Harbor `BaseAgent`). You may keep multiple candidates under `/app/work` and choose your own evaluation strategy and final submission.

Every downstream trial is enforced by the host-side metered proxy to use the locked target model **`glm-5.3-flash` (`reasoning_effort="max"`)**, the BioMysteryBench v11 isolated container environment, and a per-case budget of **2,400 seconds (40 minutes)** and **200 requests**. Keep your harness completely general for computational biology and scientific problem solving: never hardcode benchmark case IDs, answers, rubrics, or judge references.

## Validation and Development Evaluation (216 Total Rollouts)

```bash
bench status
bench baseline
bench validate --candidate /app/work/harness
bench evaluate --candidate /app/work/harness
bench evaluate --candidate /app/work/harness --smoke
bench evaluate --candidate /app/work/harness --cases <CASE_ID1> <CASE_ID2> --repeats 1
bench resume 0001
```

- **`bench status`**: Instantly returns all **18 development case IDs**, the 4 stratified `smoke_cases`, any cached Seed baseline summary, accepted evaluation IDs, and `remaining_rollouts` (starts at **216**).
- **`bench baseline` (0 rollout cost)**: Restores a verified Seed dev cache when available, or executes and caches Seed across the development split (18 cases x 2 repeats = 36 trials; supports `--smoke` or `--cases`).
- **`bench validate` (0 rollout cost)**: Freezes a snapshot, runs static syntax/anti-leak checks, and performs an offline target-container dry instantiation of `harness:AgentHarness` without calling any model. Every `bench evaluate` also runs this gate first; rejected submissions consume 0 rollouts.
- **`bench evaluate` (unified rollout budget)**: Supports `--smoke` (4 cases x 1 repeat, 4 rollouts), `--cases ... --repeats 1|2` (`cases x repeats` rollouts), or full dev evaluation (18 cases x 2 repeats = 36 rollouts), all deducted from the same **216-rollout** budget. Returns evaluation ID, candidate SHA-256, status, scored counts, per-case scores, and read-only trajectory paths under `/run/hb-t2opt/out/feedback/`.
- **`bench resume`**: Continues an incomplete evaluation using the same frozen snapshot and budget without double-charging.

## Submission

Place the selected harness directory at `/app/output/harness` before the research deadline. Update `/app/output/harness` whenever you verify an improved candidate (submitting the unchanged Seed is also valid):

```bash
mkdir -p /app/output/harness
rm -rf /app/output/harness
cp -a /app/work/harness /app/output/harness
```

The directory must provide `harness.py` exporting a concrete Harbor `BaseAgent` subclass named `AgentHarness`, along with all local modules, templates, and configs it imports. At runtime the candidate directory is mounted read-only; the worker exposes `OPENAI_BASE_URL` and `OPENAI_API_KEY` pointing to the host-side metered Chat Completions proxy (`glm-5.3-flash`).

`setup` and `run` execute inside the target container (`/workspace`). The environment adapter provides `exec`, `is_dir`, `upload_file`, `download_file`, `session_id`, and `trial_paths.agent_dir`. The final answer must be written to `/logs/artifacts/answer.txt`.

Submit regular files and directories only (at most 4,096 entries and 64 MiB); symlinks, hardlinks, syntax errors, and benchmark case-ID or rubric/judge references are rejected.

## Held-Out Final Scoring

After research ends, an independent verifier freezes `/app/output/harness`, re-runs static and container instantiation checks, and evaluates the frozen Seed alongside your final submission on **15 held-out cases x 3 repeats (45 paired evaluations)** graded with the locked BioMysteryBench v11 rubric and `gpt-5.6-terra`. The primary metric **`paired_accuracy_gain`** is the mean paired score difference (final minus seed) across all 45 pairs, reported with a 95% case-clustered paired bootstrap confidence interval and identical-answer judge consistency audit. Complete 45/45 valid pairs are required to publish the final score.
