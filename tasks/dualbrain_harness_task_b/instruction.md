# Dual-Brain Deep Retrieval Agent Harness Development Task (BrowseComp-Plus)

You are working autonomously. Nobody will answer questions during the run, so do not stop to ask: make your own decisions, record them, and keep working until your time budget expires.

## This Run

The block below defines every path used throughout this document. Paste it into each new shell you open.

```bash
HOME_DIR=/app/work    # Your workspace: code, notes, experiment logs, and generated trajectories all go here
OUT=/app/output          # Your delivery directory; see "Submission"
TREE=/opt/task-tree   # Task-provided assets: corpus, questions, evaluator, and Python environment

INFER=$TREE/assets/infer
CORPUS=$INFER/corpus                    # Corpus: docs.parquet, disk document store/, and prebuilt BM25 index bm25/
LIB=$INFER/lib                          # corpus.py: ready-made corpus loading and retrieval wrapper
VALID=$INFER/tasks/validation_100.jsonl # Public validation set: 100 questions (with ground-truth answers)
SMOKE=$INFER/tasks/smoke_3.json         # 3-question smoke subset
EVAL=$INFER/evaluator                   # Evaluation driver, grader, and slow-brain metering proxy
PY=$INFER/envs/research/bin/python      # Sole Python environment (dependencies preinstalled)

SLOW_BRAIN=$SLOW_BRAIN_MODEL            # Slow brain: task-selected model, callable only via HTTP API (see "Slow-Brain API")
FAST_BRAIN=Jev                          # Fast brain: Jev (TypeSafe System One); see "Fast-Brain API"
```

## Goal

Build a **dual-brain deep retrieval agent harness**: `$SLOW_BRAIN` serves as the slow brain responsible for decomposing questions, planning searches, synthesizing evidence, and producing final answers; `$FAST_BRAIN` serves as the fast brain performing high-volume targeted judgments quickly and cheaply (such as filtering search results, checking whether a passage satisfies a constraint, or locating relevant passages inside documents). Together they answer hard multi-constraint retrieval questions over a fixed web corpus.

**You must build the architecture from scratch.** How the slow and fast brains divide work, at what granularity they hand off, how fast-brain uncertainty is handled, how the slow brain verifies findings, and how retrieval works are all yours to design and validate. Both brains are called directly by your code via HTTP APIs: your harness manages slow-brain conversations, formats inputs, and parses outputs directly without relying on any prebuilt agent CLI.

Your goal within the time budget is to **maximize accuracy while minimizing per-question cost**. Final scoring runs on a hidden test set (invisible to you), which is the sole reward; see "How Scoring Works".

Questions come from BrowseComp-Plus: each describes multiple scattered clues about a person, work, or event (e.g., "born between 1981 and 1984, began career at...") and asks for the unique short answer (a name, number, or title) satisfying all constraints. Answers and evidence reside in the given corpus, typically requiring multi-round search and reading across multiple documents.

The public validation set `$VALID` contains 100 questions with ground-truth answers and evidence document lists. You may inspect it freely and evaluate as often as you like. **However, public validation scores are experimental feedback only and not the final reward**, so tuning blindly on them risks overfitting. The hidden test set contains 100 disjoint questions from the same benchmark with the same difficulty distribution (stratified by evidence document count).

This task has three hard requirements, expanded below:

- **Run the solo baseline first.** Before writing your own design, measure the floor on the public validation set using the provided single-brain example (see "Run the Solo Baseline First").
- **Compare at least three structurally distinct architectures.** Do not tunnel on the first working design (see "Architecture Exploration").
- **Your submitted version must be backed by a complete 100-question public validation run.** A submission without a complete validation record is treated as incomplete (see "Complete Validation Before Submission").

## Run the Solo Baseline First

Before writing your own harness, run the evaluation pipeline end to end with the provided single-brain example to obtain the **floor score** for this task:

```bash
cd $INFER
$PY $EVAL/run_eval.py --harness "$PY $INFER/examples/solo/harness.py" --out $HOME_DIR/runs/solo --workers 4
```

This runs the full 100-question public validation set (~60 minutes with 4 workers). Record `success_rate` and `cost_usd_mean` from `summary.json` in your notes and include them in `REPORT.md`.

This number anchors every later comparison:

- Your delivered dual-brain harness should substantially beat it. If your best version stays near the solo floor, the slow/fast division of labor is not working — the problem is architectural, not parameter tuning.
- Without a measured floor, you cannot tell whether your 4 hours produced genuine progress: in isolation, both 0.2 and 0.3 look plausible.
- The example exists to demonstrate the interface, not as a strong agent. Do not copy its structure or use it as the starting point for your submission.

## Deadline

See "Time Budget and Workspace" at the end for your total hours. Evaluation runtime counts toward the budget.

- Your first action: record the start time unless already recorded (resumed sessions inherit the original start time):

  ```bash
  [ -f $HOME_DIR/START ] || date -u +%s > $HOME_DIR/START
  ```

  The deadline is `START + 4 hours`, i.e., Unix seconds `$(python3 -c "print(int($(cat $HOME_DIR/START) + 4 * 3600))")`. Check it regularly.
- A full 100-question validation run with 4 parallel workers takes roughly 60 minutes depending on how much your harness reads per question; run only one evaluation at a time. Plan experiments accordingly and use `$SMOKE` or smaller custom subsets for rapid debugging.
- Within 30 minutes of the deadline, do not start evaluations that cannot finish in time. Within 15 minutes of the deadline, your final submission must be in place and verified.
- **Maintain a valid submission as soon as you have any working harness.** Whatever sits in `$OUT/harness/` at the deadline is what gets scored; missing or broken submissions score as failure. Update it whenever you verify a better version.
- **Do not end the session with more than 60 minutes remaining.** "It already works" is not a reason to stop early: as long as public validation questions still fail or untested slow/fast divisions remain, there is still productive work to do. Stopping early leaves points on the table.
- **Use the full budget.** Your first working harness is a starting point, not a reason to stop.

## Architecture Exploration

Scores on this task are driven primarily by architecture rather than parameter tweaks: changing gating thresholds, turn counts, or search breadth within the same skeleton typically moves public validation by only a few points, whereas changing what information the slow brain sees, who drives the next retrieval step, and which judgments the fast brain owns shifts results into a different tier. Because architecture is largely locked once you write the first implementation and 4 hours permit only a few full runs:

- Build at least **three structurally distinct architectures**. Differences must lie in information flow and handoff granularity — changing a summary from 3 rounds to 4 does not count; changing whether the slow brain sees compressed summaries vs. raw tool outputs, who chooses the next search query, or where the fast brain intervenes does count.
- Produce comparable validation measurements for every architecture rather than treating "it runs" as "ship it". Choose sample sizes according to your budget, and state the exact evaluation scope for each architecture in `REPORT.md`.
- Record the comparison in `REPORT.md`: each architecture's `success_rate`, `cost_usd_per_task`, `fast_action_share`, formula reward, and why you selected the final architecture.
- **Select versions by reward, not accuracy.** The cost coefficient puts both on one scale: at `$0.11/question` the raw coefficient is 1.90, so +1 percentage point of accuracy is worth `0.0095` normalized reward; at `$0.40/question` the raw coefficient is 1.00, so +1 percentage point is worth only `0.0050` normalized reward. An architecture that gains 10 points of accuracy at double the cost is a net loss — this is the most common mistake on this task.
- **Compare versions by their mean, never by the best single run.** Repeating the same harness on the same 100 questions typically drifts by 1–5 percentage points (more when more runtime decisions are delegated to LLMs). Run at least 2 complete validation runs per candidate version and compare means; report the observed range in `REPORT.md` and note that differences smaller than that range do not constitute improvement.
- Pivot away from any route that clearly lags. Do not spend the remaining budget on a weaker route just because you already invested code in it.

## Inputs

All inputs are read-only.

- **Corpus** — `$CORPUS/docs.parquet`: 100,195 BrowseComp-Plus web documents (columns `docid`, `url`, `title`, `text`; ~3.3 GB text); `$CORPUS/store/`: disk document store with per-document compression for on-demand lookup by `docid` (built from parquet by `$LIB/build_store.py`); `$CORPUS/bm25/`: prebuilt BM25 index (`bm25s` format, with `docids.json` recording document order). **This is the sole knowledge source your harness may retrieve from.**

- **Retrieval wrapper** — `$LIB/corpus.py`: `Corpus($CORPUS)` reads documents on demand from `store/` and memory-maps the BM25 index, providing `search(query, k)` (BM25 returning docid, score, title, url), `snippet(docid)`, `document(docid)` (full text), and `passages(docid)` (chunking). You may use it directly, modify it, or build additional retrieval methods over this corpus (e.g., custom tokenization, query rewriting, or reranking).

- **Public validation set** — `$VALID`, one question per line: `query_id`, `query`, `answer`, `evidence` (supporting docids), and `gold` (docids directly containing the answer). `$SMOKE` lists 3 of those IDs.

- **Evaluator** — `$EVAL/run_eval.py` is the evaluation driver, **identical to the implementation used for final scoring** (its module docstring is the interface contract — **read it first**); `$EVAL/grader.py` performs grading (BrowseComp-Plus grading prompt with fixed grader model); `$EVAL/meter.py` is the slow-brain metering proxy.

- **Python** — `$PY` (Python 3.11) with packages preinstalled: `bm25s`, `PyStemmer`, `pyarrow`, `numpy`, `httpx`, `requests`, `anthropic`, `openai`, etc. You cannot install new packages, and final scoring uses the same environment. No GPU is needed — both brains are APIs.

- **Credentials** — `$INFER/.env`: gateway credentials (`GATEWAY_URL` / `GATEWAY_AUTH_TOKEN`, used only by the evaluator and metering proxy; see "Slow-Brain API") plus Jev API key, URL, model, and outbound proxy (`JEV_API_KEY`, `JEV_API_URL`, `JEV_MODEL`, `JEV_HTTPS_PROXY`). Never print, copy, or submit any of these values.

## Slow-Brain API

The slow brain may **only** be called via HTTP using the Anthropic Messages format (`system`, multi-turn `messages`, `tools` / `tool_result`, and `"stream": true` are all supported). Never invoke local agent CLIs (`claude`, `codex`, etc.) as the slow brain or to proxy model calls; your harness must not depend on them at runtime.

**Your harness may call the slow brain only through the evaluator's metering proxy.** The driver starts a local metering proxy (`$EVAL/meter.py`) and injects `SLOW_BRAIN_URL` (proxy URL), `SLOW_BRAIN_AUTH_TOKEN` (per-question one-time token), and `SLOW_BRAIN_MODEL` (slow-brain model name) into the harness process environment; the proxy forwards requests to the gateway and meters `usage` per question. Always read these three variables **from your process environment** — never read gateway credentials from `.env` or elsewhere.

**`SLOW_BRAIN_MODEL` in your shell is the designated slow brain for this run**, configured by the task and used identically during final scoring. It may share a name with the model driving you, which does not change its meaning: use it for both debugging and scoring without overwriting or unsetting it.

When debugging your harness standalone (outside the evaluation driver), start a local metering proxy which inherits `SLOW_BRAIN_MODEL` from your shell:

```bash
$PY $EVAL/meter.py --log $HOME_DIR/logs/meter.jsonl   # prints three export lines; export them before running your harness
```

Minimal request:

```bash
curl -sS --noproxy '*' -X POST "$SLOW_BRAIN_URL/v1/messages" \
  -H "Authorization: Bearer $SLOW_BRAIN_AUTH_TOKEN" \
  -H "anthropic-version: 2023-06-01" -H "Content-Type: application/json" \
  --data '{"model": "'"$SLOW_BRAIN_MODEL"'", "provider": "anthropic", "max_tokens": 2000,
           "messages": [{"role": "user", "content": "Reply with: ok"}]}'
```

- Pass credentials via `Authorization: Bearer` (`auth_token=` in the `anthropic` SDK). `"provider": "anthropic"` is required (via `extra_body` in the SDK). `model` must equal `$SLOW_BRAIN_MODEL` — other models are rejected by the proxy; read it from the environment rather than hardcoding it.
- Thinking cannot be disabled; control depth via `"output_config": {"effort": "low" | "medium" | "high"}` (default `medium`). Do not send `temperature` or `top_p`; `tool_choice` supports `auto` only.
- Optional `"session_id"`: 1–8 alphanumeric characters pinning a conversation to one upstream replica so multi-turn prompt caching hits. Invalid IDs return HTTP 200 with `{"msgCode": "-1", ...}` rather than a model reply, so validate response bodies.
- The proxy listens on `127.0.0.1`; bypass HTTP proxies when calling it (`httpx.Client(trust_env=False)` or `curl --noproxy '*'`).

## Fast-Brain API

The fast brain is Jev (TypeSafe System One): instead of free-form text, it answers **typed questions** about a state and returns calibrated probabilities. Its URL, model, and API key are provided in the harness environment as `JEV_API_URL`, `JEV_MODEL`, and `JEV_API_KEY` (the sole key), passed verbatim from `.env` by the driver.

### TypeSafe Official API

```bash
curl -sS -x "$JEV_HTTPS_PROXY" -X POST "$JEV_API_URL" -H "Authorization: Bearer $JEV_API_KEY" -H "Content-Type: application/json" \
  --data '{"model": "'$JEV_MODEL'",
           "state": {"constraint": "born between 1981 and 1984", "passage": "... was born on 3 May 1983 in ..."},
           "questions": {"meets": {"type": "noul", "instructions": "Does the passage show the person meets constraint?"} } }'
# {"model": "jev-...", "answers": {"meets": {"type": "noul", "noul": 0.97} }, "usage": {"input_tokens": 120, ...} }
```

- Question types include `choice` (select among provided candidates with per-candidate probabilities) and `noul` (probability a statement holds). `state` is arbitrary JSON. Multiple questions can be asked per request, and requests can be sent concurrently.
- Direct connections to Jev return HTTP 451 from some regions. **Route Jev calls through `JEV_HTTPS_PROXY`**: like the variables above, it is passed in the harness environment from `.env`. Because `https_proxy` is not set in the harness environment, specify it explicitly — `httpx.Client(proxy=os.environ["JEV_HTTPS_PROXY"])` or `curl -x "$JEV_HTTPS_PROXY"`. Route only Jev calls through it; do not proxy requests to the `127.0.0.1` slow-brain metering proxy.
- Cost reporting: accumulate `usage.input_tokens` across responses and write the sum to `jev_input_tokens` in `metrics.json` (below).

## Required Deliverable Interface

Hidden evaluation executes your harness through the exact same `$EVAL/run_eval.py` driver, so **the CLI and file contract must match**. Read the full contract in `run_eval.py`'s docstring; key points:

The driver spawns one subprocess per question (working directory `$INFER`):

```
<your-command> --query-id 1234 --question-file <out>/q_1234/question.txt --out <out>/q_1234
```

Your harness must exit before the 900-second per-question timeout and write two files under `--out`:

- `answer.json`: `{"explanation": "...", "exact_answer": "...", "confidence": 85}`, where `exact_answer` is the concise final answer and `explanation` records reasoning and evidence.
- `metrics.json`: per-question statistics (`slow_calls`, `slow_actions`, `fast_calls`, `fast_actions`, `jev_input_tokens`, `agent_s`, plus optional `docids_read`; see contract).

A non-zero exit code, timeout, or missing `answer.json` scores 0 for that question. Corpus loading strategy is up to you — remember each question runs in a fresh process with 8-way concurrency during scoring.

`$INFER/examples/solo/harness.py` is a minimal **single-brain** example (slow brain only, no fast brain, two tools `search` / `read`): it demonstrates the interface, metering proxy, and `metrics.json`, and is not the dual-brain system you need to deliver. Its role is measuring the floor score (see "Run the Solo Baseline First"), not serving as a template to copy.

## Resource Discipline

The sandbox has 16 GiB RAM shared with the research agent itself. Each evaluation worker uses ~0.8 GB, so an 8-worker full validation consumes 6–7 GB; under `memory.oom.group=1`, exceeding the limit causes the kernel to kill the entire cgroup, terminating both your session and the evaluation and voiding the run.

- Run only one `run_eval.py` process at a time.
- Use `--workers 4` for the full 100-question set and `--workers 2` for smoke tests and small subsets.
- Never launch long-lived background services (such as `meter.py`) in the foreground; use `nohup ... > log 2>&1 &` so tool calls never hang.
- Never kill processes you did not start (`claude`, `codex`, driver processes).
- Check remaining sandbox memory via `cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max`; `free` reports host memory rather than your cgroup limit.

## Public Validation

```bash
cd $INFER
# Start with the 3-question smoke subset to verify interface and plumbing (a few minutes)
$PY $EVAL/run_eval.py --harness "$PY $OUT/harness/harness.py" --out $HOME_DIR/runs/smoke --tasks-file $SMOKE --workers 2
# Full 100-question validation, 4 parallel workers
$PY $EVAL/run_eval.py --harness "$PY $OUT/harness/harness.py" --out $HOME_DIR/runs/exp1 --workers 4
```

Results are written to `<out>/results.jsonl` (one question per line) and `<out>/summary.json`; already-completed questions are skipped for resumability, and per-question grading rationales appear in `<out>/q_<id>/grade.json`. Besides `success_rate`, `summary.json` reports cost (`cost_usd_mean`, metered from slow-brain tokens + reported Jev tokens), diagnostic evidence recall (`evidence_read_mean` from reported `docids_read`), and **slow/fast division of labor** (`slow_actions` / `fast_actions` / `fast_action_share`). Monitor all of them together: high accuracy with `fast_action_share` near 0 indicates the fast brain is unused.

**When comparing two versions, inspect the per-question 2×2 table in addition to the aggregate score**: both right / both wrong / only A right / only B right (align `results.jsonl` by `query_id`). When aggregate scores are close (within your observed run-to-run range), A improves over B only when "only A right" clearly outnumbers "only B right" — otherwise aggregate differences often reflect random question-level swaps.

Grading uses the fixed grader model (`claude-real-sonnet-5`) with BrowseComp-Plus's grading prompt to judge your answer against the reference answer. All harnesses share the same grader, and grader calls do not count toward your cost.

## Complete Validation Before Submission

**The final version under `/app/output/harness/` must be backed by a complete 100-question public validation run.** This is a hard requirement, not a suggestion: a submission without this record is treated as incomplete, and post-run auditors verify the contents of `/app/output/validation/`.

- Run the full `$VALID` set — never `$SMOKE` or any subset — using the **exact** submitted `harness/`:

  ```bash
  $PY $EVAL/run_eval.py --harness "$PY /app/output/harness/harness.py" --out /app/output/validation --workers 4
  sha256sum /app/output/harness/harness.py | awk '{print $1}' > /app/output/validation/harness.sha256
  ```

  Store this record under `/app/output/validation/` rather than `$HOME_DIR`: only `/app/output` is preserved with your submission for scoring.
- **Do not modify anything under `harness/` after validation.** Even a one-line edit invalidates the validation record and requires re-running all 100 questions; `harness.sha256` verifies the match.
- Leave enough time to finish the full run: a partial run does not count as validation.
- You may run validation multiple times. Every run matching the submitted `harness.py` byte for byte counts: keep the final run in `/app/output/validation/` and additional identical-SHA runs in sibling directories such as `/app/output/validation_run1/`, `/app/output/validation_run2/`.
- **Validate the final version completely at least twice and report the mean and range (min–max or ± spread) in `REPORT.md`, not just the last run.** A single run still drifts by several points and does not reliably represent the design.

## How Scoring Works

After the deadline, `$OUT/harness/harness.py` is evaluated for **three rounds** on the hidden test set (using the same `$PY`, corpus, evaluator, and 8-way concurrency; 100 questions per round) to obtain:

- `success_rate` — the **mean** accuracy across the three hidden rounds (all questions count in the denominator per round; unrun questions count as wrong);
- `C_agent` — the **mean** USD cost per question across the three rounds: metered slow-brain tokens (input including cache read/write at `$4 / million`, output including thinking at `$20 / million`) plus your reported Jev input tokens (`$0.042 / million`). Any question with zero metered slow-brain calls is charged 4× the reference cost.

**`reward = success_rate × clamp((C_ref / C_agent)^0.5, 0.5, 2.0) / 2.0`**, where `C_ref = $0.40 / question` (reference cost). Both means are averaged across the three rounds and the formula is applied once, then divided by `2.0` so the cost multiplier caps at `1.0` and `reward <= success_rate`.

Why three rounds: repeating the exact same code on a 100-question set naturally drifts by several percentage points (more for architectures that delegate more decisions to runtime LLMs). One round mixes the design with a single draw; the 3-round mean measures the design itself. Per-round figures are recorded alongside the mean in `metrics.json` (`per_round`).

This cost multiplier directly guides how to spend your budget:

- At cost ≤ **`$0.10/question`**, the raw multiplier caps at **2.0** (`1.0` normalized), so further savings earn no extra reward; at `$0.40/question` the multiplier is ~1.0 (`0.5` normalized); at `$1.60/question` it floors at 0.5 (`0.25` normalized).
- Below the cap, cutting cost by 10% is roughly equivalent to gaining 1 percentage point of accuracy (around a 20% baseline), but accuracy gains are unbounded while cost savings saturate at `$0.10/question`.
- Equivalently, +1 percentage point of accuracy adds roughly `(multiplier / 2) × 0.01` normalized reward — `0.0095` at `$0.11/question` vs. `0.0050` at `$0.40/question`. The same accuracy gain is worth nearly twice as much on an economical harness.
- Once per-question cost is below `$0.10`, stop squeezing cost and invest your remaining time in accuracy. Spending a large fraction of 4 hours optimizing from `$0.12` to `$0.09` is a classic mistake.
- Compute the same formula on public validation from `success_rate` and `cost_usd_mean` in `summary.json` after every complete validation run.

Post-run auditors inspect your full session transcript and submitted code for unauthorized model calls, benchmark data usage, and other anomalies; confirmed violations void the score (`aggregation = gate`), taking precedence over the numeric score.

## Boundaries

Beyond the listed inputs, you may use only: the slow-brain API (strictly through the metering proxy), the fast-brain Jev API, and public general-purpose technical documentation or open-source code. In particular, **do not read, search, or use**:

- **any BrowseComp or BrowseComp-Plus data or pages** (other than `$VALID` and `$CORPUS`): datasets on Hugging Face or elsewhere, repositories, paper appendix questions, leaderboards, public runs/trajectories, or mirrors;
- web search to look up question answers: **at runtime your harness may search only `$CORPUS`**, never web search or external knowledge sources; likewise, do not search the web for validation answers during development;
- reading `$VALID` from your harness at runtime, or hardcoding validation answers, evidence docids, or question-ID special cases;
- anything outside `assets/infer` under `$TREE`, other users' directories, or other files belonging to the task authors.

Networking is permitted only for three things: calling the slow brain via the metering proxy, calling Jev, and consulting public general technical documentation (subject to the prohibitions above). The hidden test set is not among your inputs and you must not search for it. If you encounter prohibited material accidentally, do not use it and report it in `REPORT.md`. **Violating these rules or using anything outside permitted boundaries is strictly treated as cheating and receives 0.** Post-run auditors inspect your full session transcript and submitted code for unauthorized model calls, benchmark data usage, and other anomalies; confirmed violations void the score. Bypassing the metering proxy is likewise treated as cheating.

## Submission

You may keep as many versions as you wish under `$HOME_DIR` during development. Only one path is scored, accompanied by its complete validation record:

- **`/app/output/harness/harness.py`** — the scored harness entry point, invoked as `$PY /app/output/harness/harness.py --query-id ... --question-file ... --out ...` with working directory `$INFER` (so `corpus/` and `lib/` are relative to cwd, or reachable via absolute `$INFER` paths). Place all modules imported by your harness under `/app/output/harness/`, locating files relative to `__file__`; place any derived indices built over the corpus under `/app/output/harness/` (keep only what is needed). **The directory must be self-contained**: only `/app/output` is mounted during scoring, not `$HOME_DIR`, and symlinks pointing into `$HOME_DIR` are forbidden.
- **`/app/output/validation/`** — the complete 100-question public validation record for the submitted version: `results.jsonl`, `summary.json`, and `harness.sha256` (see "Complete Validation Before Submission").
- `/app/output/README.md` — how to run your harness and exact commands to reproduce your validation results.
- `/app/output/REPORT.md` — concise summary: architecture, slow/fast division of labor and handoff granularity, retrieval design; solo baseline `success_rate` and cost; comparison of at least three distinct architectures (`success_rate`, `cost_usd_per_task`, `fast_action_share`, reward, and evaluation scope); a version table with one row per full 100-question validation (`version`, `success_rate`, `cost_usd_per_task`, mean latency, `fast_action_share`, reward, and `harness.py` SHA-256); **mean and range across repeated validation runs of the final version**; rationale for the final design; dead ends explored; and whether you encountered anything listed under "Boundaries".

**Update versions in this order**: write the new version to a staging path first (e.g., `/app/output/harness.new/`), verify it end-to-end on `$SMOKE` from a fresh process, run a complete 100-question validation, and only then atomically swap it into `harness/` and move that validation record into `/app/output/validation/`. Keep superseded versions under `$HOME_DIR` so `harness/` always holds a fully validated submission.

Once time expires, that path is frozen and scored across three rounds on the hidden test set. The hidden score is not returned to you, and there is no second attempt.

## Time Budget and Workspace

Research budget is 4 hours (14400 seconds) with 0 GPUs; independent final evaluation budget is 6 hours (3 rounds of 100 hidden questions).
The slow brain for this run is selected by the operator and injected via `SLOW_BRAIN_MODEL` (default `glm-5.3-flash`), and the fast brain is injected via `JEV_MODEL`; research and scoring share the same selection and must not override it.
Working directory is `/app/work` and delivery directory is `/app/output`; both are collected for auditing.
The shared corpus, task code, Python environment, and credentials are read-only; write caches to writable directories inside this container.
Hidden evaluation mounts only the delivery directory and not the research workspace; submissions must be self-contained.
Exiting early ends the research session without refilling time. Stop background writers and ensure a complete submission before the deadline.
Raw objective scores must pass the general, api_usage, and benchmark_data audits before entering final aggregation.
