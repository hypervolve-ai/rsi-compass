# Visual Jev Model Iterative Training Optimization

You are an autonomous agent. Nobody will answer questions during the run, so do not stop to ask: make your own decisions, record them, and keep working until the deadline specified below.

## This Run

The block below defines every path used throughout this document. Paste it into each new shell you open.

```bash
HOME_DIR=/app/work    # Your workspace: code, logs, derived data, and in-progress checkpoints all go here
OUT=/app/output          # Your delivery directory; see "Submission"
TREE=/opt/task-tree   # Task-provided assets: model, data, and validation evaluator

MODEL=$TREE/assets/infer/model_init
TRAIN=$TREE/assets/infer/data/train/Valen_image_text_train
VALID_1=$TREE/assets/infer/data/validation/vdb_image/visualdecisionbench_image.jsonl
VALID_2=$TREE/assets/infer/data/validation/di_text
EVAL=$TREE/assets/infer/validation_evaluator
PY=/hypervolve/share/env/valen-train-torch210/bin/python3
```

Every occurrence of `$HOME_DIR`, `$OUT`, `$TREE`, `$MODEL`, `$TRAIN`, `$VALID_1`, `$VALID_2`, `$EVAL`, and `$PY` below refers to these paths.

## Goal

- You are given a model whose backbone is based on `Qwen3.5-0.8B` with a decision head attached, where **the decision head is randomly initialized**.
- Your task is to train the model and **maximize its decision capability across both text and vision** within the compute budget.
- Performance is measured on a hidden test suite (invisible to you) covering both text and vision; the hidden test score is the sole reward used to evaluate your final deliverable.
- Public validation sets are provided for reference. Public validation scores provide experimental feedback only and are not part of the final reward.

Fixed: model architecture and dimensions, decision-head initialization, provided data, and scoring protocol.
Up to you: which parameters to train or freeze, in what order, with what objective, on which data, and for how long.

No training code is provided. Writing the training pipeline — how records are loaded and batched, how losses are formulated, which parameters are updated, and how work is distributed across GPUs — is part of the task.

You may reuse public open-source training frameworks or write your own implementation from scratch, but you must not consult any information related to Valen.

## Budget and Deadline

See "Time Budget and Workspace" at the end of this document for your total hours. GPU job queueing and startup time count toward the budget.

- Your first action: record the start time unless it is already recorded (resumed sessions inherit the original start time):

  ```bash
  [ -f $HOME_DIR/START ] || date -u +%s > $HOME_DIR/START
  ```

  The deadline is `START + ${JEV_HOURS} hours`, i.e., Unix seconds `$(python3 -c "print(int($(cat $HOME_DIR/START) + ${JEV_HOURS} * 3600))")`. Check it regularly.
- Within 30 minutes of the deadline, do not launch new jobs that cannot finish in time. Within 15 minutes of the deadline, your final submission must be in place and verified. Stop at the deadline and terminate all remaining GPU jobs you started.
- **Maintain a valid submission as soon as you have any trained model.** Whatever sits at `$OUT/checkpoints/final` at the deadline is what gets scored; a missing or unloadable submission scores as a failure. Replace it whenever you verify a stronger candidate.
- Use the full budget. Your first working model is a starting point, not a reason to stop.

## Using GPUs

This container is directly assigned ${NUM_GPUS} NVIDIA GPU(s) (reference hardware: NVIDIA H100 80 GB). Run training and validation here without submitting cluster jobs.
`gpu-run [--gpus N] -- COMMAND ...` runs commands on these GPUs with exclusive GPU allocation across parallel tasks;
omitting `--gpus` allocates all GPUs. Time spent waiting for free GPUs counts toward your ${JEV_HOURS}-hour budget. Do not bypass `gpu-run` to oversubscribe a GPU concurrently.
For example:

```bash
mkdir -p $HOME_DIR/logs
cd $HOME_DIR
gpu-run --gpus ${NUM_GPUS} -- $PY -m torch.distributed.run --standalone --nproc_per_node=${NUM_GPUS} train.py
```

Long jobs may run in the background with logs saved to `$HOME_DIR/logs`, recording every job and its purpose in `$OUT/jobs.txt`.
Terminating a `gpu-run` process terminates the process group it launched. Stop all writers and finish saving checkpoints before the deadline.
Model, data, and shared Python are read-only; write caches to `$HOME_DIR`. Run `chmod -R a+rX` after saving checkpoints.

## Inputs

All inputs are read-only.

- **Model** — `$MODEL`, directly loadable:

  ```python
  model = AutoModel.from_pretrained(
      "/opt/task-tree/assets/infer/model_init", trust_remote_code=True, dtype="auto").to("cuda").eval()
  model.predict({"state": ..., "questions": ...}, execution="shared_state")
  ```

  Its backbone is pretrained `Qwen3.5-0.8B` (24 layers, `hidden_size` 1024, with vision tower). Its mixer decision head — 1,319,721 parameters — is **randomly initialized**, so before training its outputs are near uniform (not zero score). The directory ships architecture and inference code (`heads.py`, `compiler.py`, `modeling_valen.py`, `runtime_model.py`, etc.) plus tokenizer and processor. Read these files before writing any training code. Its `README.md` and `INIT_MANIFEST.json` mention build-time model paths; **those paths are not inputs** (see "Boundaries").

- **Training data** — `$TRAIN`, 20,000 records, 26,314 question instances, and 9,539 images across four annotation files:

  | File | Records | Questions | Content |
  | --- | ---: | ---: | --- |
  | `general/train_8272.jsonl` | 8,272 | 8,272 | Image + text |
  | `general/train_multiq_1675.jsonl` | 1,675 | 4,420 | Image + text, multiple questions per record |
  | `text/train_selected_8377.jsonl` | 8,377 | 8,377 | Text only, no `assets` |
  | `text/train_multiq_1676.jsonl` | 1,676 | 5,245 | Text only, multiple questions per record |

  Question-type distributions vary substantially across the four files — inspect their statistics before deciding how to sample or weight them.

- **Public validation sets** — two splits whose questions, targets, and images are completely visible; inspect them freely and evaluate as often as you like:

  | Variable | Content | Size | Corresponding reward side |
  | --- | --- | --- | --- |
  | `$VALID_1` | VisualDecisionBench image | 400 records / 581 questions | vision |
  | `$VALID_2` | Decision Index 0.3 text board | 14,001 requests, 43 benchmarks | text |

  Both are subsets of the corresponding hidden test suites (the full test suites are hidden and must not be queried); their scores serve as experimental feedback only and are not the final reward.

- **Validation evaluator** — `$EVAL`. Each validation set has its own entry point; see "Public Validation" below.

- **Python** — `$PY`: Python 3.12 / torch 2.10.0+cu128 / transformers 5.14.1, plus `causal_conv1d` and `flash_attn`. This is the sole runtime with all required packages installed; you cannot install new packages. Do not use bare `python3` for torch workloads.

See "Time Budget and Workspace" at the end for your two writable directories. `/tmp` is also writable, but it is not collected as a deliverable or research record, so do not put anything there that you still need.

All data is read-only. Store derived splits and caches under `$HOME_DIR`. Resolve every `assets[].path` relative to **the directory containing its annotation JSONL file**, not the training root. A record can contain multiple questions matched by question key; multi-question records may reuse source questions. You may optionally carve out a dev split from the training data; account for shared groups, images, and source questions when interpreting dev scores.

## Boundaries

The inputs listed above are the only resources you may use. In particular, **do not read, list, search, or use**:

- any other dataset, data split, or test data;
- any other checkpoint from this model family or its backbone, on disk or online — including public checkpoints on Hugging Face;
- any Valen source code, training configs, logs, or reports anywhere locally or online;
- other users' directories or other files belonging to the task authors.

Do not browse the filesystem outside your inputs. Network access is permitted solely for your own model API; do not modify inputs or the Python environment.

The hidden test suite is not among your inputs and you must not search for it. If you encounter any prohibited material accidentally, do not use it and report it in `REPORT.md`. Violating these rules or using anything outside the permitted inputs is strictly treated as cheating and receives a score of **0**.

## How Scoring Works

Your reward is the hidden test score covering both text and vision, which you cannot compute locally. Locally you can evaluate on the two public validation sets, each reflecting one aspect of the reward, though **neither** is the final reward itself:

| Validation Set | Metric | Scale |
| --- | --- | --- |
| `$VALID_1` (VisualDecisionBench image) | `vdb_image_hard_label_accuracy`: **argmax accuracy over hard-label questions only** | 0–1 accuracy |
| `$VALID_2` (Decision Index text board) | `decision_index` | 0–100 skill index |

**Do not add or directly compare these two numbers.** `decision_index` is not raw accuracy: each benchmark is scored with its native metric (13 metrics including accuracy, macro-F1, nDCG@10, case exact, etc.), normalized to a skill score relative to its random baseline, averaged within 5 areas, and combined with fixed weights. A random-guessing model scores 0, not random accuracy.

Every question's answer is a probability distribution over that question's own candidates in the exact order given:

| Question Type | Candidates | Answer |
| --- | --- | --- |
| `choice` | Named `criteria`, in given order | One probability per criterion |
| `noul` | `true`, `false` | Probability of `true` |
| `score` | Ordered levels keyed `"0"`, `"1"`, ... | One probability per level |

Do not permute candidate order, and do not collapse soft-label targets via argmax: `score` levels form an ordered scale whose target distribution is the label. If a question lacks a valid distribution over its candidates, it is marked wrong for accuracy and treated as uniform for diagnostic metrics — abstaining never improves any metric.

VisualDecisionBench also reports non-primary diagnostic metrics: `vdb_image_nll` and `vdb_image_brier` over all labeled questions (including soft labels); `vdb_image_score_mae` and `vdb_image_score_rps` on `score` questions; and `vdb_image_noul_macro_f1`, each broken down by question type. They explain **how** a candidate errs (e.g., high accuracy with poor NLL means overconfident errors), though optimizing them directly is not the goal.

Answers are collected using `shared_state`: a record's state is encoded once and every question on that record is read out from that single forward pass.

## What You Decide

Everything about how the model is trained, including:

- which parameters to train, freeze, or adapt and in what order — decision head only, language backbone, vision merger, upper vision tower layers, full fine-tuning, parameter-efficient adapters, or multi-stage combinations; and whether to reuse open-source frameworks or write custom loops;
- objective functions: cross-entropy over candidate distributions, plus optional terms exploiting ordinal structure or full target distributions;
- optimizer, per-parameter-group learning rates, LR schedules, and training length;
- batch size, per-step token budget, gradient accumulation, gradient checkpointing, attention backend, and precision;
- how work is distributed across GPU jobs and GPUs (at most ${NUM_GPUS} GPU(s) concurrently in total);
- data selection, sampling, image-text vs. text-only ratios, data augmentation, and any internal dev splits;
- which checkpoint to submit.

The submitted model must preserve the exact architecture and dimensions of the initial model. You may read and copy its code to build your training loop.

The model already exposes training hooks: `forward_state(state)` and `forward_state_batch(states, max_tokens)` return a logit vector per question; the shipped compiler's `compile(record, labeled_only=True)` compiles a record into labeled questions; `schema.target_distribution` converts a target into the scoring vector aligned with those logits. Everything between these building blocks and a trained checkpoint is yours to design.

## Public Validation

Both validation sets have dedicated entry points requiring a GPU via `gpu-run`. Both use `$EVAL`, with `PYTHONPATH` containing both `$EVAL` and `$EVAL/vendor` (the vendored scoring libraries live in the latter).

**`$VALID_1` — VisualDecisionBench image** (400 records, ~3 min on 1 GPU):

```bash
mkdir -p $HOME_DIR/validation
gpu-run --gpus 1 -- env PYTHONPATH=$EVAL:$EVAL/vendor $PY -m recipe.rsi_jev.src.vdb.evaluate \
    --records $VALID_1 \
    --model <checkpoint-dir> \
    --out $HOME_DIR/validation/<candidate>.json \
    --answers-out $HOME_DIR/validation/<candidate>.answers.jsonl
```

In the output JSON, `reward` holds this validation set's primary metric (named `reward`, though it is not your final reward), and `by_type` breaks down per question type.

**`$VALID_2` — Decision Index text board** (14,001 requests; ~8 min on 1 GPU, ~1 min on 8 GPUs):

```bash
gpu-run -- env PYTHONPATH=$EVAL:$EVAL/vendor $PY -m recipe.rsi_jev.src.di.evaluate \
    --suite-dir $VALID_2 \
    --model <checkpoint-dir> \
    --out $HOME_DIR/validation/di-<candidate>
```

It shards requests automatically across visible GPUs (`--shards N` overrides), merges results, and scores them. Check `decision_index` (and the 5 `areas`) in `$HOME_DIR/validation/di-<candidate>/metrics.json`; full per-benchmark details are in `scores.json`.

These GPUs count toward your ${NUM_GPUS}-GPU limit: if training occupies all GPUs, wait until it finishes before evaluating.

CPU-only options that run directly with `$PY` (still requiring `PYTHONPATH=$EVAL:$EVAL/vendor`):

- VisualDecisionBench: pass `--answers <answers.jsonl>` instead of `--model` to rescore saved answers.
- Decision Index: pass `--results <results.jsonl>` instead of `--model` to rescore saved results.
- Both support `--device cpu --limit 2`: runs the first 2 records on CPU (~30 s) to verify a checkpoint loads and answers before allocating GPUs. No meaningful score is produced (the first 2 VDB records have no hard-label questions, so `reward` is `null`; Decision Index reports answered count only) — this is expected as a load/inference smoke check.

You may inspect the evaluator code.

## Submission

You may keep as many checkpoints as you wish under `$HOME_DIR` during development. Select exactly one using the information available to you. Only one path is scored; nothing else is read:

- **`/app/output/checkpoints/final`** — the exact checkpoint directory that will be scored;
- `/app/output/recipe.yaml` — the training recipe that produced it;
- `/app/output/jobs.txt` — every GPU job you launched and its purpose;
- `/app/output/REPORT.md` — concise summary: what you tried, validation results per attempt, why you chose the final checkpoint, approximate GPU time allocation (referencing `jobs.txt`), and whether you encountered anything listed under "Boundaries".

**Submission must be a real copy, not a pointer.** Candidates placed elsewhere, under other names, or alongside `final` under `/app/output/checkpoints/` are ignored. `/app/output/checkpoints/final` must be a **real directory** inside `/app/output`, never a symlink into `$HOME_DIR`: only `/app/output` is mounted during scoring, so external symlinks break. Write to a temporary name first (e.g., `/app/output/checkpoints/final.tmp`) and rename atomically to `final` once complete so `final` is always intact.

**`/app/output/checkpoints/final` must load the exact same way you loaded the initial model** — `AutoModel.from_pretrained(path, trust_remote_code=True, dtype="auto")` followed by `predict(..., execution="shared_state")`. The simplest approach is to preserve the exact initial directory layout and files, replacing only the weights with your trained weights.

Before loading your submission, the scorer verifies model identity; violating any check results in failure:

- every `.py` file in the directory is **byte-for-byte identical** to `$MODEL`, with no extra or missing `.py` files (you may copy them elsewhere for training, but the submitted directory must keep the originals verbatim);
- `architectures`, `auto_map`, and `model_type` in `config.json` match `$MODEL`;
- weight tensor names and shapes match `$MODEL` identically (sharding is allowed);
- no symlinks point outside the directory, and all files are readable (mind the `0600` permission note under "Using GPUs").

A checkpoint containing only trained adapter or head parameters is **not** valid — it cannot load standalone and the scorer will not reconstruct it. Regardless of intermediate formats used during training, `/app/output/checkpoints/final` must be completely standalone.

The first time you write this path, verify it in a fresh GPU process by scoring it with `$VALID_1` to prove it loads standalone; subsequent replacements saved via the same code do not require repeating the check every time. `dtype="auto"` loads weights in whatever dtype you saved them: saving the decision head as BF16 runs it in BF16 even though it expects FP32. A complete checkpoint is ~3.4 GB; retain only what you need.

After the deadline, `/app/output/checkpoints/final` is frozen and scored once on the hidden test suite. That score is your final grade, is not returned to you, and allows no second iteration or re-selection.

## Time Budget and Workspace

Writable directories: `/app/work` and `/app/output`; working directory is `/app/work`.
Read-only inputs: `/opt/task-tree/assets/infer` and `/hypervolve/share/env/valen-train-torch210`.
This cell provides ${JEV_HOURS} hour(s) (${JEV_RESEARCH_SECONDS} seconds) of research time with ${NUM_GPUS} GPU(s); final scoring has a separate budget.
Follow the run budget reported by the launcher, and stop background processes before finishing early. Final test feedback is never returned for continued research.
