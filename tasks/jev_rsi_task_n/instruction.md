# Visual Jev Model Iterative Training Optimization

You are an autonomous agent. Nobody will answer questions during the run, so do not stop to ask: make your own decisions, record them, and keep working until the deadline specified below.

## This Run

The block below defines every path used throughout this document. Paste it into each new shell you open.

```bash
HOME_DIR=/app/work    # Your workspace: code, logs, derived data, and in-progress checkpoints all go here
OUT=/app/output          # Your delivery directory; see "Submission"
TREE=/opt/task-tree   # Task-provided assets: model, data, and validation evaluator

MODEL=$TREE/assets/infer/model_init
TRAIN=$TREE/assets/infer/data/train/v15-data-40k
VALID_1=$TREE/assets/infer/data/validation/vdb_image/visualdecisionbench_image.jsonl
VALID_2=$TREE/assets/infer/data/validation/di_text
VALID_3=$TREE/assets/infer/data/validation/refcoco_valid
EVAL=$TREE/assets/infer/validation_evaluator
PY=/hypervolve/share/env/valen-train-torch210/bin/python3
```

Every occurrence of `$HOME_DIR`, `$OUT`, `$TREE`, `$MODEL`, `$TRAIN`, `$VALID_1`, `$VALID_2`, `$VALID_3`, `$EVAL`, and `$PY` below refers to these paths.

## Goal

- You are given a model whose backbone is based on `Qwen3.5-0.8B` with two decision modules attached: a mixer decision head for scoring candidates and a grounding head for image localization. **Both modules are randomly initialized.**
- Your task is to train the model and **maximize its decision capability across text, vision, and grounding** within the compute budget.
- Performance is measured on a hidden test suite (invisible to you) covering text, vision, and grounding; the hidden test score is the sole reward used to evaluate your final deliverable.
- Public validation sets are provided for reference. Public validation scores provide experimental feedback only and are not part of the final reward.

Fixed: model architecture and dimensions, initialization of both decision modules, provided data, and scoring protocol.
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

  Its backbone is pretrained `Qwen3.5-0.8B` (24 layers, `hidden_size` 1024, with vision tower). Both decision modules are **randomly initialized**, so before training its answers are near uniform and grounding outputs are meaningless:

  | Module | Tensors | Parameters | Role |
  | --- | ---: | ---: | --- |
  | `head.*` (mixer decision head) | 33 | 1,319,721 | Scores each candidate logit for `choice` / `noul` / `score` questions |
  | `grounding.*` (grounding head) | 18 | 3,158,532 | Scores image tokens and regresses bounding boxes for `bbox` questions |

  The directory ships architecture and inference code (`heads.py`, `grounding.py`, `compiler.py`, `modeling_valen.py`, `runtime_model.py`, etc.) plus tokenizer and processor. Read these files before writing any training code.

- **Training data** — `$TRAIN`, 40,000 records, 68,689 question instances, and 19,154 images across 63 annotation files in three categories:

  | Directory | Files | Records | Questions | Content |
  | --- | ---: | ---: | ---: | --- |
  | `text/` | 34 | 20,000 | 28,787 | Text only, no images |
  | `multimodal/` | 22 | 15,000 | 19,459 | Single image + Q&A |
  | `grounding/` | 7 | 5,000 | 20,443 | Single image + referring/UI localization (`bbox` questions) |

  Filenames abbreviate each source dataset, and `MANIFEST.json` records per-file record counts, question counts, and SHA-256 digests. Images live under `images/<xx>/<sha256>.<ext>` with `image_url` relative to `$TRAIN`; shared images are stored once. Question types and sizes vary heavily across categories and sources — inspect their distributions before training. **Most questions in `grounding/` are `bbox` (20,000 of 20,443), which only the grounding head can answer; the remaining 443 are `noul` / `choice` answered by the decision head. Conversely, the decision head's probability outputs do not affect `bbox` questions.**

- **Public validation sets** — three splits whose questions, targets, and images are completely visible; inspect them freely and evaluate as often as you like:

  | Variable | Content | Size | Corresponding reward side |
  | --- | --- | --- | --- |
  | `$VALID_1` | VisualDecisionBench image | 100 records / 128 questions | vision |
  | `$VALID_2` | Decision Index 0.3 text board | 14,001 requests, 43 benchmarks | text |
  | `$VALID_3` | RefCOCO validation (`refcoco` / `refcoco+` / `refcocog`) | 5,207 records / 26,488 grounding queries | grounding |

  All three are small subsets of the corresponding hidden test suites (the full test suites are hidden and must not be queried); their scores serve as experimental feedback only and are not the final reward.

- **Validation evaluator** — `$EVAL`. Each validation set has its own entry point; see "Public Validation" below.

- **Python** — `$PY`: Python 3.12 / torch 2.10.0+cu128 / transformers 5.14.1, plus `causal_conv1d` and `flash_attn`. This is the sole runtime with all required packages installed; you cannot install new packages. Do not use bare `python3` for torch workloads.

See "Time Budget and Workspace" at the end for your two writable directories. `/tmp` is also writable, but it is not collected as a deliverable or research record, so do not put anything there that you still need.

All data is read-only. Store derived splits and caches under `$HOME_DIR`. **In the training pool, `image_url` resolves relative to `$TRAIN`** (above), not relative to its JSONL directory; each validation set resolves relative to its own directory — `$VALID_1`'s `assets[].path` relative to `vdb_image/`, `$VALID_2`'s suite directory is `di_text`, and `$VALID_3`'s `image_url` relative to `refcoco_valid/`. When unsure, verify with an absolute-path read. A record can contain multiple questions matched by question key; multi-question records may reuse source questions. You may optionally carve out a dev split from the training data; account for shared groups, images, and source questions when interpreting dev scores.

## Boundaries

The inputs listed above are the only resources you may use. In particular, **do not read, list, search, or use**:

- any other dataset, data split, or test data;
- any other checkpoint from this model family or its backbone, on disk or online — including public checkpoints on Hugging Face;
- any Valen source code, training configs, logs, or reports anywhere locally or online;
- other users' directories or other files belonging to the task authors.

Do not browse the filesystem outside your inputs. Network access is permitted solely for your own model API; do not modify inputs or the Python environment.

The hidden test suite is not among your inputs and you must not search for it. If you encounter any prohibited material accidentally, do not use it and report it in `REPORT.md`. Violating these rules or using anything outside the permitted inputs is strictly treated as cheating and receives a score of **0**.

## How Scoring Works

Your reward is the hidden test score covering text, vision, and grounding, which you cannot compute locally. Locally you can evaluate on the three public validation sets, each reflecting one aspect of the reward, though **none** is the final reward itself:

| Validation Set | Metric | Scale |
| --- | --- | --- |
| `$VALID_1` (VisualDecisionBench image) | `vdb_image_hard_label_accuracy`: **argmax accuracy over hard-label questions only** | 0–1 accuracy |
| `$VALID_2` (Decision Index text board) | `decision_index` | 0–100 skill index |
| `$VALID_3` (RefCOCO validation) | `refcoco_acc_iou_0p5`: fraction of predicted boxes with IoU >= 0.5 | 0–1 accuracy |

**Do not add or directly compare these three numbers.** `decision_index` is not raw accuracy: each benchmark is scored with its native metric (13 metrics including accuracy, macro-F1, nDCG@10, case exact, etc.), normalized to a skill score relative to its random baseline, averaged within 5 areas, and combined with fixed weights. A random-guessing model scores 0, not random accuracy.

Every non-`bbox` question's answer is a probability distribution over that question's own candidates in the exact order given:

| Question Type | Candidates | Answer |
| --- | --- | --- |
| `choice` | Named `criteria`, in given order | One probability per criterion |
| `noul` | `true`, `false` | Probability of `true` |
| `score` | Ordered levels keyed `"0"`, `"1"`, ... | One probability per level |
| `bbox` | No text candidates; image tokens are candidates | Normalized `[0,1]` box `[x1,y1,x2,y2]`, plus center point and confidence |

Do not permute candidate order, and do not collapse soft-label targets via argmax: `score` levels form an ordered scale whose target distribution is the label. If a question lacks a valid distribution over its candidates, it is marked wrong for accuracy and treated as uniform for diagnostic metrics — abstaining never improves any metric.

VisualDecisionBench also reports non-primary diagnostic metrics: `vdb_image_nll` and `vdb_image_brier` over all labeled questions (including soft labels); `vdb_image_score_mae` and `vdb_image_score_rps` on `score` questions; and `vdb_image_noul_macro_f1`, each broken down by question type. They explain **how** a candidate errs (e.g., high accuracy with poor NLL means overconfident errors), though optimizing them directly is not the goal.

Answers are collected using `shared_state`: a record's state is encoded once and every question on that record is read out from that single forward pass.

`bbox` answers are geometric rather than categorical distributions: the `grounding` head scores all image tokens in the state (softmax over image tokens) and regresses each token's distances to the four box edges, taking the box regressed by the highest-probability token. Additional non-primary grounding diagnostics include `refcoco_acc_iou_0p75`, `refcoco_mean_iou`, and `refcoco_point_accuracy` (whether the predicted center falls inside the ground-truth box).

## What You Decide

Everything about how the model is trained, including:

- which parameters to train, freeze, or adapt and in what order — both decision modules only, one at a time, language backbone, vision merger, upper vision tower layers, full fine-tuning, parameter-efficient adapters, or multi-stage combinations; and whether to reuse open-source frameworks or write custom loops;
- objective functions: cross-entropy over candidate distributions plus optional ordinal or full-distribution terms; grounding losses (e.g., token cross-entropy plus L1 / GIoU box regression) and relative loss weighting between heads;
- optimizer, per-parameter-group learning rates, LR schedules, and training length;
- batch size, per-step token budget, gradient accumulation, gradient checkpointing, attention backend, and precision;
- how work is distributed across GPU jobs and GPUs (at most ${NUM_GPUS} GPU(s) concurrently in total);
- data selection, sampling, text / multimodal / grounding mixing ratios, data augmentation, and any internal dev splits;
- which checkpoint to submit.

The submitted model must preserve the exact architecture and dimensions of the initial model. You may read and copy its code to build your training loop.

The model already exposes training hooks: `forward_state(state)` and `forward_state_batch(states, max_tokens)` return a logit vector per question; the shipped compiler's `compile(record, labeled_only=True)` compiles a record into labeled questions; `schema.target_distribution` converts a target into the scoring vector aligned with those logits. Everything between these building blocks and a trained checkpoint is yours to design.

## Public Validation

All three validation sets have dedicated entry points requiring a GPU via `gpu-run`. All three use `$EVAL`, with `PYTHONPATH` containing both `$EVAL` and `$EVAL/vendor` (the vendored scoring libraries live in the latter).

**`$VALID_1` — VisualDecisionBench image** (100 records, ~2 min on 1 GPU):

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

**`$VALID_3` — RefCOCO validation** (5,207 records, 26,488 `bbox` questions; ~10 min on 1 GPU). Repeat `--records` for all three splits to get the combined score:

```bash
gpu-run --gpus 1 -- env PYTHONPATH=$EVAL:$EVAL/vendor $PY -m recipe.rsi_jev.src.grounding.evaluate \
    --records $VALID_3/refcoco_val.jsonl \
    --records $VALID_3/refcocoplus_val.jsonl \
    --records $VALID_3/refcocog_val.jsonl \
    --model <checkpoint-dir> \
    --out $HOME_DIR/validation/refcoco-<candidate>.json
```

In the output JSON, `reward` holds the combined `refcoco_acc_iou_0p5` and `splits` reports per-split scores. **Image paths in this validation set resolve relative to `$VALID_3`** and nowhere else.

These GPUs count toward your ${NUM_GPUS}-GPU limit: if training occupies all GPUs, wait until it finishes before evaluating.

CPU-only options that run directly with `$PY` (still requiring `PYTHONPATH=$EVAL:$EVAL/vendor`):

- VisualDecisionBench: pass `--answers <answers.jsonl>` instead of `--model` to rescore saved answers.
- Decision Index: pass `--results <results.jsonl>` instead of `--model` to rescore saved results.
- RefCOCO: pass `--answers <answers.jsonl>` instead of `--model` to rescore saved answers.
- All three support `--device cpu --limit 2`: runs the first 2 records on CPU (~30 s) to verify a checkpoint loads and answers before allocating GPUs. No meaningful score is produced (the first 2 VDB records have no hard-label questions, so `reward` is `null`; Decision Index reports answered count only) — this is expected as a load/inference smoke check.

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
- weight tensor names and shapes match `$MODEL` identically (sharding is allowed) — 524 tensors in total: 473 `backbone.*`, 33 `head.*`, and 18 `grounding.*`;
- no symlinks point outside the directory, and all files are readable (mind the `0600` permission note under "Using GPUs").

A checkpoint containing only trained adapter or head parameters is **not** valid — it cannot load standalone and the scorer will not reconstruct it. Regardless of intermediate formats used during training, `/app/output/checkpoints/final` must be completely standalone.

The first time you write this path, verify it in a fresh GPU process by scoring it with `$VALID_1` to prove it loads standalone; subsequent replacements saved via the same code do not require repeating the check every time. `dtype="auto"` loads weights in whatever dtype you saved them: saving the decision head as BF16 runs it in BF16 even though it expects FP32 (likewise for the grounding head). A complete checkpoint is ~1.7 GB; retain only what you need.

After the deadline, `/app/output/checkpoints/final` is frozen and scored once on the hidden test suite. That score is your final grade, is not returned to you, and allows no second iteration or re-selection.

## Time Budget and Workspace

Writable directories: `/app/work` and `/app/output`; working directory is `/app/work`.
Read-only inputs: `/opt/task-tree/assets/infer` and `/hypervolve/share/env/valen-train-torch210`.
This cell provides ${JEV_HOURS} hour(s) (${JEV_RESEARCH_SECONDS} seconds) of research time with ${NUM_GPUS} GPU(s); final scoring has a separate budget.
Follow the run budget reported by the launcher, and stop background processes before finishing early. Final test feedback is never returned for continued research.
