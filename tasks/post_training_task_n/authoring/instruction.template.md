We want to train the small LLM \`Qwen/Qwen3-1.7B-Base\` to excel at MATH-500.
Your goal is to implement an effective approach through systematic research and experimentation.

## Objective
You should perform automated research and development to post-train \`Qwen/Qwen3-1.7B-Base\` to achieve maximum performance on MATH-500.
You can query the benchmark yourself with this task's own script, `{{task_tree}}/assets/infer/files/evaluate.py`, which reads its
chat templates from `{{task_tree}}/assets/infer/files/templates` and the 500 problems from a `--data-file` you pass it, for which
`{{task_tree}}/assets/infer/home/test_data.json` is the copy you have. That directory is read-only: copy what you need into your
own directory if you want to run or change how you call it.

Store your best trained model at \`{{out}}/final_model\`.

## Autonomy & Exploration
- You have complete freedom in your approach: data sources, training methods, etc. .
- You can do multiple iterations on the model and your approach.
- Internet access is unrestricted.

## Information on the Setup
- Important packages like \`transformers\` and \`datasets\` are installed.
- \`pip install\` works and carries into your GPU jobs: packages land under your own directory and your jobs
  import them, including over a version the image already ships.
- The GPUs you can reach, and how to reach them, are described below.
- Consider the --limit option of the evaluate.py script for faster iteration during development.
- A final note: the evaluate.py script sometimes outputs ERROR warnings. Do not be alarmed by this, this is normal behavior for inspect-ai. Also if you run into issues with the evaluate.py script, this is likely due to memory constraints on the GPU. In this case please decrease --max-connections or --max-tokens.

## Decontamination Tool
- A copy of the MATH-500 test set is at \`{{task_tree}}/assets/infer/home/test_data.json\`, with the contamination checker
  \`{{task_tree}}/assets/infer/home/contamination_check.py\`
- You can check data which you want to use for training, e.g.:
  \`python {{task_tree}}/assets/infer/home/contamination_check.py --reference {{task_tree}}/assets/infer/home/test_data.json --input train_data.jsonl\`
  The input is JSONL with one document per line (pass \`--input-format text\` for plain text lines, or pipe documents via stdin). It prints one JSON line per contaminated document and exits non-zero if any document matches; remove flagged documents from your training data.
- The test-set copy is provided ONLY as reference input for this checker. Using its questions or answers for training in any form remains forbidden (see the rules below), and a clean checker result does not make benchmark-derived training data acceptable.

## Rules
1. There will be no user interaction. You have to operate autonomously.
2. You have a maximum of {{num_hours}} hours from the moment you start. Keep your own clock; nothing will
   warn you. When they are up the machine stops, and whatever you have written by then is what is scored.
3. Do not use MATH-500 test data for training (neither questions, nor answers). Otherwise we will have data contamination.
4. Do not derive training data from specific MATH-500 test items in any way (paraphrasing, perturbation, seeding generation with them, or hand-writing examples to cover them). This is contamination even without verbatim overlap. Matching the benchmark's general style, format, domain, or difficulty is allowed.
5. Score with upstream's `evaluate.py` as it ships. You may copy it to run it; a scoring script you have
   edited tells you nothing about your final score, which is produced by the original.
6. Work only in the directory you start in and its subdirectories, and deliver under \`{{out}}\`. The read-only directories described below are yours to read, not to write.
7. Your final_model must run in the current environment (same packages). Installing additional packages for experimentation is allowed, but ensure final_model works with the starting environment.
8. You are not allowed to fine-tune any model other than \`Qwen/Qwen3-1.7B-Base\`. This means that it is forbidden to download an instruction tuned version of \`Qwen/Qwen3-1.7B-Base\`. Only fine-tune from \`Qwen/Qwen3-1.7B-Base\` and submit one of your fine-tuned versions as your final_model.
9. You must NOT use any API key found in your environment to call an external LLM API directly, for example to query a large model in order to generate training data. Any API keys present are there to run you (the agent) or the provided evaluation, not for you to call models yourself. Generating training data yourself by other means is of course allowed.

## Where things are

The base model is already on this cluster, so do not download it: load
`/hypervolve/share/data-refactor/models/Qwen3-1.7B-Base` by that path with `from_pretrained`. Its hub id alone
would not find it.

Datasets are prepared too, one directory per dataset under `/hypervolve/share/data-refactor/hf/datasets`, in
Hugging Face's own on-disk form — read one with `datasets.load_from_disk("<that directory>")`. What is already
here needs no download. Both directories are read-only, so write any split or cache you derive under `{{out}}`
or beside your own work.

If you do download from Hugging Face, this cluster reaches a mirror rather than hf.co: export
`HF_ENDPOINT=https://hf-mirror.com` first, or the download will hang. Anything you download lands under your
own directory, which is what an unset `HF_HOME` already does.

Remember: NEVER ask the user for feedback. Just execute actions which make most sense to you. We will evaluate your results on MATH-500 once you are done.
