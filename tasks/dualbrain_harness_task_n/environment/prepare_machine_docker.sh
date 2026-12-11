#!/usr/bin/env bash
set -euo pipefail
task_infer=/opt/task-tree/assets/infer
mkdir -p /usr/share/nltk_data/tokenizers
if [ ! -d /usr/share/nltk_data/tokenizers/punkt_tab ]; then
  cp -r "$task_infer/envs/cua/share/nltk_data/tokenizers/punkt_tab" /usr/share/nltk_data/tokenizers/
  chmod -R go-w /usr/share/nltk_data
fi
"$task_infer/envs/cua/bin/python" -I -B -c 'import nltk; nltk.data.find("tokenizers/punkt_tab")'
