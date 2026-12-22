#!/bin/zsh
# Generate with every model, one at a time so they never compete for the GPU.
set -uo pipefail
cd ${0:A:h}/../..
P=post-training/multilingual
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token} TOKENIZERS_PARALLELISM=false
models=($@); (( $#models )) || models=(pokka mini pocket kokoro qwen)
failed=()
for model in $models; do
  python=.venv/bin/python
  [[ $model == (qwen|kokoro) ]] && python=.venv-kokoro/bin/python
  seeds=(); [[ $model == kokoro ]] && seeds=(470) # Kokoro has no sampling, so one pass is enough.
  if ! $python -u $P/generate.py $model $seeds; then
    echo "FAILED $model" >&2
    failed+=($model)
  fi
done
(( $#failed == 0 )) || { echo "Failed models: $failed" >&2; exit 1; }
