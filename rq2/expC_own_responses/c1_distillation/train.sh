#!/usr/bin/env bash
# Experiment C1: Llama-2-7B-chat and Llama-3.1-8B-Instruct fine-tuned on their own and on each other's
# RAGognize train responses, without a probe and with a linear probe. Finished cells are skipped.
cd "$(dirname "$0")/../.."

SEED=${SEED:-42}
EPOCHS=${EPOCHS:-5}
MAX_LENGTH=${MAX_LENGTH:-1400}
PYTHON=${PYTHON:-python}
LLAMA2=meta-llama/Llama-2-7b-chat-hf
LLAMA31=meta-llama/Llama-3.1-8B-Instruct

run() {
  name=$1
  model=$2
  shift 2
  if [ -e "ft_results/$name/${model//\//__}/model/final/manifest.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/finetune.py --model "$model" --seed "$SEED" --num-epochs "$EPOCHS" --max-seq-length "$MAX_LENGTH" --exp-name "$name" "$@"
}

run llama2_none_own $LLAMA2 --probe-type none --llm-name-filter '["Llama-2-7b-chat-hf"]'
run llama2_linear_own $LLAMA2 --probe-type linear --llm-name-filter '["Llama-2-7b-chat-hf"]'
run llama2_none_foreign-llama31 $LLAMA2 --probe-type none --llm-name-filter '["Llama-3.1-8B-Instruct"]'
run llama2_linear_foreign-llama31 $LLAMA2 --probe-type linear --llm-name-filter '["Llama-3.1-8B-Instruct"]'

run llama31_none_own $LLAMA31 --probe-type none --llm-name-filter '["Llama-3.1-8B-Instruct"]'
run llama31_linear_own $LLAMA31 --probe-type linear --llm-name-filter '["Llama-3.1-8B-Instruct"]'
run llama31_none_foreign-llama2 $LLAMA31 --probe-type none --llm-name-filter '["Llama-2-7b-chat-hf"]'
run llama31_linear_foreign-llama2 $LLAMA31 --probe-type linear --llm-name-filter '["Llama-2-7b-chat-hf"]'
