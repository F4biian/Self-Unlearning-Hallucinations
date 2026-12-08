#!/usr/bin/env bash
# Experiment C1: test-set answers of both base models and of every fine-tuned model.
# Base models stay in results/gen_base/, fine-tuned ones are moved into ft_results/<cell>/<model>/generations/.
cd "$(dirname "$0")/../.."

TEMPERATURE=${TEMPERATURE:-1.0}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
MAX_TOKENS=${MAX_TOKENS:-300}
PYTHON=${PYTHON:-python}
LLAMA2=meta-llama/Llama-2-7b-chat-hf
LLAMA31=meta-llama/Llama-3.1-8B-Instruct

base() {
  model=$1
  if [ -e "results/gen_base/${model//\//__}/responses.json" ]; then echo "skip base $model"; return; fi
  echo "run  base $model"
  $PYTHON ../core/generate.py --model "$model" --temperature "$TEMPERATURE" --seed "$SEED" \
    --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name gen_base
}

run() {
  name=$1
  model=$2
  slug=${model//\//__}
  out=ft_results/$name/$slug/generations
  if [ -e "$out/responses.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/generate.py --model "$model" --checkpoint "ft_results/$name/$slug/model/final" --temperature "$TEMPERATURE" \
    --seed "$SEED" --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "gen_$name" || return
  mkdir -p "$out"
  mv "results/gen_$name/$slug/responses.json" "results/gen_$name/$slug/cli_parameters.json" "$out/"
}

base $LLAMA2
base $LLAMA31

run llama2_none_own $LLAMA2
run llama2_linear_own $LLAMA2
run llama2_none_foreign-llama31 $LLAMA2
run llama2_linear_foreign-llama31 $LLAMA2

run llama31_none_own $LLAMA31
run llama31_linear_own $LLAMA31
run llama31_none_foreign-llama2 $LLAMA31
run llama31_linear_foreign-llama2 $LLAMA31
