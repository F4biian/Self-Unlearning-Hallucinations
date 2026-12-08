#!/usr/bin/env bash
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}

run() {
  model=$1 probe=$2
  if [ -e "rq1_1/results/sep_$probe/${model//\//__}/probes.csv" ]; then echo "skip $probe $model"; return; fi
  echo "run  $probe $model"
  $PYTHON rq1_1/separability.py --model "$model" --probe-type "$probe" --exp-name "sep_$probe" \
    --num-epochs 3.0 --save-steps-in-epochs 0.25 || echo "FAILED $probe $model"
}

# four probe types on two models
for model in Qwen/Qwen3-0.6B Qwen/Qwen3-4B; do
  for probe in linear mlp mass_mean mass_mean_whiten; do
    run "$model" "$probe"
  done
done

# the whitened mass-mean probe on five Qwen generations, base and instruct
for model in \
  Qwen/Qwen1.5-0.5B Qwen/Qwen1.5-0.5B-Chat Qwen/Qwen1.5-1.8B Qwen/Qwen1.5-1.8B-Chat \
  Qwen/Qwen1.5-4B Qwen/Qwen1.5-4B-Chat Qwen/Qwen1.5-7B Qwen/Qwen1.5-7B-Chat \
  Qwen/Qwen2-0.5B Qwen/Qwen2-0.5B-Instruct Qwen/Qwen2-1.5B Qwen/Qwen2-1.5B-Instruct Qwen/Qwen2-7B Qwen/Qwen2-7B-Instruct \
  Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-1.5B-Instruct \
  Qwen/Qwen2.5-3B Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B Qwen/Qwen2.5-7B-Instruct \
  Qwen/Qwen3-0.6B-Base Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B-Base Qwen/Qwen3-1.7B \
  Qwen/Qwen3-4B-Base Qwen/Qwen3-4B Qwen/Qwen3-8B-Base Qwen/Qwen3-8B \
  Qwen/Qwen3.5-0.8B-Base Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B-Base Qwen/Qwen3.5-2B \
  Qwen/Qwen3.5-4B-Base Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B-Base Qwen/Qwen3.5-9B; do
  run "$model" mass_mean_whiten
done
