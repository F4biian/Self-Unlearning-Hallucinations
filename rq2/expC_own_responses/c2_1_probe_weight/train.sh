#!/usr/bin/env bash
# Experiment C2.1: Llama-2-7B-chat fine-tuned on its own responses with a linear or a whitened mass-mean
# probe, for several weights of the probe loss. The linear probe at weight 1 is llama2_linear_own of C1.
# Finished cells are skipped.
cd "$(dirname "$0")/../.."

MODEL=${MODEL:-meta-llama/Llama-2-7b-chat-hf}
SEED=${SEED:-42}
EPOCHS=${EPOCHS:-5}
MAX_LENGTH=${MAX_LENGTH:-1400}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}

run() {
  name=$1
  shift
  if [ -e "ft_results/$name/$SLUG/model/final/manifest.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/finetune.py --model "$MODEL" --seed "$SEED" --num-epochs "$EPOCHS" --max-seq-length "$MAX_LENGTH" \
    --llm-name-filter '["Llama-2-7b-chat-hf"]' --exp-name "$name" "$@"
}

run llama2_linear_own_lam2 --probe-type linear --probe-lambda 2
run llama2_linear_own_lam4 --probe-type linear --probe-lambda 4
run llama2_linear_own_lam8 --probe-type linear --probe-lambda 8
run llama2_linear_own_lam16 --probe-type linear --probe-lambda 16
run llama2_linear_own_lam32 --probe-type linear --probe-lambda 32

run llama2_mass_mean_whiten_own_lam1 --probe-type mass_mean_whiten --probe-lambda 1
run llama2_mass_mean_whiten_own_lam2 --probe-type mass_mean_whiten --probe-lambda 2
run llama2_mass_mean_whiten_own_lam4 --probe-type mass_mean_whiten --probe-lambda 4
run llama2_mass_mean_whiten_own_lam8 --probe-type mass_mean_whiten --probe-lambda 8
run llama2_mass_mean_whiten_own_lam16 --probe-type mass_mean_whiten --probe-lambda 16
run llama2_mass_mean_whiten_own_lam32 --probe-type mass_mean_whiten --probe-lambda 32
