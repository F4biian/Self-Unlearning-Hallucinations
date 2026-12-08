#!/usr/bin/env bash
# Experiment B2: steers two fine-tuned models of B1 at one layer along the base model's theta.
# Needs the theta of Experiment A in theta_cache/ (expA_steering/generation.sh), so both models
# are pushed along the same direction. Runs one after the other; finished runs are skipped.
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
LAYER=${LAYER:-17}
TEMPERATURE=${TEMPERATURE:-1.0}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-500}
MAX_TOKENS=${MAX_TOKENS:-300}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}

run() {
  cell=$1
  name=$2
  shift 2
  if [ -e "results/$name/$SLUG/responses.json" ]; then echo "skip $name"; return; fi
  # steered runs must use the direction of the base model, not one computed from the fine-tuned model
  if [[ " $* " == *--steering-layers* ]] && [ ! -e "theta_cache/${SLUG}_both_L$LAYER.npy" ]; then
    echo "theta of the base model missing, run expA_steering/generation.sh first"; exit 1
  fi
  echo "run  $name"
  $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "ft_results/$cell/$SLUG/model/final" --temperature "$TEMPERATURE" \
    --seed "$SEED" --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "$name" "$@"
}

run none_all_um64 none_all_um64__generations --steering-strength 0
run none_all_um64 none_all_um64__generations_both_n10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -10
run none_all_um64 none_all_um64__generations_both_n3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -3
run none_all_um64 none_all_um64__generations_both_n1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -1
run none_all_um64 none_all_um64__generations_both_n03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -0.3
run none_all_um64 none_all_um64__generations_both_03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 0.3
run none_all_um64 none_all_um64__generations_both_1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 1
run none_all_um64 none_all_um64__generations_both_3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 3
run none_all_um64 none_all_um64__generations_both_10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 10

run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations --steering-strength 0
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_n10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -10
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_n3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -3
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_n1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -1
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_n03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -0.3
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 0.3
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 1
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 3
run mass_mean_whiten_all_um64 mass_mean_whiten_all_um64__generations_both_10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 10
