#!/usr/bin/env bash
# Experiment C2.1: test-set answers of every fine-tuned model, moved into ft_results/<cell>/<model>/generations/.
# The base model and the no-probe and linear (weight 1) models come from C1.
cd "$(dirname "$0")/../.."

MODEL=${MODEL:-meta-llama/Llama-2-7b-chat-hf}
TEMPERATURE=${TEMPERATURE:-1.0}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
MAX_TOKENS=${MAX_TOKENS:-300}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}

run() {
  name=$1
  out=ft_results/$name/$SLUG/generations
  if [ -e "$out/responses.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "ft_results/$name/$SLUG/model/final" --temperature "$TEMPERATURE" \
    --seed "$SEED" --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "gen_$name" || return
  mkdir -p "$out"
  mv "results/gen_$name/$SLUG/responses.json" "results/gen_$name/$SLUG/cli_parameters.json" "$out/"
}

run llama2_linear_own_lam2
run llama2_linear_own_lam4
run llama2_linear_own_lam8
run llama2_linear_own_lam16
run llama2_linear_own_lam32

run llama2_mass_mean_whiten_own_lam1
run llama2_mass_mean_whiten_own_lam2
run llama2_mass_mean_whiten_own_lam4
run llama2_mass_mean_whiten_own_lam8
run llama2_mass_mean_whiten_own_lam16
run llama2_mass_mean_whiten_own_lam32
