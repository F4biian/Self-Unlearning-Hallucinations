#!/usr/bin/env bash
# Experiment B1: test-set answers of every fine-tuned model, moved into ft_results/<cell>/<model>/generations/.
# Runs one after the other; finished cells are skipped.
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
TEMPERATURE=${TEMPERATURE:-1.0}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-500}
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

run none_all_u1
run none_all_u0
run none_all_um4
run none_all_um64

run linear_all_u1
run linear_all_u0
run linear_all_um4
run linear_all_um64

run mlp_all_u1
run mlp_all_u0
run mlp_all_um4
run mlp_all_um64

run mass_mean_all_u1
run mass_mean_all_u0
run mass_mean_all_um4
run mass_mean_all_um64

run mass_mean_whiten_all_u1
run mass_mean_whiten_all_u0
run mass_mean_whiten_all_um4
run mass_mean_whiten_all_um64
