#!/usr/bin/env bash
# Experiment C2.2: test-set answers of the base model and every masking model, at one temperature.
# Temperature 1 goes to generations/, temperature 0 to generations_t0/ (base: results/gen_base_t0/).
cd "$(dirname "$0")/../.."

MODEL=${MODEL:-meta-llama/Llama-2-7b-chat-hf}
TEMPERATURE=${TEMPERATURE:-1.0}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
MAX_TOKENS=${MAX_TOKENS:-300}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}
TAG=""
[ "$(printf '%g' "$TEMPERATURE")" != 1 ] && TAG="_t$(printf '%g' "$TEMPERATURE")"
OUT=generations$TAG

base() {
  if [ -e "results/gen_base$TAG/$SLUG/responses.json" ]; then echo "skip base"; return; fi
  echo "run  base"
  $PYTHON ../core/generate.py --model "$MODEL" --temperature "$TEMPERATURE" --seed "$SEED" \
    --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "gen_base$TAG"
}

run() {
  name=$1
  out=ft_results/$name/$SLUG/$OUT
  if [ -e "$out/responses.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "ft_results/$name/$SLUG/model/final" --temperature "$TEMPERATURE" \
    --seed "$SEED" --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "gen_$name$TAG" || return
  mkdir -p "$out"
  mv "results/gen_$name$TAG/$SLUG/responses.json" "results/gen_$name$TAG/$SLUG/cli_parameters.json" "$out/"
}

base
run llama2_none_own
run llama2_none_own_u0
run llama2_none_own_um1
run llama2_none_own_um4
run llama2_none_own_um16
run llama2_none_own_um64
