#!/usr/bin/env bash
# Experiment A: test-set generations of Qwen2.5-1.5B-Instruct, steered at one layer along theta.
# Runs one after the other; finished runs are skipped.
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
  name=$1
  shift
  if [ -e "results/$name/$SLUG/responses.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/generate.py --model "$MODEL" --temperature "$TEMPERATURE" --seed "$SEED" \
    --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "$name" "$@"
}

run generations --steering-strength 0

run generations_answerable_n10 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength -10
run generations_answerable_n3 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength -3
run generations_answerable_n1 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength -1
run generations_answerable_n03 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength -0.3
run generations_answerable_03 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength 0.3
run generations_answerable_1 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength 1
run generations_answerable_3 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength 3
run generations_answerable_10 --steering-layers "[$LAYER]" --steering-answ-type answerable --steering-strength 10

run generations_unanswerable_n10 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength -10
run generations_unanswerable_n3 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength -3
run generations_unanswerable_n1 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength -1
run generations_unanswerable_n03 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength -0.3
run generations_unanswerable_03 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength 0.3
run generations_unanswerable_1 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength 1
run generations_unanswerable_3 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength 3
run generations_unanswerable_10 --steering-layers "[$LAYER]" --steering-answ-type unanswerable --steering-strength 10

run generations_both_n10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -10
run generations_both_n3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -3
run generations_both_n1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -1
run generations_both_n03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength -0.3
run generations_both_03 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 0.3
run generations_both_1 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 1
run generations_both_3 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 3
run generations_both_10 --steering-layers "[$LAYER]" --steering-answ-type both --steering-strength 10
