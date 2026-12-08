#!/usr/bin/env bash
# Experiment C2.3: test-set answers of the edited models of readout.py and edited_checkpoints.py,
# written to results/mattr_um64_<checkpoint>[_t1]/. Finished runs are skipped.
cd "$(dirname "$0")/../.."

MODEL=${MODEL:-meta-llama/Llama-2-7b-chat-hf}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
MAX_TOKENS=${MAX_TOKENS:-300}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}
CHECKPOINTS=expC_own_responses/c2_3_geometry/mattr/runs/um64/svd/checkpoints

run() {
  name=$1
  temperature=$2
  exp=mattr_um64_$name
  [ "$temperature" != 0 ] && exp=${exp}_t$temperature
  if [ -e "results/$exp/$SLUG/responses.json" ]; then echo "skip $exp"; return; fi
  echo "run  $exp"
  $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "$CHECKPOINTS/$name" --temperature "$temperature" --seed "$SEED" \
    --test-subsample-size "$SUBSAMPLE" --max-tokens "$MAX_TOKENS" --exp-name "$exp"
}

run top_0.01 0
run top_0.05 0
run top_0.2 0
run random_0.01 0
run random_0.05 0
run random_0.2 0

run scaled_0.4 0
run top1_x4 0
run scaled_0.4 1
run top1_x4 1
