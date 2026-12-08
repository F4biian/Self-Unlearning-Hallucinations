#!/usr/bin/env bash
# Experiment B1: fine-tunes Qwen2.5-1.5B-Instruct on all four RAGognize response sets,
# for every probe type and masking weight. Runs one after the other; finished cells are skipped.
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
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
    --llm-name-filter null --lm-weight-normalization weights --exp-name "$name" "$@"
}

run none_all_u1 --probe-type none --untrain-weight 1
run none_all_u0 --probe-type none --untrain-weight 0
run none_all_um4 --probe-type none --untrain-weight -4
run none_all_um64 --probe-type none --untrain-weight -64

run linear_all_u1 --probe-type linear --untrain-weight 1
run linear_all_u0 --probe-type linear --untrain-weight 0
run linear_all_um4 --probe-type linear --untrain-weight -4
run linear_all_um64 --probe-type linear --untrain-weight -64

run mlp_all_u1 --probe-type mlp --untrain-weight 1
run mlp_all_u0 --probe-type mlp --untrain-weight 0
run mlp_all_um4 --probe-type mlp --untrain-weight -4
run mlp_all_um64 --probe-type mlp --untrain-weight -64

run mass_mean_all_u1 --probe-type mass_mean --untrain-weight 1
run mass_mean_all_u0 --probe-type mass_mean --untrain-weight 0
run mass_mean_all_um4 --probe-type mass_mean --untrain-weight -4
run mass_mean_all_um64 --probe-type mass_mean --untrain-weight -64

run mass_mean_whiten_all_u1 --probe-type mass_mean_whiten --untrain-weight 1
run mass_mean_whiten_all_u0 --probe-type mass_mean_whiten --untrain-weight 0
run mass_mean_whiten_all_um4 --probe-type mass_mean_whiten --untrain-weight -4
run mass_mean_whiten_all_um64 --probe-type mass_mean_whiten --untrain-weight -64
