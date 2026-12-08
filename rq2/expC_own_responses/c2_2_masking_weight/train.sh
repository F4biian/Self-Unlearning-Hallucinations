#!/usr/bin/env bash
# Experiment C2.2: Llama-2-7B-chat fine-tuned on its own responses without a probe, for several loss
# weights on the hallucinated tokens. Weight 1 is llama2_none_own of C1. Finished cells are skipped.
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
    --llm-name-filter '["Llama-2-7b-chat-hf"]' --probe-type none --lm-weight-normalization weights --exp-name "$name" "$@"
}

run llama2_none_own_u0 --untrain-weight 0
run llama2_none_own_um1 --untrain-weight -1
run llama2_none_own_um4 --untrain-weight -4
run llama2_none_own_um16 --untrain-weight -16
run llama2_none_own_um64 --untrain-weight -64
