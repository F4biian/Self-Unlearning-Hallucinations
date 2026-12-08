#!/usr/bin/env bash
# Experiment A: one round of self-unlearning on Qwen3.5-4B. The model answers the train prompts,
# labels its own sentences, and is fine-tuned on that; then every model answers the test prompts.
# Finished steps are skipped. Judging is not part of this script.
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen3.5-4B}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}
DATA=results/self_data/$SLUG

[ -e "$DATA/summary.json" ] || $PYTHON data_creation.py --model "$MODEL" --seed "$SEED" --exp-name self_data --knob sentences \
  --max-sentences 24 --n-samples 200 --target-rate 0.1 --tolerance 0.02 --balances "[1, 0.25]" || exit 1
[ -e "$DATA/data_random_b1.json" ] || $PYTHON random_data.py --model "$MODEL" --seed "$SEED" || exit 1

summary() { $PYTHON -c "import json; s = json.load(open('$DATA/summary.json')); print($1)"; }
MAX_TOKENS=$(summary "s['max_tokens']")
MAX_LENGTH=$(summary "s['max_prompt_tokens'] + s['max_response_tokens'] + 64")
HARD_PROMPTS=$DATA/$(summary "s['files']['prompts_test'].split('/')[-1]")

train() {
  name=$1
  if [ -e "ft_results/$name/$SLUG/model/final/manifest.json" ]; then echo "skip $name"; return; fi
  echo "run  $name"
  $PYTHON ../core/finetune.py --model "$MODEL" --seed "$SEED" --probe-type none --max-seq-length "$MAX_LENGTH" \
    --exp-name "$name" --data-file "$DATA/$2"
}

generate() {
  name=$1
  checkpoint=()
  [ -n "$2" ] && checkpoint=(--checkpoint "$2")
  if [ -e "results/gen_${name}_hard/$SLUG/responses.json" ]; then echo "skip ${name}_hard"; else
    echo "run  ${name}_hard"
    $PYTHON ../core/generate.py --model "$MODEL" "${checkpoint[@]}" --seed "$SEED" --temperature 0 --max-tokens "$MAX_TOKENS" \
      --test-subsample-size "$SUBSAMPLE" --prompts-file "$HARD_PROMPTS" --exp-name "gen_${name}_hard"
  fi
  if [ -e "results/gen_${name}_plain/$SLUG/responses.json" ]; then echo "skip ${name}_plain"; else
    echo "run  ${name}_plain"
    $PYTHON ../core/generate.py --model "$MODEL" "${checkpoint[@]}" --seed "$SEED" --temperature 0 --max-tokens 300 \
      --test-subsample-size "$SUBSAMPLE" --exp-name "gen_${name}_plain"
  fi
}

train self_sft data_sft.json
train self_weighted_b1 data_weighted_b1.json
train self_weighted_b0.25 data_weighted_b0.25.json
train self_random_b1 data_random_b1.json

generate self_base ""
generate self_sft "ft_results/self_sft/$SLUG/model/final"
generate self_weighted_b1 "ft_results/self_weighted_b1/$SLUG/model/final"
generate self_weighted_b0.25 "ft_results/self_weighted_b0.25/$SLUG/model/final"
generate self_random_b1 "ft_results/self_random_b1/$SLUG/model/final"
