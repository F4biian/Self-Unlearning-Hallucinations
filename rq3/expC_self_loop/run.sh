#!/usr/bin/env bash
# Experiment C: a second round of self-unlearning. The KL model of experiment A (own labels, balance 1) answers the
# hard train prompts again, labels its own sentences, and its LoRA is trained further with the special-token KL,
# once with these labels and once with them shuffled. Finished steps are skipped. Judging is not part of this script.
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen3.5-4B}
SEED=${SEED:-42}
SUBSAMPLE=${SUBSAMPLE:-1000}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}
ROUND1=ft_results/self_weighted_b1_kl/$SLUG/model/final
DATA=results/loop_kl_data/$SLUG

[ -e "$ROUND1/manifest.json" ] || { echo "run expA_self_unlearning/run_special_kl.sh first"; exit 1; }
[ -e "$DATA/summary.json" ] || $PYTHON data_creation.py --model "$MODEL" --checkpoint "$ROUND1" --seed "$SEED" --exp-name loop_kl_data \
  --knob sentences --knob-value 24 --balances "[1]" || exit 1
[ -e "$DATA/data_random_b1.json" ] || $PYTHON random_data.py --model "$MODEL" --seed "$SEED" --exp-name loop_kl_data || exit 1

summary() { $PYTHON -c "import json; s = json.load(open('$DATA/summary.json')); print($1)"; }
MAX_TOKENS=$(summary "s['max_tokens']")
MAX_LENGTH=$(summary "s['max_prompt_tokens'] + s['max_response_tokens'] + 64")
HARD_PROMPTS=$DATA/$(summary "s['files']['prompts_test'].split('/')[-1]")

run() {
  name=$1
  checkpoint=ft_results/$name/$SLUG/model/final
  if [ -e "$checkpoint/manifest.json" ]; then echo "skip $name"; else
    echo "run  $name"
    $PYTHON ../core/finetune.py --model "$MODEL" --seed "$SEED" --probe-type none --max-seq-length "$MAX_LENGTH" \
      --init-checkpoint "$ROUND1" --exp-name "$name" --data-file "$DATA/$2" --special-kl || exit 1
  fi
  if [ -e "results/gen_${name}_hard/$SLUG/responses.json" ]; then echo "skip ${name}_hard"; else
    echo "run  ${name}_hard"
    $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "$checkpoint" --seed "$SEED" --temperature 0 --max-tokens "$MAX_TOKENS" \
      --test-subsample-size "$SUBSAMPLE" --prompts-file "$HARD_PROMPTS" --exp-name "gen_${name}_hard"
  fi
  if [ -e "results/gen_${name}_plain/$SLUG/responses.json" ]; then echo "skip ${name}_plain"; else
    echo "run  ${name}_plain"
    $PYTHON ../core/generate.py --model "$MODEL" --checkpoint "$checkpoint" --seed "$SEED" --temperature 0 --max-tokens 300 \
      --test-subsample-size "$SUBSAMPLE" --exp-name "gen_${name}_plain"
  fi
}

run self_loop_weighted_b1_kl data_weighted_b1.json
run self_loop_random_b1_kl data_random_b1.json
