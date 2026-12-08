#!/usr/bin/env bash
# Experiment B: capability benchmarks (MMLU-Pro, GPQA Diamond, AIME 2026, LiveCodeBench, IFEval) of the base model and
# models of experiment A, by default own labels with the special-token KL. Finished benchmarks are skipped.
#   expB_benchmarks/run.sh
#   expB_benchmarks/run.sh own_labels_kl sft   other models: sft, own_labels, random_labels, own_labels_kl, random_labels_kl, loop_own_labels_kl, loop_random_labels_kl
#   DRY_RUN=1 expB_benchmarks/run.sh     2 prompts per benchmark
#   LIMIT=50 expB_benchmarks/run.sh      50 prompts per benchmark, with a time estimate for the full run
#   GPU_MEMORY=0.4 expB_benchmarks/run.sh   the share of the GPU vLLM reserves (weights + KV cache)
#   BENCHMARKS=livecodebench expB_benchmarks/run.sh   only these benchmarks (comma-separated)
cd "$(dirname "$0")/.."

MODEL=${MODEL:-Qwen/Qwen3.5-4B}
LIMIT=${LIMIT:-}
DRY_RUN=${DRY_RUN:-0}
GPU_MEMORY=${GPU_MEMORY:-0.85}
BENCHMARKS=${BENCHMARKS:-}
PYTHON=${PYTHON:-python}
SLUG=${MODEL//\//__}
MERGED=expB_benchmarks/merged

merge() {
  if [ -e "$MERGED/$1/config.json" ]; then echo "skip merge $1"; return; fi
  echo "run  merge $1"
  $PYTHON expB_benchmarks/merge.py --checkpoint "ft_results/$1/$SLUG/model/final" --out "$MERGED/$1" || exit 1
}

bench() {
  flags=()
  [ -n "$LIMIT" ] && flags+=(--limit "$LIMIT")
  [ "$DRY_RUN" = 1 ] && flags+=(--dry-run)
  [ -n "$BENCHMARKS" ] && flags+=(--benchmarks "$BENCHMARKS")
  echo "run  bench $1"
  $PYTHON expB_benchmarks/bench.py --model "$2" --name "$1" --gpu-memory "$GPU_MEMORY" "${flags[@]}"
}

checkpoint() {
  case $1 in
    sft) echo self_sft ;;
    own_labels) echo self_weighted_b1 ;;
    random_labels) echo self_random_b1 ;;
    own_labels_kl) echo self_weighted_b1_kl ;;
    random_labels_kl) echo self_random_b1_kl ;;
    loop_own_labels_kl) echo self_loop_weighted_b1_kl ;;
    loop_random_labels_kl) echo self_loop_random_b1_kl ;;
    *) echo "unknown model $1" >&2; exit 1 ;;
  esac
}

[ $# -gt 0 ] || set -- own_labels_kl
for name in "$@"; do checkpoint "$name" > /dev/null || exit 1; done

finished() {
  [ -z "$LIMIT" ] && [ "$DRY_RUN" != 1 ] || return 1
  for b in $(echo "${BENCHMARKS:-mmlu_pro,gpqa_diamond,aime_2026,livecodebench,ifeval}" | tr , ' '); do
    [ -e "expB_benchmarks/results/$1/$b.json" ] || [ -e "expB_benchmarks/results/$1/${b}_scores.json" ] || return 1
  done
}

if finished base; then echo "skip bench base"; else bench base "$MODEL"; fi
for name in "$@"; do
  if finished "$name"; then echo "skip bench $name"; continue; fi
  folder=$(checkpoint "$name")
  merge "$folder"
  bench "$name" "$MERGED/$folder"
done
