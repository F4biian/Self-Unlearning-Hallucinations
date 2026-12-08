#!/usr/bin/env bash
# RQ1.2: hallucination rate of the 38 models of RQ1.1. Every model answers half of the RAGognize test prompts
# (generate.py, main environment), the RAGognizer detector labels the answers (detect.py, detector environment).
# Finished steps are skipped.
#   rq1_2/run.sh
#   PYTHON=.venv/bin/python DETECTOR_PYTHON=.venv-detector/bin/python rq1_2/run.sh
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
DETECTOR_PYTHON=${DETECTOR_PYTHON:-.venv-detector/bin/python}

[ -e rq1_2/results/detector_calibration.json ] || $DETECTOR_PYTHON rq1_2/detect.py --calibrate || exit 1

run() {
  model=$1 variant=$2
  folder=rq1_2/results/${model//\//__}
  if [ -e "$folder/rate.json" ]; then echo "skip $model"; return; fi
  echo "run  $model"
  flags=()
  [ "$variant" = base ] && flags+=(--base)
  [ -e "$folder/generations.jsonl" ] || $PYTHON rq1_2/generate.py --model "$model" "${flags[@]}" || { echo "FAILED $model"; return; }
  $DETECTOR_PYTHON rq1_2/detect.py --model "$model" || echo "FAILED $model"
}

for size in 0.5B 1.8B 4B 7B; do run Qwen/Qwen1.5-$size base; run Qwen/Qwen1.5-$size-Chat instruct; done
for size in 0.5B 1.5B 7B; do run Qwen/Qwen2-$size base; run Qwen/Qwen2-$size-Instruct instruct; done
for size in 0.5B 1.5B 3B 7B; do run Qwen/Qwen2.5-$size base; run Qwen/Qwen2.5-$size-Instruct instruct; done
for size in 0.6B 1.7B 4B 8B; do run Qwen/Qwen3-$size-Base base; run Qwen/Qwen3-$size instruct; done
for size in 0.8B 2B 4B 9B; do run Qwen/Qwen3.5-$size-Base base; run Qwen/Qwen3.5-$size instruct; done
