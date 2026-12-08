# Experiment B: capability benchmarks

Does self-training cost general capabilities? The base model and the self-trained models answer five benchmarks
with vLLM, greedy and with one answer per prompt.

| Benchmark | Prompts | Token limit | Score |
| --- | --- | --- | --- |
| MMLU-Pro | 12,032, five examples per category | 2048 | accuracy |
| GPQA Diamond | 198 x 10 option orders | 16384 | accuracy |
| AIME 2026 | 30 | 65500 | accuracy |
| LiveCodeBench | `release_latest` | 16384 | pass@1 |
| IFEval | 541 | 1280 | prompt-level strict accuracy |

## Setup

vLLM gets its own environment, so it does not touch the training one. From `rq3/`:

```bash
python3 -m venv .venv-bench
.venv-bench/bin/pip install vllm lm-eval langdetect immutabledict nltk pebble sympy regex loguru antlr4-python3-runtime==4.11.0
git clone https://github.com/LiveCodeBench/LiveCodeBench.git expB_benchmarks/LiveCodeBench
git clone https://github.com/eth-sri/matharena.git expB_benchmarks/matharena
```

## Run

From `rq3/`, first a quick check with two prompts per benchmark, then everything:

```bash
DRY_RUN=1 PYTHON=.venv-bench/bin/python expB_benchmarks/run.sh
```

```bash
PYTHON=.venv-bench/bin/python expB_benchmarks/run.sh own_labels_kl loop_own_labels_kl
```

```bash
python expB_benchmarks/plot.py
```

The base model always runs. The other models are given by name: `sft`, `own_labels`, `random_labels`,
`own_labels_kl`, `random_labels_kl` (Experiment A) and `loop_own_labels_kl`, `loop_random_labels_kl`
(Experiment C). Fine-tuned models are merged into a plain model folder first (`merged/`, about 9 GB each).

The figures and the table end up in `expB_benchmarks/results/`, the answers in `results/<model>/<benchmark>.json`.
These contain the benchmark questions and are not part of the repository. `python expB_benchmarks/scores.py`
writes `<benchmark>_scores.json` next to them with only the scores per question, and `plot.py` falls back to
these when the full files are missing.

<details>
<summary>Differences from the reference code</summary>

Prompts, token limits and scoring follow the reference code of each benchmark (MMLU-Pro `evaluate_from_local.py`,
GPQA `gpqa_eval.py` of simple-evals, AIME the MathArena config, LiveCodeBench `lcb_runner`, IFEval
lm-evaluation-harness), except:

- Greedy decoding and one answer per prompt everywhere, where the references sample several answers.
- Chat prompts run with thinking off, as in training.
- GPQA and LiveCodeBench get 16384 tokens instead of the defaults of their runners (1024 and 2000). At 4096
  tokens, about half of the GPQA answers were still reasoning, not looping.
- LiveCodeBench runs without the stop at `###` (only meant for base models; it cut half of the answers before any
  code) and with the `OpenAIChat` style, since it has no entry for Qwen3.5.

</details>

<details>
<summary>Settings</summary>

Environment variables of `run.sh`: `MODEL` (Qwen/Qwen3.5-4B), `PYTHON`, `DRY_RUN=1` (two prompts per benchmark),
`LIMIT=50` (50 prompts per benchmark, with a time estimate), `BENCHMARKS=livecodebench,ifeval` (only these),
`GPU_MEMORY` (0.85, the share of the GPU vLLM reserves).

`plot.py --runs limit50` plots a short run instead.

</details>
