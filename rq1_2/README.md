# RQ1.2: Do models with a stronger signal hallucinate less?

The 38 models of RQ1.1 answer the same 1,388 RAGognize test prompts, and the RAGognizer detector decides which
answers are hallucinated. The hallucination rate of each model is then compared to its probe AUROC from RQ1.1
(Spearman correlation, also with model size held fixed).

## Setup

The detector needs old library versions, so it gets its own environment:

```bash
python3 -m venv .venv-detector
.venv-detector/bin/pip install -r rq1_2/requirements-detector.txt
```

## Run

From the repository root, after RQ1.1:

```bash
rq1_2/run.sh
```

```bash
python rq1_2/plot.py
```

The figure and the table end up in `rq1_2/results/`.

<details>
<summary>How the answers are generated and labeled</summary>

Every model answers greedily, with at most 512 tokens and reasoning off. Before each prompt it sees the same four
example answers from the train prompts, two answerable and two unanswerable. Instruct models get them as chat
turns, base models as plain text. This is why `rq1_2` has its own `generate.py` instead of the one in `core`.

The detector ([`F4biian/RAGognizer-Llama-2-7b-chat-hf`](https://huggingface.co/F4biian/RAGognizer-Llama-2-7b-chat-hf))
gives every answer token a hallucination probability. An answer counts as hallucinated when its highest token
probability reaches 0.962, the threshold with the best F1 on the annotated RAGognize train answers.

</details>

<details>
<summary>Options</summary>

`run.sh` reads `PYTHON` (main environment) and `DETECTOR_PYTHON` (default `.venv-detector/bin/python`).

`generate.py`: `--model`, `--base` for base models, `--demos` (4), `--max-tokens` (512), `--fraction` of the test
questions (0.5), `--seed` (0).

`detect.py`: `--calibrate` to choose the threshold, `--model` to label one model's answers, `--device` (`cuda`).

</details>
