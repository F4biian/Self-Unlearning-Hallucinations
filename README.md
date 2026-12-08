# Self-Training and the Internal Geometry of Hallucination in Language Models

Code and results of the master's thesis `Self-Training and the Internal Geometry of Hallucination in Language Models`. Everything runs on the
[RAGognize](https://huggingface.co/datasets/F4biian/RAGognize) dataset and builds on
[auto-chasm](https://github.com/F4biian/auto-chasm) for probes, fine-tuning, steering and generation.

| Folder | Question | Thesis |
| --- | --- | --- |
| [`rq1_1`](rq1_1) | Can a probe read hallucinations from the hidden states? | RQ1.1 |
| [`rq1_2`](rq1_2) | Do models with a stronger signal hallucinate less? | RQ1.2 |
| [`rq2`](rq2) | Does a stronger signal reduce hallucinations, and what else does? | RQ2 |
| [`rq3`](rq3) | Can a model reduce its hallucinations by training on its own, self-labeled answers? | RQ3.1, RQ3.2 |
| [`core`](core) | Fine-tuning, generation and the LLM judge, shared by `rq2` and `rq3` | |

Every folder has a README that says what to run.

## Setup

Python 3.12, on Apple Silicon:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-mlx.txt
```

or on a CUDA machine (we recommend this, since the experiments were run on the torch backend too):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-cuda.txt
```

The LLM judge runs on OpenRouter and needs `OPENROUTER_API_KEY`. A few steps need their own environment, which
their READMEs explain.

## Data

No dataset is part of this repository. The scripts download what they need from Hugging Face on first use:
RAGognize, and for the capability benchmarks MMLU-Pro, GPQA Diamond, AIME 2026, LiveCodeBench and IFEval. Each
comes with its own license. The Llama models are gated, so accept their license on Hugging Face and log in once:

```bash
huggingface-cli login
```

## Results

`results/` and `ft_results/` in each folder hold all generated answers to the RAGognize prompts, the judgments,
training logs, figures and tables. For the capability benchmarks only the scores per question are included, not
the answers, since these contain the benchmark questions.

The run scripts skip what is already done, so running them again only fills in what is missing. Model weights are
not included, so to train a model again, move its folder in `ft_results/` out of the way first.

## A Note in AI Assistance

Parts of this code were written with the help of Claude through Claude Code, mostly the plotting and
shell scripts and the final cleanup of the repository plus feedback. The core of the experiments, fine-tuning and generation, was written by hand. Generated code was checked by reviewing it, running it and/or making sure its outputs are plausible.
