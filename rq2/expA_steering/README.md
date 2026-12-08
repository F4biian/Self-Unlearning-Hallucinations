# Experiment A: steering

Qwen2.5-1.5B-Instruct is steered at layer 17 along the hallucination direction: the mean hidden state of
hallucinated tokens minus that of faithful tokens in the RAGognize train answers. The direction comes from the
answerable prompts, the unanswerable prompts or all prompts, and is added with strengths from -10 to 10. Every run
answers the same 491 test prompts, and the judge rates the answers.

## Run

From `rq2/`:

```bash
expA_steering/generation.sh
```

```bash
for d in results/generations*; do ../core/judge.sh "$d"; done
```

```bash
python expA_steering/plot.py
```

The figures and the table end up in `expA_steering/results/`.

<details>
<summary>Settings</summary>

Environment variables of `generation.sh`: `MODEL` (Qwen/Qwen2.5-1.5B-Instruct), `LAYER` (17), `TEMPERATURE` (1.0),
`SEED` (42), `SUBSAMPLE` (500), `MAX_TOKENS` (300), `PYTHON`. For example:

```bash
TEMPERATURE=0 expA_steering/generation.sh
```

The answers go to `results/generations*/`, the directions to `theta_cache/`.

</details>
