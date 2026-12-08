# RQ1.1: Can a probe read hallucinations from the hidden states?

A frozen model reads the RAGognize answers, and one probe per layer predicts for every answer token whether it is
hallucinated. The layer is chosen on the validation answers and the probe is scored on the test answers (AUROC).

First four probe types on Qwen3-0.6B and Qwen3-4B, then the whitened mass-mean probe on 38 models: five Qwen
generations (1.5 to 3.5), 0.5B to 9B, each as base and instruct model.

## Run

From the repository root:

```bash
rq1_1/run.sh
```

```bash
python rq1_1/plot.py
```

The figures and the table end up in `rq1_1/results/`.

<details>
<summary>Probe types</summary>

- `linear`: logistic regression
- `mlp`: one hidden layer with 256 units
- `mass_mean`: the direction from the mean hidden state of the faithful tokens to that of the hallucinated ones
- `mass_mean_whiten`: the same direction times the inverse covariance

The trained probes use class-balanced BCE, three epochs and early stopping on the validation AUROC.

</details>

<details>
<summary>Options of separability.py</summary>

| Option | Default | |
| --- | --- | --- |
| `--model` | `Qwen/Qwen3-0.6B` | |
| `--probe-type` | `linear` | see above |
| `--exp-name` | `separability` | output folder in `results/` |
| `--prompt-type` | `both` | `answerable`, `unanswerable` or `both` |
| `--num-epochs` | 5 | `run.sh` uses 3 |
| `--max-seq-length` | 1800 | |
| `--seed` | 42 | |

`PYTHON=.venv/bin/python rq1_1/run.sh` picks the interpreter.

</details>
