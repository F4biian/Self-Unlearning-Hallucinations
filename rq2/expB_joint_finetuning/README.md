# Experiment B: fine-tuning with a probe

B1: Qwen2.5-1.5B-Instruct is fine-tuned with LoRA on the RAGognize train answers of all four source models,
with a probe trained jointly (none, linear, MLP, mass mean, whitened mass mean) and a loss weight on the
hallucinated tokens (1, 0, -4, -64). That gives 20 models. Each answers the 491 test prompts of Experiment A, and
a whitened mass-mean probe fitted afterwards on every model makes their AUROCs comparable.

B2: The two models with weight -64, without a probe and with the whitened mass-mean probe, are steered like
the base model in Experiment A, along the direction of the base model.

## Run

From `rq2/`. B1:

```bash
expB_joint_finetuning/train.sh
```

```bash
expB_joint_finetuning/generate.sh
```

```bash
../core/judge.sh ft_results
```

```bash
expB_joint_finetuning/posthoc.sh
```

```bash
python expB_joint_finetuning/plot.py
```

B2, after Experiment A and B1:

```bash
expB_joint_finetuning/steering.sh
```

```bash
for d in results/*__generations*; do ../core/judge.sh "$d"; done
```

```bash
python expB_joint_finetuning/plot_steering.py
```

The figures and tables end up in `expB_joint_finetuning/results/`.

<details>
<summary>Settings</summary>

`train.sh`: `MODEL` (Qwen/Qwen2.5-1.5B-Instruct), `SEED` (42), `EPOCHS` (5), `MAX_LENGTH` (1400), `PYTHON`.
The models go to `ft_results/<probe>_all_<weight>/`.

`generate.sh` and `steering.sh`: `MODEL`, `TEMPERATURE` (1.0), `SEED` (42), `SUBSAMPLE` (500), `MAX_TOKENS` (300),
and for `steering.sh` also `LAYER` (17).

These models were trained before loss weights were absolute, so `train.sh` passes
`--lm-weight-normalization weights` to reproduce them.

</details>
