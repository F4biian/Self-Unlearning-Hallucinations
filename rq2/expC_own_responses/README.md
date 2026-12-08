# Experiment C: fine-tuning on own responses

Llama-2-7b-chat and Llama-3.1-8B-Instruct are fine-tuned with LoRA on RAGognize train answers. Every fine-tuned
model answers the 980 test prompts and the judge rates the answers. All commands run from `rq2/`, in this order.

## C1: own and foreign responses

Both models on their own and on the other model's answers, without a probe and with a linear probe.

```bash
expC_own_responses/c1_distillation/train.sh
```

```bash
expC_own_responses/c1_distillation/generate.sh
```

```bash
../core/judge.sh results/gen_base
```

```bash
../core/judge.sh ft_results
```

```bash
python expC_own_responses/c1_distillation/plot.py
```

## C2.1: probe weight

Llama-2-7b-chat on its own answers with a linear or whitened mass-mean probe, probe weight 1 to 32.

```bash
expC_own_responses/c2_1_probe_weight/train.sh
```

```bash
expC_own_responses/c2_1_probe_weight/generate.sh
```

```bash
../core/judge.sh ft_results
```

```bash
python expC_own_responses/c2_1_probe_weight/plot.py
```

## C2.2: unlearning weight

Llama-2-7b-chat on its own answers without a probe, loss weight 0, -1, -4, -16 or -64 on the hallucinated tokens,
answered at temperature 1 and 0.

```bash
expC_own_responses/c2_2_masking_weight/train.sh
```

```bash
expC_own_responses/c2_2_masking_weight/generate.sh
```

```bash
TEMPERATURE=0 expC_own_responses/c2_2_masking_weight/generate.sh
```

```bash
../core/judge.sh results/gen_base_t0
```

```bash
../core/judge.sh ft_results
```

```bash
python expC_own_responses/c2_2_masking_weight/plot.py
```

## C2.3: where unlearning acts

MAttr ([Arora et al. 2026](https://github.com/aryamanarora/matryoshka-attribution)) ranks the singular directions
of the LoRA update with weight -64. The base model then gets only the top or random directions, the whole update
scaled down, or only the top direction of two layer groups. Each direction is also used as a probe.

MAttr needs its own environment, set up once from `rq2/`:

```bash
mkdir -p expC_own_responses/c2_3_geometry/mattr && cd expC_own_responses/c2_3_geometry/mattr
git clone https://github.com/aryamanarora/matryoshka-attribution.git
git clone https://github.com/aryamanarora/matryoshka-attribution-parameters.git
git -C matryoshka-attribution checkout af82b2e
git -C matryoshka-attribution-parameters checkout cd30b47
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0 transformers==5.14.1 peft==0.19.1 accelerate pyyaml scipy matplotlib
.venv/bin/python -m pip install --no-deps --ignore-requires-python -e ./matryoshka-attribution -e ./matryoshka-attribution-parameters
```

Then from `rq2/`:

```bash
C=expC_own_responses/c2_3_geometry
MATTR=$C/mattr/.venv/bin/python
RUN=$C/mattr/runs/um64
CELL=ft_results/llama2_none_own_um64/meta-llama__Llama-2-7b-chat-hf
python $C/export.py --cell $CELL --out $RUN
$MATTR $C/fit.py --run $RUN --grad-checkpointing --steps 2000
$MATTR $C/readout.py --run $RUN --cell $CELL --fracs 0.01,0.05,0.2
$MATTR $C/edited_checkpoints.py --run $RUN --cell $CELL
$C/generate.sh
for d in results/mattr_um64_*; do ../core/judge.sh "$d"; done
$MATTR $C/geometry.py
$MATTR $C/edits_kept.py
$MATTR $C/block_directions.py
$MATTR $C/read_probe.py
python $C/plot.py
```

`fit.py --check-only` checks the export first: with all directions kept the loss must match the fine-tuned model,
with none the base model.

## Results

Each sub-experiment writes its figures and tables to its own `results/`.

<details>
<summary>Settings</summary>

`train.sh`: `MODEL` (meta-llama/Llama-2-7b-chat-hf, not in C1, which trains both models), `SEED` (42), `EPOCHS`
(5), `MAX_LENGTH` (1400), `PYTHON`. The models go to `ft_results/<name>/`.

`generate.sh`: `MODEL` (not in C1), `TEMPERATURE` (1.0, not in C2.3, which sets it per run), `SEED` (42),
`SUBSAMPLE` (1000), `MAX_TOKENS` (300). The answers go to `generations/` of each model, at temperature 0 to
`generations_t0/`, for C2.3 to `results/mattr_um64_*/`.

The C2.2 models were trained before loss weights were absolute, so `train.sh` passes
`--lm-weight-normalization weights`.

</details>
