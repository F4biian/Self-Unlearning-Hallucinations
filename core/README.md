# core

The scripts that `rq2` and `rq3` share. They are called by the run scripts of the experiments and write to
`results/` and `ft_results/` of the folder they are called from.

- `finetune.py`: LoRA fine-tuning, optionally with a probe trained jointly and loss weights on hallucinated spans
  (negative weights unlearn)
- `special_kl.py`: the special-token KL of `rq3`
- `generate.py`: answers to the test prompts, optionally from a fine-tuned checkpoint or steered
- `llm_judge.py`: the LLM judge (GLM-5.3-Flash on OpenRouter)
- `judge.sh`: runs the judge on every `responses.json` below a folder

To judge everything one experiment generated, from `rq2/`:

```bash
../core/judge.sh ft_results
```

<details>
<summary>finetune.py</summary>

| Option | Default | |
| --- | --- | --- |
| `--model` | | base model |
| `--exp-name` | `ft` | output folder in `ft_results/` |
| `--llm-name-filter` | `["Llama-2-7b-chat-hf"]` | which RAGognize responses to train on, `null` for all |
| `--data-file` | | own responses with weighted spans instead (from `rq3/data_creation.py`) |
| `--probe-type` | `none` | `linear`, `mlp`, `mass_mean`, `mass_mean_whiten` |
| `--probe-lambda` | 1.0 | weight of the probe loss |
| `--probe-layer-depth` | 0.5 | layer of the probe, relative to the depth |
| `--untrain-weight` | | loss weight on hallucinated tokens, e.g. 0 (masked) or -64 (unlearned) |
| `--lm-weight-normalization` | `tokens` | `weights` reproduces runs from before auto-chasm made loss weights absolute |
| `--special-kl` | off | keep the special tokens as likely as in the base model |
| `--init-checkpoint` | | keep training the LoRA of this checkpoint |
| `--num-epochs` | 5 | |
| `--learning-rate` | 2e-4 | |
| `--lora-rank`, `--lora-alpha` | 32, 16 | |
| `--max-seq-length` | 1400 | |
| `--seed` | 42 | |

</details>

<details>
<summary>generate.py</summary>

| Option | Default | |
| --- | --- | --- |
| `--model` | | base model |
| `--checkpoint` | | fine-tuned checkpoint |
| `--exp-name` | `generations` | output folder in `results/` |
| `--temperature` | 1.0 | |
| `--max-tokens` | 768 | |
| `--test-subsample-size` | 1000 | number of test prompts, half answerable |
| `--steering-layers` | `[]` | e.g. `[17]` |
| `--steering-strength` | 0.3 | |
| `--steering-answ-type` | `both` | prompts the direction is computed from: `answerable`, `unanswerable`, `both` |
| `--split` | `test` | `train` answers all train prompts |
| `--prompts-file` | | other prompts for the same questions, e.g. the hard prompts of `rq3` |
| `--seed` | 42 | |

</details>

<details>
<summary>judge.sh</summary>

Set as environment variables: `JUDGE_MODEL` (default `z-ai/glm-5.3-flash`), `PROVIDER` (empty: OpenRouter picks one
per call, e.g. `cohere` to fix it), `TEMPERATURE` (0), `WORKERS` (20 requests at a time), `FILES_AT_ONCE` (1),
`DRY_RUN=1` only lists what is left to judge.

</details>
