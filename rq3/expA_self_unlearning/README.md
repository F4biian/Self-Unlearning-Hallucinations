# Experiment A: one round of self-training

Qwen3.5-4B answers the train prompts, labels its own sentences, and is fine-tuned on them. The models:

- `sft`: its own answers, no weights
- `weighted_b1`: own labels, unlearning and normal side weigh the same
- `weighted_b0.25`: own labels, the unlearning side weighs a quarter
- `random_b1`: like `weighted_b1`, with the labels shuffled
- `weighted_b1_kl`, `random_b1_kl`: the same two with the special-token KL

Every model answers the 980 test prompts twice, with the long-answer prompts of the training (hard) and with the
plain RAGognize prompts.

## Run

From `rq3/`:

```bash
expA_self_unlearning/run.sh
```

```bash
expA_self_unlearning/run_special_kl.sh
```

```bash
python judge.py results/gen_self_*
```

```bash
python expA_self_unlearning/plot_calibration.py
```

```bash
python expA_self_unlearning/plot.py
```

`plot.py` compares each model to the base answers cut to that model's answer length. The first time, it writes
these cut answers to `results/gen_self_base_hard_cut_<model>`. Judge them with the `judge.py` command above and run
`plot.py` again.

The figures and tables end up in `expA_self_unlearning/results/`.

<details>
<summary>The special-token KL</summary>

Unlearning alone teaches the model to stop early: `weighted_b1` ends more than half of its hard answers
mid-sentence. With `--special-kl`, every answer token also gets a KL term that keeps the special tokens (end of
turn and so on) as likely as in the base model, weighted with that token's |weight|:

$$
\mathcal{L}=\frac{1}{N}\sum_t \big[\, w_t\,\ell_t + |w_t|\,\mathrm{KL}(\bar p_t \,\|\, \bar q_t) \,\big]
$$

$\bar p_t$ and $\bar q_t$ are the next-token distributions of the base and the fine-tuned model, collapsed to one
entry per special token and one for all other tokens. The model can still change what it says, but it stops about
as often as before.

</details>

<details>
<summary>The judge</summary>

`judge.py` uses the same model, prompt and flags as `core/llm_judge.py`, but calls it differently: one fixed
provider (`--provider`, Cohere), two votes per answer and a third when they disagree, the same verdict for
identical answers, and retries when a verdict does not parse. The votes are kept next to every answer and in
`results/judge_votes_*.json`, so a rerun only rates new answers.

Options: `--judge-model`, `--provider` (`cohere`, `""` lets OpenRouter pick per call), `--workers` (16), `--dry-run` only counts the calls (it still needs
`OPENROUTER_API_KEY` to be set).

</details>

<details>
<summary>Settings</summary>

`run.sh` and `run_special_kl.sh`: `MODEL` (Qwen/Qwen3.5-4B), `SEED` (42), `SUBSAMPLE` (1000), `PYTHON`.
The data goes to `results/self_data/`, the models to `ft_results/self_*`, the answers to `results/gen_self_*`.

`data_creation.py` first searches for the answer length at which about 10% of the loss weight lies on the
unsupported side (24 sentences for Qwen3.5-4B), then labels the answers to all train prompts. Its main options:
`--knob` (`sentences`), `--max-sentences` (24), `--target-rate` (0.1), `--n-samples` (200), `--balances`,
`--knob-value` to skip the search, `--checkpoint` to label with a fine-tuned model.

</details>
