# Experiment C: a second round

The round-1 model with own labels and the special-token KL (`weighted_b1_kl` of Experiment A) starts over: it
answers the hard train prompts again, labels its own sentences, and its LoRA is trained further, again with the
KL. Once with its own labels (`self_loop_weighted_b1_kl`) and once with them shuffled (`self_loop_random_b1_kl`).
The KL still refers to the original base model. Both models answer the 980 test prompts, hard and plain.

## Run

From `rq3/`, after `expA_self_unlearning/run_special_kl.sh`:

```bash
expC_self_loop/run.sh
```

```bash
python judge.py results/gen_self_loop_*
```

```bash
python expC_self_loop/plot.py
```

As in Experiment A, `plot.py` first writes the base answers cut to each model's answer length. Judge them and plot
again:

```bash
python judge.py results/gen_self_base_hard_cut_loop_*
```

```bash
python expC_self_loop/plot.py
```

Four plain answers of the round-2 model with own labels are long runs of commas that the judge cannot rate, so
`plot.py` leaves their prompts out for all models. Running `judge.py` again asks the judge about them once more.

The benchmarks of the round-2 model are part of Experiment B (`loop_own_labels_kl`).

The figures and tables end up in `expC_self_loop/results/`.

<details>
<summary>Settings</summary>

`run.sh`: `MODEL` (Qwen/Qwen3.5-4B), `SEED` (42), `SUBSAMPLE` (1000), `PYTHON`. The round-2 data goes to
`results/loop_kl_data/`, the models to `ft_results/self_loop_*`.

</details>
