#!/usr/bin/env bash
# Experiment B1: post-hoc AUROC of the same read-out probe on the base model and on every fine-tuned model.
# Runs one after the other; finished models are skipped.
cd "$(dirname "$0")/.."

SLUG=${SLUG:-Qwen__Qwen2.5-1.5B-Instruct}
PYTHON=${PYTHON:-python}

run() {
  $PYTHON expB_joint_finetuning/posthoc.py --target "$1"
}

run results/generations/$SLUG

run ft_results/none_all_u1/$SLUG
run ft_results/none_all_u0/$SLUG
run ft_results/none_all_um4/$SLUG
run ft_results/none_all_um64/$SLUG

run ft_results/linear_all_u1/$SLUG
run ft_results/linear_all_u0/$SLUG
run ft_results/linear_all_um4/$SLUG
run ft_results/linear_all_um64/$SLUG

run ft_results/mlp_all_u1/$SLUG
run ft_results/mlp_all_u0/$SLUG
run ft_results/mlp_all_um4/$SLUG
run ft_results/mlp_all_um64/$SLUG

run ft_results/mass_mean_all_u1/$SLUG
run ft_results/mass_mean_all_u0/$SLUG
run ft_results/mass_mean_all_um4/$SLUG
run ft_results/mass_mean_all_um64/$SLUG

run ft_results/mass_mean_whiten_all_u1/$SLUG
run ft_results/mass_mean_whiten_all_u0/$SLUG
run ft_results/mass_mean_whiten_all_um4/$SLUG
run ft_results/mass_mean_whiten_all_um64/$SLUG
