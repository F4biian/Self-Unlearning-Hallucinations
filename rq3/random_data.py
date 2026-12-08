import json
import os
from argparse import ArgumentParser
import numpy as np
from selflabel import balanced_weights

RQ3 = os.path.dirname(os.path.realpath(__file__))

# The random control: the model's own verdicts p of all train sentences are shuffled across all
# sentences, then weighted and balanced exactly like data_weighted_b1.json.

parser = ArgumentParser()
parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-4B")
parser.add_argument("--balance", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--exp-name", type=str, default="self_data")
args = parser.parse_args()

folder = os.path.join(RQ3, "results", args.exp_name, args.model.replace("/", "__"))
with open(os.path.join(folder, f"data_weighted_b{args.balance:g}.json")) as file:
    data = json.load(file)

spans = [span for sample in data for span in sample["spans"]]
p = np.array([span["p"] for span in spans])
chars = np.array([span["end"] - span["start"] for span in spans])
shuffled = np.random.default_rng(args.seed).permutation(p)
weights = balanced_weights(shuffled, chars, args.balance)
for span, q, w in zip(spans, shuffled, weights):
    span["p"] = float(q)
    span["weight"] = float(w)

out = os.path.join(folder, f"data_random_b{args.balance:g}.json")
with open(out, "w") as file:
    json.dump(data, file, indent=1, ensure_ascii=False)
print(f"{len(spans)} sentences, {int((shuffled > 0.5).sum())} unlearned; wrote {out}")
