from transformers import AutoModelForCausalLM
from argparse import ArgumentParser
import torch.nn.functional as F
import json
import math
import os
import torch

parser = ArgumentParser()
parser.add_argument("--run", type=str, default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "mattr", "runs", "um64"))
parser.add_argument("--points", type=int, default=60)
parser.add_argument("--random-draws", type=int, default=3)
parser.add_argument("--device", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RUN = args.run
FOLDER = os.path.join(RUN, "svd")
OUT = os.path.join(FOLDER, "mattr_edits_kept")
DEVICE = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

with open(os.path.join(FOLDER, "units.json")) as file:
    units = json.load(file)
with open(os.path.join(RUN, "check.json")) as file:
    MODEL = json.load(file)["model"]
with open(os.path.join(RUN, "val.jsonl")) as file:
    val_samples = [json.loads(line) for line in file]
svd = torch.load(os.path.join(FOLDER, "final.pt"), map_location="cpu", weights_only=False)["svd"]
svd = {name: {k: v.float().to(DEVICE) for k, v in f.items()} for name, f in svd.items()}

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE).eval()
model.requires_grad_(False)

# edits[module] = (U, sigma, Vh): the output of the module gets U @ (sigma * (Vh @ x)) added
edits = {}


def make_hook(name):
    def hook(module, inputs, output):
        if name not in edits:
            return None
        U, sigma, Vh = edits[name]
        x = inputs[0].float()
        return (output.float() + ((x @ Vh.T) * sigma) @ U.T).to(output.dtype)
    return hook


for name in svd:
    model.get_submodule(name[:-len(".weight")]).register_forward_hook(make_hook(name))


def keep(kept_units):
    by_module = {}
    for u in kept_units:
        by_module.setdefault(u["tensor"], []).append(u["direction"])
    edits.clear()
    for name, idx in by_module.items():
        edits[name] = (svd[name]["U"][:, idx], svd[name]["S"][idx], svd[name]["Vh"][idx])


def loss():
    losses = []
    with torch.no_grad():
        for s in val_samples:
            ids = torch.tensor([s["input_ids"]], device=DEVICE)
            w = torch.tensor(s["weights"], device=DEVICE)[1:]
            ce = F.cross_entropy(model(input_ids=ids).logits[0, :-1].float(), ids[0, 1:], reduction="none")
            unlikelihood = -torch.log(torch.clamp(1 - torch.exp(-ce), min=1e-5))
            losses.append(float(torch.where(w >= 0, w * ce, w.abs() * unlikelihood).sum() / w.abs().sum()))
    return sum(losses) / len(losses)


total = len(units)
ks = sorted({round(total ** (i / (args.points - 1))) for i in range(args.points)})

keep([])
loss_base = loss()
keep(units)
loss_ft = loss()


def recovered(value):
    return (loss_base - value) / (loss_base - loss_ft)


generator = torch.Generator().manual_seed(args.seed)
orders = [torch.randperm(total, generator=generator).tolist() for _ in range(args.random_draws)]

print(f"{total} edits, {len(val_samples)} responses; loss base {loss_base:.4f}, fine-tuned {loss_ft:.4f}")
print()
print(f"{'kept':>6s} {'share':>8s} {'loss':>8s} {'recovered':>10s} {'random':>8s} {'lowest':>8s} {'highest':>8s}")

top = []
random = []
for k in ks:
    keep(units[:k])
    value = loss()
    top.append({"k": k, "loss": value, "recovered": recovered(value)})
    line = f"{k:6d} {k / total:8.2%} {value:8.4f} {recovered(value):10.1%}"

    if orders:
        draws = []
        for order in orders:
            keep([units[i] for i in order[:k]])
            draws.append(recovered(loss()))
        random.append({"k": k, "recovered": sum(draws) / len(draws), "lowest": min(draws), "highest": max(draws)})
        line += f" {random[-1]['recovered']:8.1%} {min(draws):8.1%} {max(draws):8.1%}"
    print(line, flush=True)
edits.clear()
print()

data = {"total": total, "n_val": len(val_samples), "loss_base": loss_base, "loss_finetuned": loss_ft, "top": top, "random": random}
with open(OUT + ".json", "w") as file:
    json.dump(data, file, indent=1)
print("wrote", OUT + ".json")
