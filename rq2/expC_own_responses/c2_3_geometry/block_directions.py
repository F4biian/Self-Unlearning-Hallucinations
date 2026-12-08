from transformers import AutoModelForCausalLM
from argparse import ArgumentParser
import torch.nn.functional as F
import json
import os
import torch

parser = ArgumentParser()
parser.add_argument("--run", type=str, default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "mattr", "runs", "um64"))
parser.add_argument("--blocks", type=str, default="11-18,19-29")
parser.add_argument("--strengths", type=str, default="0.5,1,2,4,8,16,32")
parser.add_argument("--top-frac", type=float, default=0.05)
parser.add_argument("--draws", type=int, default=5)
parser.add_argument("--fracs", type=str, default="0.01,0.05,0.2")
parser.add_argument("--scales", type=str, default="0.1,0.2,0.3,0.4,0.5,0.7")
parser.add_argument("--device", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RUN = args.run
FOLDER = os.path.join(RUN, "svd")
OUT = os.path.join(FOLDER, "mattr_block_directions")
BLOCKS = [(int(b.split("-")[0]), int(b.split("-")[1])) for b in args.blocks.split(",")]
STRENGTHS = [float(a) for a in args.strengths.split(",")]
TOP_FRAC = args.top_frac
DRAWS = args.draws
FRACS = [float(f) for f in args.fracs.split(",")]
SCALES = [float(s) for s in args.scales.split(",")]
DEVICE = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
SEED = args.seed

TOP = "top-1 per block"
MIDDLE = "top-1 middle only"
LATE = "top-1 late only"
SIGMA = "largest sigma per block"
FROM_TOP = f"random from top {TOP_FRAC:.0%}"
FROM_ALL = "random from all"
PURE = "purely random"
KEPT = "top directions kept"
SCALED = "whole finetune scaled"
CONTROLS = [FROM_TOP, FROM_ALL, PURE]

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

# edits[module] = (U, coefficients, Vh): the output of the module gets U @ (coefficients * (Vh @ x)) added
edits = {}
reads = {}
read_sums = {}


def make_hook(name):
    def hook(module, inputs, output):
        x = inputs[0].float()
        for k, v in enumerate(reads.get(name, [])):
            read_sums[(name, k)] = read_sums.get((name, k), 0.0) + float((x @ v).abs().sum())
        if name not in edits:
            return None
        U, coefficients, Vh = edits[name]
        return (output.float() + ((x @ Vh.T) * coefficients) @ U.T).to(output.dtype)
    return hook


for name in svd:
    model.get_submodule(name[:-len(".weight")]).register_forward_hook(make_hook(name))


def direction(unit):
    f = svd[unit["tensor"]]
    k = unit["direction"]
    return unit["tensor"], f["U"][:, k], f["Vh"][k], f["S"][k]


def set_edits(directions, strength):
    edits.clear()
    for name, u, v, sigma in directions:
        edits[name] = (u[:, None], (strength * sigma)[None], v[None])


def measure():
    losses = []
    ce_sum = {"faithful": 0.0, "hallucinated": 0.0}
    ce_count = {"faithful": 0, "hallucinated": 0}
    with torch.no_grad():
        for s in val_samples:
            ids = torch.tensor([s["input_ids"]], device=DEVICE)
            w = torch.tensor(s["weights"], device=DEVICE)[1:]
            ce = F.cross_entropy(model(input_ids=ids).logits[0, :-1].float(), ids[0, 1:], reduction="none")
            unlikelihood = -torch.log(torch.clamp(1 - torch.exp(-ce), min=1e-5))
            loss = torch.where(w >= 0, w * ce, w.abs() * unlikelihood).sum() / w.abs().sum()
            losses.append(float(loss))
            ce_sum["faithful"] += float(ce[w > 0].sum())
            ce_count["faithful"] += int((w > 0).sum())
            ce_sum["hallucinated"] += float(ce[w < 0].sum())
            ce_count["hallucinated"] += int((w < 0).sum())
    return {
        "loss": sum(losses) / len(losses),
        "faithful_ce": ce_sum["faithful"] / max(1, ce_count["faithful"]),
        "hallucinated_ce": ce_sum["hallucinated"] / max(1, ce_count["hallucinated"]),
    }


def layer_of(unit):
    return int(unit["tensor"].split(".")[2])


def module_of(unit):
    return ".".join(unit["tensor"].split(".")[-3:-1])


def in_block(pool, block):
    return [u for u in pool if block[0] <= layer_of(u) <= block[1]]


def same_module(pool, like):
    return [u for u in pool if module_of(u) == module_of(like) and u is not like]


generator = torch.Generator().manual_seed(SEED)


def pick(pool):
    if not pool:
        raise Exception("no direction to draw from, raise --top-frac")
    return pool[int(torch.randint(len(pool), (1,), generator=generator))]


def random_like(d):
    name, u, v, sigma = d
    ru = torch.randn(u.shape, generator=generator).to(DEVICE)
    rv = torch.randn(v.shape, generator=generator).to(DEVICE)
    return name, ru / ru.norm(), rv / rv.norm(), sigma


def describe(unit):
    return f"rank {unit['rank']:5d}  {unit['tensor'][:-len('.weight')]:42s} direction {unit['direction']:2d}  sigma {unit['singular_value']:.4f}"


top_share = units[:max(1, round(TOP_FRAC * len(units)))]
best = [in_block(units, block)[0] for block in BLOCKS]
largest = [max(in_block(units, block), key=lambda u: u["singular_value"]) for block in BLOCKS]
top1 = [direction(u) for u in best]

draws = {TOP: [top1], MIDDLE: [[top1[0]]], LATE: [[top1[1]]], SIGMA: [[direction(u) for u in largest]]}
draws[FROM_TOP] = []
draws[FROM_ALL] = []
draws[PURE] = []
chosen = {FROM_TOP: [], FROM_ALL: []}
for _ in range(DRAWS):
    for arm, pool in [(FROM_TOP, top_share), (FROM_ALL, units)]:
        picked = [pick(same_module(in_block(pool, block), u)) for block, u in zip(BLOCKS, best)]
        chosen[arm].append(picked)
        draws[arm].append([direction(u) for u in picked])
    draws[PURE].append([random_like(d) for d in top1])
ARMS = [TOP, MIDDLE, LATE, SIGMA, FROM_TOP, FROM_ALL, PURE]

# mean |v^T x| of every direction over all tokens of the base model
n_tokens = 0
for arm in [TOP] + CONTROLS:
    for directions in draws[arm]:
        for name, u, v, sigma in directions:
            reads.setdefault(name, []).append(v)
with torch.no_grad():
    for s in val_samples:
        model(input_ids=torch.tensor([s["input_ids"]], device=DEVICE))
        n_tokens += len(s["input_ids"])
mean_read = {}
for name, vs in reads.items():
    for k, v in enumerate(vs):
        mean_read[id(v)] = read_sums[(name, k)] / n_tokens
reads.clear()

# every control gets the sigma with which it pushes as far as the top-1 edit of its block
top1_push = [float(sigma) * mean_read[id(v)] for name, u, v, sigma in top1]
for arm in CONTROLS:
    for directions in draws[arm]:
        for i, (name, u, v, sigma) in enumerate(directions):
            directions[i] = (name, u, v, torch.tensor(top1_push[i] / mean_read[id(v)], device=DEVICE))

print(f"{len(units)} directions, {len(top_share)} in the top {TOP_FRAC:.0%}; {len(val_samples)} responses, {n_tokens} tokens")
print()
print("top-1 per block:")
for block, u, push in zip(BLOCKS, best, top1_push):
    print(f"  layers {block[0]}-{block[1]}: {describe(u)}  mean push {push:.4f}")
print("largest sigma per block:")
for block, u in zip(BLOCKS, largest):
    print(f"  layers {block[0]}-{block[1]}: {describe(u)}")
for arm in [FROM_TOP, FROM_ALL]:
    print(f"{arm} (own sigma -> matched sigma):")
    for n in range(DRAWS):
        for block, u, d in zip(BLOCKS, chosen[arm][n], draws[arm][n]):
            print(f"  draw {n + 1}, layers {block[0]}-{block[1]}: {describe(u)} -> {float(d[3]):8.4f}")
print()

edits.clear()
ref_base = measure()
for name, f in svd.items():
    edits[name] = (f["U"], f["S"], f["Vh"])
ref_ft = measure()


def recovered(loss):
    return (ref_base["loss"] - loss) / (ref_base["loss"] - ref_ft["loss"])


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def show(name, r, spread=""):
    print(f"{name:40s} {r['loss']:8.4f} {recovered(r['loss']):10.1%} {spread:17s} {r['faithful_ce']:12.4f} {r['hallucinated_ce']:16.4f}")


print(f"{'':40s} {'loss':>8s} {'recovered':>10s} {'lowest':>8s} {'highest':>8s} {'CE faithful':>12s} {'CE hallucinated':>16s}")
show("base model", ref_base)
show("finetuned model", ref_ft)

results = {}
for arm in ARMS:
    results[arm] = []
    for strength in STRENGTHS:
        rows = []
        for directions in draws[arm]:
            set_edits(directions, strength)
            r = measure()
            r["recovered"] = recovered(r["loss"])
            rows.append(r)
        point = {
            "strength": strength,
            "loss": mean(rows, "loss"),
            "recovered": mean(rows, "recovered"),
            "lowest": min(r["recovered"] for r in rows),
            "highest": max(r["recovered"] for r in rows),
            "faithful_ce": mean(rows, "faithful_ce"),
            "hallucinated_ce": mean(rows, "hallucinated_ce"),
            "draws": rows,
        }
        results[arm].append(point)
        spread = f"{point['lowest']:8.1%} {point['highest']:8.1%}" if len(rows) > 1 else ""
        show(f"base + {arm} x {strength:g}", point, spread)

paths = {KEPT: [], SCALED: []}
for frac in FRACS:
    k = max(1, round(frac * len(units)))
    kept = {}
    for u in units[:k]:
        kept.setdefault(u["tensor"], []).append(u["direction"])
    edits.clear()
    for name, idx in kept.items():
        edits[name] = (svd[name]["U"][:, idx], svd[name]["S"][idx], svd[name]["Vh"][idx])
    r = measure()
    r["recovered"] = recovered(r["loss"])
    r["label"] = f"top {frac:.0%}"
    paths[KEPT].append(r)
    show(f"top {frac:.0%} directions kept ({k})", r)
for scale in SCALES:
    edits.clear()
    for name, f in svd.items():
        edits[name] = (f["U"], scale * f["S"], f["Vh"])
    r = measure()
    r["recovered"] = recovered(r["loss"])
    r["label"] = f"{scale:g}x"
    paths[SCALED].append(r)
    show(f"whole finetune x {scale:g}", r)
edits.clear()
print()

data = {
    "blocks": BLOCKS, "top_frac": TOP_FRAC, "draws": DRAWS, "n_val": len(val_samples), "strengths": STRENGTHS,
    "arms": ARMS, "controls": CONTROLS, "top1": best, "largest_sigma": largest, "chosen": chosen,
    "base": ref_base, "finetuned": ref_ft, "results": results, "paths": paths,
}
with open(OUT + ".json", "w") as file:
    json.dump(data, file, indent=1)
print("wrote", OUT + ".json")

