from mask_learning_finetuning.masks.checkpoint import layout_from_blob
from mask_learning_finetuning.masks.svd import from_blob
from safetensors.torch import load_file, save_file
from collections import Counter
from argparse import ArgumentParser
import json
import os
import shutil
import torch

# Runs in the MAttr environment. Turns the fitted scores into normal auto-chasm checkpoints that
# keep only the top-k singular directions of the LoRA (and, as the control, k random ones), so
# generate.py --checkpoint and the judge can be used as always.
#
# A kept direction i of a module is sigma_i * u_i * v_i^T. A LoRA computes scaling * B @ A, so
# writing A[i] = v_i and B[:, i] = u_i * sigma_i / scaling reproduces exactly the kept directions.

parser = ArgumentParser()
# the --out folder of export.py
parser.add_argument("--run", type=str, required=True)
# the same --cell as for export.py
parser.add_argument("--cell", type=str, required=True)
parser.add_argument("--unit", type=str, default="svd")
parser.add_argument("--fracs", type=str, default="0.01,0.02,0.05,0.1,0.2,0.5,1.0")
parser.add_argument("--random-seed", type=int, default=0)

args = parser.parse_args()

RUN = args.run
CELL = args.cell
UNIT = args.unit
FRACS = [float(f) for f in args.fracs.split(",")]
RANDOM_SEED = args.random_seed

if UNIT != "svd":
    raise Exception("readout only supports --unit svd")

blob = torch.load(os.path.join(RUN, UNIT, "final.pt"), map_location="cpu", weights_only=False)
layout = layout_from_blob(blob)
scores = blob["scores"].float()
factors = from_blob(blob["svd"])

missing = [n for n in layout.names if n not in factors]
if missing:
    raise Exception(f"{len(missing)} scored tensors are no svd tensors, e.g. {missing[:3]}")

checkpoint = os.path.join(CELL, "model", "final")
adapters = load_file(os.path.join(checkpoint, "adapters.safetensors"))
with open(os.path.join(checkpoint, "manifest.json")) as file:
    lora = json.load(file)["lora"]
SCALING = lora["alpha"] / lora["rank"]


def adapter_key(module, part):
    keys = [k for k in adapters if k.endswith(f".{module}.{part}.default.weight") or k.endswith(f".{module}.{part}.weight")]
    if len(keys) != 1:
        raise Exception(f"expected one adapter key for {module} {part}, found {keys}")
    return keys[0]


def adapters_for(keep):
    new = dict(adapters)
    for i, name in enumerate(layout.names):
        f = factors[name]
        m = keep[layout.slice_for(i)].float()
        module = name[:-len(".weight")]
        a_key = adapter_key(module, "lora_A")
        b_key = adapter_key(module, "lora_B")

        A = torch.zeros(adapters[a_key].shape)
        B = torch.zeros(adapters[b_key].shape)
        A[:f.rank] = f.Vh.float()
        B[:, :f.rank] = f.U.float() * (m * f.S.float()) / SCALING

        new[a_key] = A.to(adapters[a_key].dtype)
        new[b_key] = B.to(adapters[b_key].dtype)
    return new


def save_checkpoint(name, keep):
    folder = os.path.join(RUN, UNIT, "checkpoints", name)
    shutil.copytree(checkpoint, folder, dirs_exist_ok=True)
    save_file(adapters_for(keep), os.path.join(folder, "adapters.safetensors"))
    return folder


# Check: keeping every direction must give back the original LoRA update
everything = adapters_for(torch.ones(layout.total, dtype=torch.bool))
worst = 0.0
for name in layout.names:
    module = name[:-len(".weight")]
    a_key = adapter_key(module, "lora_A")
    b_key = adapter_key(module, "lora_B")
    original = adapters[b_key].float() @ adapters[a_key].float()
    rebuilt = everything[b_key].float() @ everything[a_key].float()
    worst = max(worst, float((rebuilt - original).norm() / original.norm().clamp(min=1e-12)))
print(f"check: all directions kept reproduce the LoRA update up to a relative error of {worst:.2e}")

# The ranking, one row per direction
order = torch.argsort(scores, descending=True)
tensor_of = {}
for i, name in enumerate(layout.names):
    for j in range(layout.counts[i]):
        tensor_of[layout.offsets[i] + j] = (name, j, float(factors[name].S[j]))

units = []
for rank, u in enumerate(order.tolist()):
    name, j, sigma = tensor_of[u]
    units.append({"rank": rank, "tensor": name, "direction": j, "score": float(scores[u]), "singular_value": sigma})

with open(os.path.join(RUN, UNIT, "units.json"), "w") as file:
    json.dump(units, file, indent=1)

print(f"\ntop 20 of {layout.total} directions:")
for u in units[:20]:
    print(f"  {u['rank']:4d}  {u['tensor']:45s} direction {u['direction']:2d}  score {u['score']:7.3f}  sigma {u['singular_value']:.4f}")

top = units[:max(1, round(0.05 * layout.total))]
print("\nwhere the top 5% sit:")
print("  layers: ", sorted(Counter(int(u["tensor"].split(".")[2]) for u in top).items()))
print("  modules:", Counter(u["tensor"].split(".")[-2] for u in top).most_common())

# The checkpoints for generation: top-k and random-k at every fraction
generator = torch.Generator().manual_seed(RANDOM_SEED)
random_order = torch.randperm(layout.total, generator=generator)

print()
for frac in FRACS:
    k = max(1, round(frac * layout.total))
    keep_top = torch.zeros(layout.total, dtype=torch.bool)
    keep_top[order[:k]] = True
    keep_random = torch.zeros(layout.total, dtype=torch.bool)
    keep_random[random_order[:k]] = True
    print(f"frac {frac:5.3f} ({k:5d} directions) ->", save_checkpoint(f"top_{frac}", keep_top))
    if frac < 1.0:
        print(f"{'':25s} ->", save_checkpoint(f"random_{frac}", keep_random))
