from transformers import AutoModelForCausalLM
from argparse import ArgumentParser
import json
import math
import os
import torch

# Pairwise |cos| of the residual-stream write vectors of the top MAttr directions,
# separately for down_proj (writes u) and v_proj (writes W_o u). SVD signs are arbitrary, so only |cos| counts.

parser = ArgumentParser()
parser.add_argument("--run", type=str, default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "mattr", "runs", "um64"))
parser.add_argument("--frac", type=float, default=0.01)
args = parser.parse_args()

RUN = args.run
FOLDER = os.path.join(RUN, "svd")
OUT = os.path.join(FOLDER, "geometry.json")
FRAC = args.frac

with open(os.path.join(FOLDER, "units.json")) as file:
    units = json.load(file)
with open(os.path.join(RUN, "check.json")) as file:
    MODEL = json.load(file)["model"]
svd = torch.load(os.path.join(FOLDER, "final.pt"), map_location="cpu", weights_only=False)["svd"]

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
weights = dict(model.named_parameters())
N_HEADS = model.config.num_attention_heads
N_KV_HEADS = getattr(model.config, "num_key_value_heads", N_HEADS)
HIDDEN = model.config.hidden_size


def write_vector(unit):
    name = unit["tensor"]
    layer = int(name.split(".")[2])
    module = name.split(".")[-2]
    u = svd[name]["U"][:, unit["direction"]].float()
    if module == "down_proj":
        return u
    # every value head is shared by N_HEADS / N_KV_HEADS query heads
    heads = u.view(N_KV_HEADS, -1).repeat_interleave(N_HEADS // N_KV_HEADS, dim=0).reshape(-1)
    return weights[f"model.layers.{layer}.self_attn.o_proj.weight"].float() @ heads


top = units[:max(1, round(FRAC * len(units)))]
data = {"frac": FRAC, "n_top": len(top), "chance": math.sqrt(2 / (math.pi * HIDDEN))}
for module in ["down_proj", "v_proj"]:
    members = sorted([u for u in top if u["tensor"].split(".")[-2] == module], key=lambda u: (int(u["tensor"].split(".")[2]), u["direction"]))
    vectors = torch.stack([write_vector(u) for u in members])
    vectors = vectors / vectors.norm(dim=1, keepdim=True)
    data[module] = {
        "layers": [int(u["tensor"].split(".")[2]) for u in members],
        "directions": [u["direction"] for u in members],
        "matrix": (vectors @ vectors.T).abs().tolist(),
    }
    print(f"{module}: {len(members)} of the top {len(top)} directions")
others = [u["tensor"].split(".")[-2] for u in top if u["tensor"].split(".")[-2] not in ("down_proj", "v_proj")]
print(f"not shown (no residual-stream write or another module): {len(others)} {sorted(set(others))}")

with open(OUT, "w") as file:
    json.dump(data, file, indent=1)
print("wrote", OUT)
