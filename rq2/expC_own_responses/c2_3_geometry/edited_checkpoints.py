from mask_learning_finetuning.masks.checkpoint import layout_from_blob
from mask_learning_finetuning.masks.svd import from_blob
from safetensors.torch import load_file, save_file
from argparse import ArgumentParser
import json
import os
import shutil
import torch

# Runs in the MAttr environment. Writes normal auto-chasm checkpoints for two kinds of edited
# models, so that generate.py --checkpoint and the judge can be used as always:
#
#   scaled_<s>     the whole fine-tune, every direction multiplied by s       (--scales)
#   top1_x<a>      the base model plus only TWO directions of the finetune, the one MAttr ranks
#                  highest in each block, each multiplied by a                (--strengths)
#
# As in readout.py: a direction i of a module is sigma_i * u_i * v_i^T, and a LoRA computes
# scaling * B @ A, so A[i] = v_i and B[:, i] = u_i * factor_i * sigma_i / scaling gives exactly
# the directions with their factors (factor 0 = back to the base model).
#
#   $MATTR expC_own_responses/c2_3_geometry/edited_checkpoints.py --run $RUN --cell ft_results/llama2_none_own_um64/meta-llama__Llama-2-7b-chat-hf

parser = ArgumentParser()
# the --out folder of export.py
parser.add_argument("--run", type=str, required=True)
# the same --cell as for export.py
parser.add_argument("--cell", type=str, required=True)
parser.add_argument("--scales", type=str, default="0.4")
parser.add_argument("--strengths", type=str, default="4")
parser.add_argument("--blocks", type=str, default="11-18,19-29")

args = parser.parse_args()

RUN = args.run
CELL = args.cell
SCALES = [float(s) for s in args.scales.split(",") if s]
STRENGTHS = [float(s) for s in args.strengths.split(",") if s]
BLOCKS = [(int(b.split("-")[0]), int(b.split("-")[1])) for b in args.blocks.split(",")]

blob = torch.load(os.path.join(RUN, "svd", "final.pt"), map_location="cpu", weights_only=False)
layout = layout_from_blob(blob)
factors = from_blob(blob["svd"])
with open(os.path.join(RUN, "svd", "units.json")) as file:
    # every direction of the finetune, best first
    units = json.load(file)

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


def adapters_for(factor):
    """The LoRA in which direction i keeps factor[i] times its update."""
    new = dict(adapters)
    for i, name in enumerate(layout.names):
        f = factors[name]
        m = factor[layout.slice_for(i)].float()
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


def save_checkpoint(name, factor):
    folder = os.path.join(RUN, "svd", "checkpoints", name)
    shutil.copytree(checkpoint, folder, dirs_exist_ok=True)
    new = adapters_for(factor)
    save_file(new, os.path.join(folder, "adapters.safetensors"))

    # Check: the update that was written against the update that was asked for
    worst, total = 0.0, 0.0
    for i, name_i in enumerate(layout.names):
        f = factors[name_i]
        module = name_i[:-len(".weight")]
        written = SCALING * new[adapter_key(module, "lora_B")].float() @ new[adapter_key(module, "lora_A")].float()
        wanted = (f.U.float() * (factor[layout.slice_for(i)].float() * f.S.float())) @ f.Vh.float()
        worst = max(worst, float((written - wanted).norm()))
        total = max(total, float(wanted.norm()))
    print(f"{name:14s} -> {folder}   (largest error {worst:.2e}, largest update {total:.2e})")


# Check: factor 1 everywhere must give back the original LoRA update
everything = adapters_for(torch.ones(layout.total))
worst = 0.0
for name in layout.names:
    module = name[:-len(".weight")]
    original = adapters[adapter_key(module, "lora_B")].float() @ adapters[adapter_key(module, "lora_A")].float()
    rebuilt = everything[adapter_key(module, "lora_B")].float() @ everything[adapter_key(module, "lora_A")].float()
    worst = max(worst, float((rebuilt - original).norm() / original.norm().clamp(min=1e-12)))
print(f"check: all directions with factor 1 reproduce the LoRA update up to a relative error of {worst:.2e}\n")

for scale in SCALES:
    save_checkpoint(f"scaled_{scale:g}", torch.full((layout.total,), scale))

# The top-1 direction of every block: the same two as in block_directions.py
position = {name: i for i, name in enumerate(layout.names)}
best = [next(u for u in units if lo <= int(u["tensor"].split(".")[2]) <= hi) for lo, hi in BLOCKS]
print()
for (lo, hi), u in zip(BLOCKS, best):
    print(f"top-1 of layers {lo}-{hi}: rank {u['rank']}  {u['tensor'][:-len('.weight')]}  direction {u['direction']}  sigma {u['singular_value']:.4f}")
for strength in STRENGTHS:
    factor = torch.zeros(layout.total)
    for u in best:
        factor[layout.offsets[position[u["tensor"]]] + u["direction"]] = strength
    save_checkpoint(f"top1_x{strength:g}", factor)
