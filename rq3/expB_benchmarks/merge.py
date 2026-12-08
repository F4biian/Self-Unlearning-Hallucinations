import glob
import json
import os
import shutil
from argparse import ArgumentParser
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file

# Turns an auto-chasm checkpoint into a plain Hugging Face model folder for vLLM: the base model's
# files, with every LoRA update merged into its weight (W + alpha / rank * B @ A).

parser = ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
args = parser.parse_args()

with open(os.path.join(args.checkpoint, "manifest.json")) as file:
    manifest = json.load(file)
lora = manifest["lora"]
if lora.get("method", "lora") != "lora":
    raise Exception(f"only plain LoRA can be merged here, not {lora.get('method')}")
scaling = lora["alpha"] / lora["rank"]

adapters = load_file(os.path.join(args.checkpoint, "adapters.safetensors"))
deltas = {}
for key in adapters:
    if ".lora_A." not in key:
        continue
    module = key.split(".lora_A.")[0]
    a = adapters[key].float()
    b = adapters[key.replace(".lora_A.", ".lora_B.")].float()
    deltas[module[module.index("layers."):] + ".weight"] = scaling * b @ a


def target(name):
    if "mtp" in name or "visual" in name or "vision" in name:
        return None
    hits = [suffix for suffix in deltas if name.endswith("." + suffix)]
    return hits[0] if hits else None


source = snapshot_download(manifest["base_model"])
os.makedirs(args.out, exist_ok=True)
used = {}
for path in sorted(glob.glob(os.path.join(source, "*.safetensors"))):
    tensors = load_file(path)
    for name, weight in tensors.items():
        suffix = target(name)
        if suffix is None:
            continue
        if weight.shape != deltas[suffix].shape:
            raise Exception(f"{name}: weight {tuple(weight.shape)}, LoRA update {tuple(deltas[suffix].shape)}")
        tensors[name] = (weight.float() + deltas[suffix]).to(weight.dtype)
        used.setdefault(suffix, []).append(name)
    save_file(tensors, os.path.join(args.out, os.path.basename(path)), metadata={"format": "pt"})

missing = [s for s in deltas if s not in used]
twice = {s: n for s, n in used.items() if len(n) > 1}
if missing or twice:
    shutil.rmtree(args.out)
    raise Exception(f"{len(missing)} LoRA updates found no weight (e.g. {missing[:3]}), {len(twice)} matched several (e.g. {list(twice.items())[:2]})")
# config.json last: run.sh treats a folder with config.json as finished
for path in glob.glob(os.path.join(source, "*")):
    if not path.endswith(".safetensors"):
        shutil.copy(path, args.out)
print(f"merged {len(used)} LoRA updates (scaling {scaling:g}) into {manifest['base_model']}, wrote {args.out}")
