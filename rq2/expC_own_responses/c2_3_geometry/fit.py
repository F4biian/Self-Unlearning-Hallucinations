from mask_learning_finetuning.config.loader import config_from_dict
from mask_learning_finetuning.train.loop import load_model
from mask_learning_finetuning.train import params
from mask_learning_finetuning.masks.compose import compose_params
from torch.func import functional_call
from argparse import ArgumentParser
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import torch.nn.functional as F
import json
import os
import random
import time
import torch

# Runs in the MAttr environment (matryoshka-attribution-parameters). Fits MAttr scores over the
# frozen delta of the exported LoRA, with our own training loss, and saves them to <run>/<unit>/final.pt

parser = ArgumentParser()
# the --out folder of export.py
parser.add_argument("--run", type=str, required=True)
parser.add_argument("--unit", type=str, default="svd")
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--score-lr", type=float, default=0.005)
parser.add_argument("--dtype", type=str, default="bfloat16")
parser.add_argument("--device", type=str, default=None)
parser.add_argument("--grad-checkpointing", action="store_true")
parser.add_argument("--check-only", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--log-every", type=int, default=20)
parser.add_argument("--val-every", type=int, default=200)
parser.add_argument("--val-fracs", type=str, default="0.01,0.05,0.2")
# the first N of val.jsonl, only to watch the fit
parser.add_argument("--n-val", type=int, default=100)

args = parser.parse_args()

RUN = args.run
UNIT = args.unit
STEPS = args.steps
SCORE_LR = args.score_lr
DTYPE = args.dtype
DEVICE = args.device
GRAD_CHECKPOINTING = args.grad_checkpointing
CHECK_ONLY = args.check_only
SEED = args.seed
LOG_EVERY = args.log_every
VAL_EVERY = args.val_every
VAL_FRACS = [float(f) for f in args.val_fracs.split(",")]

OUT = os.path.join(RUN, UNIT)
os.makedirs(OUT, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

with open(os.path.join(RUN, "check.json")) as file:
    check = json.load(file)

# A LoRA update has at most rank r. Without this cap, rounding noise from merging the adapter
# would show up as thousands of extra (meaningless) singular directions.
with open(os.path.join(RUN, "adapter", "adapter_config.json")) as file:
    LORA_RANK = json.load(file)["r"]



def read_jsonl(name):
    with open(os.path.join(RUN, name)) as file:
        return [json.loads(line) for line in file]


samples = read_jsonl("data.jsonl")
# from export.py, the cell's validation split
val_samples = read_jsonl("val.jsonl")[:args.n_val]

# The hyperparameters of their tuned post-hoc configs (e.g. configs/fr2de/posthoc/olmo3_7b_best.yaml)
cfg = config_from_dict({
    "name": "mattr_" + UNIT,
    "model": check["model"],
    "output": OUT,
    "device": DEVICE,
    # only recorded, the data is read above
    "data": {"train": os.path.join(RUN, "data.jsonl")},
    "train": {
        "dtype": DTYPE,
        "grad_checkpointing": GRAD_CHECKPOINTING,
        # their checkpointing only works in train() mode, Llama has no dropout anyway
        "dropout": GRAD_CHECKPOINTING,
        "seed": SEED,
    },
    "mask": {
        "finetuned": os.path.join(RUN, "adapter"),
        "unit": UNIT,
        "scores": "learned",
        "variant": "topk",
        "k_schedule": "log",
        "mode": "cause",
        "score_lr": SCORE_LR,
        "score_optimizer": "adam",
        "score_eps": 1e-8,
        "exclude_params": "embed_tokens|lm_head|norm",
        "delta_dtype": DTYPE,
        "svd_rank": LORA_RANK,
        # also stores the svd factors, readout.py needs them
        "save_delta": True,
    },
    "eval": {"every": 0},
})


# Our training loss instead of their plain cross-entropy: auto-chasm's weighted LM loss
# (weight >= 0: w * CE, weight < 0: |w| * -log(1 - p)). Returns the SUM over tokens,
# the caller divides by sum(|w|) like auto-chasm does.
def weighted_loss(out, batch):
    logits = out.logits[:, :-1]
    targets = batch["input_ids"][:, 1:]
    weights = batch["weights"][:, 1:]
    sel = weights != 0
    ce = F.cross_entropy(logits[sel].float(), targets[sel], reduction="none")
    w = weights[sel]
    p = torch.exp(-ce)
    ul = -torch.log(torch.clamp(1 - p, min=1e-5))
    return torch.where(w >= 0, w * ce, w.abs() * ul).sum()


# MAttr's masked forward (MaskedDelta.loss) calls params.token_weighted_ce for the loss
params.token_weighted_ce = weighted_loss

model, tokenizer = load_model(cfg)
P = params.build(model, cfg)


def to_batch(s):
    ids = torch.tensor([s["input_ids"]], device=cfg.device)
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": ids,
        "weights": torch.tensor([s["weights"]], device=cfg.device),
    }


# Mean loss over some samples, with a fixed mask (1 = keep the unit's update, 0 = back to base)
def loss_with_mask(mask, some_samples):
    losses = []
    with torch.no_grad():
        theta = compose_params(P.base, P.deltas, mask, P.layout, aliases=P.aliases,
                               out_dtype=P.compose_dtype, svd=P.svd)
        for s in some_samples:
            batch = to_batch(s)
            out = functional_call(P.model, {**theta, **P.buffers}, args=(batch["input_ids"],),
                                  kwargs={"attention_mask": batch["attention_mask"]})
            losses.append(float(weighted_loss(out, batch) / batch["weights"][:, 1:].abs().sum()))
    return sum(losses) / len(losses)


def keep(units):
    mask = torch.zeros(P.layout.total, device=cfg.device)
    mask[units] = 1.0
    return mask


def n_kept(frac):
    return max(1, round(frac * P.layout.total))


# Check: all units kept must be the finetuned model, no unit kept must be the base model.
# "position" is where the all-kept model sits between base (0) and finetuned (1).
print(f"\n{P.layout.total} units ({UNIT})")
print(f"{'sample':>6s} {'finetuned':>10s} {'all kept':>10s} {'base':>10s} {'none kept':>10s} {'position':>9s}")
for c in check["samples"]:
    s = samples[c["index"]]
    all_kept = loss_with_mask(torch.ones(P.layout.total, device=cfg.device), [s])
    none_kept = loss_with_mask(torch.zeros(P.layout.total, device=cfg.device), [s])
    position = (all_kept - c["base"]) / (c["finetuned"] - c["base"])
    print(f"{c['index']:6d} {c['finetuned']:10.4f} {all_kept:10.4f} {c['base']:10.4f} {none_kept:10.4f} {position:9.3f}")
print("(check.json was computed in", check["dtype"], "- this run composes in", DTYPE + ")\n")

if CHECK_ONLY:
    exit()

# Validation: the loss on held-out samples when only the top-k units (by the current scores)
# keep their update. Fixed references: everything kept (finetuned), nothing kept (base), and
# k random units per fraction -- a good ranking beats random at the same k.
print(f"validation on {len(val_samples)} samples ...")
random_units = torch.randperm(P.layout.total, generator=torch.Generator().manual_seed(SEED))
val_ref = {
    "finetuned": loss_with_mask(torch.ones(P.layout.total, device=cfg.device), val_samples),
    "base": loss_with_mask(torch.zeros(P.layout.total, device=cfg.device), val_samples),
    "random": {f: loss_with_mask(keep(random_units[:n_kept(f)]), val_samples) for f in VAL_FRACS},
}
print(f"val loss finetuned {val_ref['finetuned']:.4f}, base {val_ref['base']:.4f}, "
      + ", ".join(f"random {f:g} {v:.4f}" for f, v in val_ref["random"].items()))


def validate(step):
    order = torch.argsort(P.scores.detach(), descending=True)
    top = {f: loss_with_mask(keep(order[:n_kept(f)]), val_samples) for f in VAL_FRACS}
    print(f"step {step:5d}  val loss " + ", ".join(f"top {f:g} {v:.4f}" for f, v in top.items()))
    return {"step": step, "top": top}


train_log = []
val_log = []
t0 = time.time()
order = []
for step in range(STEPS):
    if not order:
        order = list(range(len(samples)))
        random.shuffle(order)
    batch = to_batch(samples[order.pop()])

    # draws this step's k
    P.new_step()
    P.zero_grad()
    loss = P.loss(batch) / batch["weights"][:, 1:].abs().sum()
    loss.backward()
    # the lr argument is for the delta, which is frozen here
    P.step(0.0)

    train_log.append({"step": step, "loss": loss.item(), **P.extra_log()})
    if step % LOG_EVERY == 0 or step == STEPS - 1:
        memory = f"  {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if torch.cuda.is_available() else ""
        print(f"step {step:5d}/{STEPS}  loss {loss.item():.4f}  k {P._k:.0f}  {time.time() - t0:.0f}s{memory}")
    if (step + 1) % VAL_EVERY == 0 or step == STEPS - 1:
        val_log.append(validate(step + 1))

P.save(os.path.join(OUT, "final.pt"), tokenizer, train_log=train_log, final=True)
print("saved scores to", os.path.join(OUT, "final.pt"))

with open(os.path.join(OUT, "val_log.json"), "w") as file:
    json.dump({"reference": val_ref, "log": val_log}, file, indent=4)


# The plot: a) training loss, b) validation loss of the top-k units over the fit
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 11,
    "figure.dpi": 150,
})
COLOURS = [plt.cm.Greens(0.45 + 0.5 * i / max(1, len(VAL_FRACS) - 1)) for i in range(len(VAL_FRACS))]
SHARED = "0.35"
SMOOTH = 50

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))

# Every step draws its own k, so the raw training loss jumps between base-like and
# finetuned-like values; the moving average is what shows the trend
steps = [r["step"] for r in train_log]
losses = [r["loss"] for r in train_log]
smooth = [sum(losses[max(0, i - SMOOTH + 1):i + 1]) / len(losses[max(0, i - SMOOTH + 1):i + 1])
          for i in range(len(losses))]
axs[0].plot(steps, losses, color=SHARED, lw=0.5, alpha=0.3)
axs[0].plot(steps, smooth, color="tab:green", lw=1.5)
axs[0].set_title(f"a) Training loss (moving average over {SMOOTH} steps)")
axs[0].set_ylabel("Loss")

val_steps = [r["step"] for r in val_log]
for f, colour in zip(VAL_FRACS, COLOURS):
    axs[1].plot(val_steps, [r["top"][f] for r in val_log], color=colour, lw=1.5, marker="o", ms=3,
                label=f"top {f:.0%}")
    axs[1].axhline(val_ref["random"][f], color=colour, ls="--", lw=1.0, label=f"random {f:.0%}")
axs[1].axhline(val_ref["finetuned"], color=SHARED, ls=":", lw=1.0)
axs[1].axhline(val_ref["base"], color=SHARED, ls=":", lw=1.0)
axs[1].text(0.98, val_ref["finetuned"], "finetuned", transform=axs[1].get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color=SHARED)
axs[1].text(0.98, val_ref["base"], "base", transform=axs[1].get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color=SHARED)
axs[1].set_title("b) Validation loss, top-k units kept")
axs[1].set_ylabel("Loss (held-out samples)")

for ax in axs:
    # base and finetuned are more than an order of magnitude apart
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Step")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

fig.legend(*axs[1].get_legend_handles_labels(), frameon=False, fontsize=8.5,
           ncol=2 * len(VAL_FRACS), loc="upper center", bbox_to_anchor=(0.5, 1.08))
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fit.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "fit.png"), bbox_inches="tight")
print("wrote", os.path.join(OUT, "fit.pdf"))
