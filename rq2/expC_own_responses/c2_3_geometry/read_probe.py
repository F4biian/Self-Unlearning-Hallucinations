from transformers import AutoModelForCausalLM
from argparse import ArgumentParser
import json
import os
import torch

parser = ArgumentParser()
parser.add_argument("--run", type=str, default=os.path.join(os.path.dirname(os.path.realpath(__file__)), "mattr", "runs", "um64"))
parser.add_argument("--max-train", type=int, default=None)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--keep-search", action="store_true")
parser.add_argument("--device", type=str, default=None)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

RUN = args.run
FOLDER = os.path.join(RUN, "svd")
OUT = os.path.join(FOLDER, "mattr_read_probe")
DEVICE = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
STEPS = args.steps
STOP_SHARE = 0.2
LEARNING_RATE = 0.05
MAX_EPOCHS = 300
PATIENCE = 10
CHUNK = 512


def read_jsonl(name):
    with open(os.path.join(RUN, name)) as file:
        return [json.loads(line) for line in file]


with open(os.path.join(FOLDER, "units.json")) as file:
    units = json.load(file)
with open(os.path.join(RUN, "check.json")) as file:
    MODEL = json.load(file)["model"]
train_samples = read_jsonl("data.jsonl")[:args.max_train]
val_samples = read_jsonl("val.jsonl")
svd = torch.load(os.path.join(FOLDER, "final.pt"), map_location="cpu", weights_only=False)["svd"]
svd = {name: {k: v.float().to(DEVICE) for k, v in f.items()} for name, f in svd.items()}

torch.manual_seed(args.seed)
names = sorted(svd)
random_reads = {}
edits = []
for name in names:
    Vh = svd[name]["Vh"]
    R = torch.randn(Vh.shape, device=DEVICE)
    random_reads[name] = R / R.norm(dim=1, keepdim=True)
    for k in range(Vh.shape[0]):
        edits.append({"tensor": name, "direction": k, "layer": int(name.split(".")[2]), "module": name.split(".")[-2],
                      "sigma": float(svd[name]["S"][k])})
total = len(edits)
rank_of = {(u["tensor"], u["direction"]): u["rank"] for u in units}
for e in edits:
    e["rank"] = rank_of[(e["tensor"], e["direction"])]

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE).eval()
model.requires_grad_(False)

positions = None
edits_on = True
lora_scores = {}
random_scores = {}


def make_hook(name):
    f = svd[name]

    def hook(module, inputs, output):
        x = inputs[0].float()
        lora_scores[name] = (x[0, positions] @ f["Vh"].T).half().cpu()
        random_scores[name] = (x[0, positions] @ random_reads[name].T).half().cpu()
        if not edits_on:
            return None
        return (output.float() + ((x @ f["Vh"].T) * f["S"]) @ f["U"].T).to(output.dtype)
    return hook


for name in names:
    model.get_submodule(name[:-len(".weight")]).register_forward_hook(make_hook(name))


def collect(samples):
    # one row per response token: what every edit reads right before that token is predicted
    global positions
    lora, random, labels, response = [], [], [], []
    with torch.no_grad():
        for n, s in enumerate(samples):
            w = torch.tensor(s["weights"])[1:]
            positions = torch.where(w != 0)[0].to(DEVICE)
            model(input_ids=torch.tensor([s["input_ids"]], device=DEVICE))
            lora.append(torch.cat([lora_scores[name] for name in names], dim=1))
            random.append(torch.cat([random_scores[name] for name in names], dim=1))
            labels.append(w[w != 0] < 0)
            response.append(torch.full((len(positions),), n))
    return torch.cat(lora), torch.cat(random), torch.cat(labels), torch.cat(response)


print("reading the edits on the training responses ...", flush=True)
train_lora, train_random, train_y, train_response = collect(train_samples)
print("reading the edits on the validation responses ...", flush=True)
val_lora, val_random, val_y, _ = collect(val_samples)
print("the same on the base model, without any edit ...", flush=True)
edits_on = False
train_base, _, _, _ = collect(train_samples)
val_base, _, _, _ = collect(val_samples)
del model
torch.cuda.empty_cache()

# the last responses of the training data are only used for early stopping and for picking the next edit
n_fit = round((1 - STOP_SHARE) * len(train_samples))
is_fit = (train_response < n_fit).to(DEVICE)
train_y = train_y.to(DEVICE)
val_y = val_y.to(DEVICE)
fit_y = train_y[is_fit]
stop_y = train_y[~is_fit]


def auroc(scores, labels):
    order = scores.argsort()
    ranks = torch.empty(len(scores), device=scores.device)
    ranks[order] = torch.arange(1, len(scores) + 1, device=scores.device, dtype=torch.float32)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_columns(scores, labels):
    out = []
    numbers = torch.arange(1, len(scores) + 1, device=scores.device, dtype=torch.float32)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    for start in range(0, scores.shape[1], CHUNK):
        part = scores[:, start:start + CHUNK]
        ranks = torch.empty_like(part)
        ranks.scatter_(0, part.argsort(dim=0), numbers[:, None].expand_as(part))
        out.append((ranks[labels].sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    return torch.cat(out)


def spearman(a, b):
    a = torch.tensor(a).argsort().argsort().float()
    b = torch.tensor(b).argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def train(fit_shared, fit_own, stop_shared, stop_own):
    # One logistic regression per column of "own": a linear layer on the shared edits plus that one edit.
    # All of them are trained at the same time. Returns the weights of each at its best epoch.
    n_shared, n_probes = fit_shared.shape[1], fit_own.shape[1]
    w_shared = torch.zeros(n_shared, n_probes, device=DEVICE, requires_grad=True)
    w_own = torch.zeros(n_probes, device=DEVICE, requires_grad=True)
    bias = torch.zeros(n_probes, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([w_shared, w_own, bias], lr=LEARNING_RATE)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    fit_target = fit_y.float()[:, None].expand(-1, n_probes)
    stop_target = stop_y.float()[:, None].expand(-1, n_probes)

    best_loss = torch.full((n_probes,), float("inf"), device=DEVICE)
    best = [w_shared.detach().clone(), w_own.detach().clone(), bias.detach().clone()]
    waited = 0
    for epoch in range(MAX_EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(fit_shared @ w_shared + fit_own * w_own + bias, fit_target).mean(0).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            stop_loss = loss_fn(stop_shared @ w_shared + stop_own * w_own + bias, stop_target).mean(0)
            better = stop_loss < best_loss
            best_loss[better] = stop_loss[better]
            best[0][:, better] = w_shared[:, better]
            best[1][better] = w_own[better]
            best[2][better] = bias[better]
        waited = 0 if better.any() else waited + 1
        if waited == PATIENCE:
            break
    return best


def analyse(train_scores, val_scores, label, search=True):
    train_scores = train_scores.float().to(DEVICE)
    val_x = val_scores.float().to(DEVICE)
    mean = train_scores.mean(0)
    std = train_scores.std(0) + 1e-6
    train_scores = (train_scores - mean) / std
    val_x = (val_x - mean) / std
    fit_x = train_scores[is_fit]
    stop_x = train_scores[~is_fit]

    # every edit alone: the sign comes from the training tokens, the AUROC from the validation tokens
    flip = auroc_columns(train_scores, train_y) < 0.5
    single = auroc_columns(val_x, val_y)
    single = torch.where(flip, 1 - single, single).tolist()
    if not search:
        return single, None, None

    # combined edits: always add the edit whose probe (chosen edits + this edit) is best on the stopping tokens
    chosen = []
    curve = []
    for k in range(1, STEPS + 1):
        best_score, best_edit, best_weights = -1, None, None
        for start in range(0, total, CHUNK):
            columns = list(range(start, min(start + CHUNK, total)))
            w_shared, w_own, bias = train(fit_x[:, chosen], fit_x[:, columns], stop_x[:, chosen], stop_x[:, columns])
            scores = auroc_columns(stop_x[:, chosen] @ w_shared + stop_x[:, columns] * w_own + bias, stop_y)
            scores[[i for i, c in enumerate(columns) if c in chosen]] = -1
            i = int(scores.argmax())
            if float(scores[i]) > best_score:
                best_score, best_edit, best_weights = float(scores[i]), columns[i], (w_shared[:, i], w_own[i], bias[i])
        w_shared, w_own, bias = best_weights
        val_auroc = auroc(val_x[:, chosen] @ w_shared + val_x[:, best_edit] * w_own + bias, val_y)
        chosen.append(best_edit)
        curve.append({"k": k, "auroc": val_auroc})
        print(f"  {label}: {k:4d} edits  AUROC {val_auroc:.3f}", flush=True)

    return single, curve, chosen


SEARCH = not args.keep_search
print("LoRA edits ...", flush=True)
single_lora, curve_lora, chosen_lora = analyse(train_lora, val_lora, "LoRA edits", SEARCH)
print("random vectors ...", flush=True)
single_random, curve_random, _ = analyse(train_random, val_random, "random vectors", SEARCH)
print("LoRA edits on the base model ...", flush=True)
single_base, _, _ = analyse(train_base, val_base, "", False)

for e, a, r, b in zip(edits, single_lora, single_random, single_base):
    e["auroc"] = a
    e["auroc_random"] = r
    e["auroc_base"] = b
if SEARCH:
    picked = [edits[c] for c in chosen_lora]
else:
    with open(OUT + ".json") as file:
        old = json.load(file)
    curve_lora, curve_random, picked = old["curves"]["lora"], old["curves"]["random"], old["picked"]
ordered = sorted(single_random)
rho = spearman([e["sigma"] for e in edits], [e["auroc"] for e in edits])

setup = [
    ("model", f"{MODEL}, with all {total} LoRA edits added (the fine-tuned model), bfloat16"),
    ("run", RUN),
    ("seed", args.seed),
    ("training data", f"data.jsonl, {len(train_samples)} responses, {len(train_y)} response tokens, {float(train_y.float().mean()):.1%} hallucinated"),
    ("  80% for training", f"the first {n_fit} responses, {len(fit_y)} tokens: every probe is trained on these"),
    ("  20% for stopping", f"the last {len(train_samples) - n_fit} responses, {len(stop_y)} tokens: early stopping, and picking the next edit"),
    ("validation data", f"val.jsonl, {len(val_samples)} responses, {len(val_y)} response tokens, {float(val_y.float().mean()):.1%} hallucinated: every AUROC that is reported"),
    ("label", "1 if the token lies in a gold hallucination span, else 0"),
    ("read score", "v^T x without sigma; x = input of the edit's module at the position BEFORE the token, stored as float16"),
    ("random vectors", f"one per edit, in the same module: Gaussian, scaled to length 1, seed {args.seed}"),
    ("standardising", "every score minus its mean, divided by its standard deviation, both from all training tokens"),
    ("single edit", "AUROC of one score alone; its sign is chosen on all training tokens"),
    ("probe", f"logistic regression: one linear layer, BCEWithLogitsLoss, Adam with learning rate {LEARNING_RATE:g}, weights start at 0, "
              f"all training tokens in every step; at most {MAX_EPOCHS} steps, stopped when the loss on the stopping tokens "
              f"has not improved for {PATIENCE} steps; the weights with the lowest stopping loss are kept"),
    ("combined edits", f"{STEPS} times: for EVERY edit not chosen yet, train a probe on the chosen edits plus this edit, "
                       "and add the edit whose probe has the highest AUROC on the stopping tokens"),
    ("base model", "the same read vectors and the same single-edit AUROC, but x comes from the base model with no edit applied"),
    ("Spearman", "rank correlation between sigma and the single-edit AUROC, over all edits"),
]
print()
print("SETUP")
for key, value in setup:
    print(f"  {key:24s} {value}")
print()
print("RESULTS")
print(f"single LoRA edits:      median {sorted(single_lora)[total // 2]:.3f}, best {max(single_lora):.3f}")
print(f"single random vectors:  median {ordered[total // 2]:.3f}, best {ordered[-1]:.3f}")
print(f"single LoRA edits on the base model: median {sorted(single_base)[total // 2]:.3f}, best {max(single_base):.3f}")
print(f"Spearman correlation of sigma and single-edit AUROC: {rho:.3f}")
print()
print("the edits in the order they were picked:")
for k, e in enumerate(picked[:20]):
    print(f"  {k + 1:3d}  {e['tensor'][:-len('.weight')]:42s} direction {e['direction']:2d}  sigma {e['sigma']:.4f}  MAttr rank {e['rank']:5d}  alone {e['auroc']:.3f}")
print()
print(f"{'edits':>6s} {'LoRA':>8s} {'random':>8s}")
for a, r in zip(curve_lora, curve_random):
    if a["k"] in [1, 2, 3, 5, 10, 20, 50, 100] or a["k"] == STEPS:
        print(f"{a['k']:6d} {a['auroc']:8.3f} {r['auroc']:8.3f}")
print()
print(f"{'layer':>6s} {'LoRA median':>12s} {'LoRA best':>10s} {'on base best':>13s} {'random median':>14s} {'random best':>12s}")
for layer in sorted({e["layer"] for e in edits}):
    lora = sorted(e["auroc"] for e in edits if e["layer"] == layer)
    random = sorted(e["auroc_random"] for e in edits if e["layer"] == layer)
    base = max(e["auroc_base"] for e in edits if e["layer"] == layer)
    print(f"{layer:6d} {lora[len(lora) // 2]:12.3f} {lora[-1]:10.3f} {base:13.3f} {random[len(random) // 2]:14.3f} {random[-1]:12.3f}")
print()

data = {
    "setup": {key: str(value) for key, value in setup},
    "total": total, "edits": edits, "curves": {"lora": curve_lora, "random": curve_random},
    "picked": picked, "spearman_sigma": rho,
}
with open(OUT + ".json", "w") as file:
    json.dump(data, file, indent=1)
print("wrote", OUT + ".json")

