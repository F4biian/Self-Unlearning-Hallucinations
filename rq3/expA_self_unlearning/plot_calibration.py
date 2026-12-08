import glob
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ3 = os.path.dirname(CURR_DIR)
sys.path.insert(0, RQ3)
from selflabel import barrier_of, shape, ungrounded

DATA = os.path.join(RQ3, "results", "self_data", "Qwen__Qwen3.5-4B")
OUT_DIR = os.path.join(CURR_DIR, "results")
NORMAL = "#0072B2"
UNLEARN = "#D55E00"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})

with open(sorted(glob.glob(os.path.join(DATA, "train_responses_*.json")))[0]) as file:
    responses = json.load(file)

copied = np.array([r["copied"] for r in responses if r.get("copied") is not None])
edited = np.array([r["edited"] for r in responses if r.get("edited") is not None])
scores = np.array([s["score"] for r in responses for s in r["sentences"]])
chars = np.array([s["end"] - s["start"] for r in responses for s in r["sentences"]])
barrier = barrier_of(copied, edited)
p = ungrounded(scores, barrier)
unlearn = p > 0.5
mass = shape(p) * chars
normal_scale = chars[~unlearn].sum() / mass[~unlearn].sum()


def auroc(negative, positive):
    ranks = np.concatenate([negative, positive]).argsort().argsort() + 1
    return (ranks[len(negative):].sum() - len(positive) * (len(positive) + 1) / 2) / (len(negative) * len(positive))


separation = auroc(copied, edited)


unlearn_scale = normal_scale * mass[~unlearn].sum() / mass[unlearn].sum()
weights = np.where(unlearn, unlearn_scale, normal_scale) * shape(p) * chars
total = weights.sum()

fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.76, 5.0))

ax = top
low, high = np.percentile(np.concatenate([scores, copied, edited]), [0.5, 99.5])
bins = np.linspace(low, high, 26)
ax.hist(scores, bins=bins, density=True, color="0.85", label="Own sentences")
ax.hist(copied, bins=bins, density=True, histtype="step", lw=1.4, color=NORMAL, label=f"Copied, median {np.median(copied):.2f}")
ax.hist(edited, bins=bins, density=True, histtype="step", lw=1.4, color=UNLEARN, label=f"Edited, median {np.median(edited):.2f}")
height = ax.get_ylim()[1]
ax.vlines(np.median(copied), 0, height, color=NORMAL, ls=":", lw=1.0)
ax.vlines(np.median(edited), 0, height, color=UNLEARN, ls=":", lw=1.0)
ax.vlines(barrier, 0, height, color="black", ls="--", lw=1.0, label=f"Barrier {barrier:.2f}")
ax.plot([], [], color="none", label=f"AUROC, copied vs. edited {separation:.2f}")
ax.set_xlim(low, high)
ax.set_ylim(0, height * 1.4)
ax.set_yticks([])
ax.set_xlabel(r"Score $s = \log p(\mathrm{No}) - \log p(\mathrm{Yes})$")
ax.set_title("a) Self-check scores")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3, handlelength=1.5, columnspacing=1.2)

ax = bottom
counts = ax.twinx()
counts.hist(p, bins=np.linspace(0, 1, 26), density=True, color="0.85")
counts.set_ylim(0, counts.get_ylim()[1] * 1.3)
counts.set_yticks([])
counts.set_zorder(0)
ax.set_zorder(1)
ax.patch.set_visible(False)
grid = np.linspace(0, 1, 401)
left, right = grid <= 0.5, grid > 0.5
ax.plot(grid[left], normal_scale * shape(grid[left]), color=NORMAL, lw=1.6)
ax.plot(grid[right], unlearn_scale * shape(grid[right]), color=UNLEARN, lw=1.6)
ax.axvline(0.5, ymax=0.85, color="black", ls="--", lw=1.0)
ax.set_xlim(0, 1)
ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
ax.set_xlabel(r"Probability unsupported $p$")
ax.set_ylabel("Loss weight")
ax.set_title("b) Weight and cumulative mass")

order = np.argsort(p)
below = order[p[order] <= 0.5][::-1]
above = order[p[order] > 0.5]
cumulative = ax.twinx()
cumulative.set_zorder(2)
cumulative.step(np.concatenate([[0.5], p[below]]), np.concatenate([[0], 100 * np.cumsum(weights[below]) / total]), color=NORMAL, lw=1.4, ls="--", where="post")
cumulative.step(np.concatenate([[0.5], p[above]]), np.concatenate([[0], 100 * np.cumsum(weights[above]) / total]), color=UNLEARN, lw=1.4, ls="--", where="post")
cumulative.axhline(100 * weights[~unlearn].sum() / total, color="0.6", ls=":", lw=0.8)
cumulative.set_ylim(0, 60)
cumulative.set_ylabel("Cumulative mass (% of total weight)")
cumulative.legend(handles=[Patch(facecolor="0.85", label="Own sentences"), Line2D([], [], color="0.3", lw=1.6, label="Loss weight"),
                           Line2D([], [], color="0.3", lw=1.4, ls="--", label="Cumulative mass")],
                  frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.04, 1.0), ncol=3)

fig.tight_layout(h_pad=6.0)
upper, lower = top.get_position(), bottom.get_position()
middle = (upper.y0 + lower.y1) / 2
fig.patches.append(plt.matplotlib.patches.FancyArrowPatch((0.5, upper.y0 - 0.075), (0.5, lower.y1 + 0.04), transform=fig.transFigure,
                                                          arrowstyle="-|>", mutation_scale=12, color="0.3", lw=1.2))
fig.text(0.52, middle - 0.02, rf"$p = \sigma(s - {barrier:.2f})$", ha="left", va="center", fontsize=9, color="0.3")
fig.legend(handles=[Patch(facecolor=NORMAL, label="Normal loss"), Patch(facecolor=UNLEARN, label="Unlearning")],
           frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, "calibration")
fig.savefig(f"{out}.pdf", bbox_inches="tight")
fig.savefig(f"{out}.png", bbox_inches="tight")
print(f"[plot] wrote {out}.pdf")

lines = [
    "\\small",
    "\\begin{tabular}{l S[table-format=5.2]}",
    "\\toprule",
    "{Quantity} & {Value} \\\\",
    "\\midrule",
    f"Control pairs & {len(copied)} \\\\",
    f"Median score, copied & {np.median(copied):.2f} \\\\",
    f"Median score, edited & {np.median(edited):.2f} \\\\",
    f"Barrier & {barrier:.2f} \\\\",
    f"Edited above copied (\\%) & {100 * np.mean(edited > copied):.1f} \\\\",
    f"AUROC, copied vs. edited & {separation:.3f} \\\\",
    f"Copied above the barrier (\\%) & {100 * np.mean(copied > barrier):.1f} \\\\",
    f"Edited above the barrier (\\%) & {100 * np.mean(edited > barrier):.1f} \\\\",
    "\\midrule",
    f"Own sentences & {len(scores)} \\\\",
    f"Sentences above the barrier (\\%) & {100 * unlearn.mean():.1f} \\\\",
    f"Text above the barrier (\\%) & {100 * chars[unlearn].sum() / chars.sum():.1f} \\\\",
    f"Weight above the barrier, before balancing (\\%) & {100 * mass[unlearn].sum() / mass.sum():.1f} \\\\",
    "\\bottomrule",
    "\\end{tabular}",
]
with open(f"{out}.tex", "w") as file:
    file.write("\n".join(lines) + "\n")
print(f"[plot] wrote {out}.tex")
