import json
import os
from argparse import ArgumentParser
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

parser = ArgumentParser()
# e.g. limit50 or dry_run, to plot a test run
parser.add_argument("--runs", type=str, default="")
args = parser.parse_args()

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RUNS = os.path.join(CURR_DIR, "results", args.runs)
OUT_DIR = os.path.join(CURR_DIR, "results", args.runs)

BENCHMARKS = [("mmlu_pro", "MMLU-Pro"), ("gpqa_diamond", "GPQA Diamond"), ("aime_2026", "AIME 2026"),
              ("livecodebench", "LiveCodeBench"), ("ifeval", "IFEval")]
MODELS = [("base", "Base", "0.75"), ("sft", "Round 1, SFT", "0.45"), ("own_labels", "Round 1, own labels", "#882255"),
          ("random_labels", "Round 1, random labels", "#88CCEE"), ("own_labels_kl", "Round 1, own labels, KL", "#CC6677"),
          ("random_labels_kl", "Round 1, random labels, KL", "#DDCC77"), ("loop_own_labels_kl", "Round 2, own labels, KL", "#AA4499"),
          ("loop_random_labels_kl", "Round 2, random labels, KL", "#999933")]
LIMIT_HATCH, STOP_HATCH = "////", "...."

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
    "hatch.linewidth": 0.5,
})


def load(model, bench):
    path = os.path.join(RUNS, model, f"{bench}.json")
    if not os.path.exists(path):
        path = os.path.join(RUNS, model, f"{bench}_scores.json")
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return None
    with open(path) as file:
        return json.load(file)


def no_answer(bench, item):
    if bench in ("mmlu_pro", "gpqa_diamond"):
        return item["answer"] is None
    if bench == "aime_2026":
        return item["answers"][0] == "None"
    if bench == "livecodebench":
        return not item["code"][0]
    # IFEval has no answer to extract, only the token limit can cut one off
    return item["cut_off"] > 0


def unanswered(bench, items):
    wrong = [i for i in items if not i["correct"] and no_answer(bench, i)]
    limit = sum(i["cut_off"] > 0 for i in wrong)
    return 100 * limit / len(items), 100 * (len(wrong) - limit) / len(items)


def answered_by_all(bench):
    runs = [{i["id"]: i for i in results[(m, bench)]["items"]} if results[(m, bench)] else None for m, _, _ in models]
    present = [run for run in runs if run]
    ids = [i for i in present[0] if all(i in run and not run[i]["cut_off"] and not no_answer(bench, run[i]) for run in present)] if present else []
    return ids, [100 * sum(run[i]["correct"] for i in ids) / len(ids) if run and ids else None for run in runs]


def grouped(ax, values, blocks=None):
    width = 0.8 / max(1, len(models))
    for k, row in enumerate(values):
        for i, ((_, _, colour), value) in enumerate(zip(models, row)):
            if value is None:
                continue
            position = k + (i - (len(models) - 1) / 2) * width
            ax.bar(position, value, width=width, color=colour, zorder=3)
            top = value
            for extra, hatch in zip(blocks[k][i] if blocks else [], [LIMIT_HATCH, STOP_HATCH]):
                ax.bar(position, extra, bottom=top, width=width, facecolor="none", edgecolor=colour, hatch=hatch,
                       linewidth=0, alpha=0.6, zorder=3)
                top += extra
            ax.annotate(f"{value:.1f}", (position, value), xytext=(0, -2), textcoords="offset points", ha="center", va="top",
                        fontsize=6.5, color="0.2" if sum(to_rgb(colour)) > 2.0 else "white")
    ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_ylim(0, min(100, ax.get_ylim()[1] * 1.1))


def save(fig, name, extra=()):
    handles = [Patch(facecolor=c, label=label) for _, label, c in models] + list(extra)
    fig.legend(handles=handles, frameon=False, ncol=min(len(handles), 3), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


results = {(m, b): load(m, b) for m, _, _ in MODELS for b, _ in BENCHMARKS}
models = [m for m in MODELS if any(results[(m[0], b)] for b, _ in BENCHMARKS)]

fig, ax = plt.subplots(figsize=(5.76, 2.5))
values = [[100 * results[(m, b)]["accuracy"] if results[(m, b)] else None for m, _, _ in models] for b, _ in BENCHMARKS]
blocks = [[unanswered(b, results[(m, b)]["items"]) if results[(m, b)] else (0, 0) for m, _, _ in models] for b, _ in BENCHMARKS]
grouped(ax, values, blocks)
ax.set_xticks(range(len(BENCHMARKS)))
ax.set_xticklabels([label for _, label in BENCHMARKS])
fig.tight_layout()
save(fig, "capabilities", [Patch(facecolor="none", edgecolor="0.4", hatch=LIMIT_HATCH, linewidth=0, label="No answer: token limit"),
                           Patch(facecolor="none", edgecolor="0.4", hatch=STOP_HATCH, linewidth=0, label="No answer: stopped")])

fig, ax = plt.subplots(figsize=(5.76, 2.5))
subsets = [answered_by_all(b) for b, _ in BENCHMARKS]
grouped(ax, [accuracies for _, accuracies in subsets])
ax.set_xticks(range(len(BENCHMARKS)))
totals = [next((results[(m, b)]["n"] for m, _, _ in models if results[(m, b)]), 0) for b, _ in BENCHMARKS]
ax.set_xticklabels([f"{label}\n$n$ = {len(ids):,}\nof {total:,}" for (_, label), (ids, _), total in zip(BENCHMARKS, subsets, totals)])
fig.tight_layout()
save(fig, "capabilities_answered")


def cell(model, bench, key):
    result = results[(model, bench)]
    return f"{100 * result[key]:.1f}" if result and key in result else "{--}"


def block(model, bench, k):
    result = results[(model, bench)]
    return f"{unanswered(bench, result['items'])[k]:.1f}" if result else "{--}"


columns = len(BENCHMARKS) + 1
lines = [
    "\\centering",
    "\\small",
    "\\begin{tabular}{l " + " ".join(["S[table-format=3.1]"] * len(BENCHMARKS)) + "}",
    "\\toprule",
    "{Model} & " + " & ".join(f"{{{label}}}" for _, label in BENCHMARKS) + " \\\\",
]
for title, row in [("Accuracy", lambda m, b: cell(m, b, "accuracy")), ("Answers at the token limit", lambda m, b: cell(m, b, "cut_off")),
                   ("Wrong, no answer: token limit", lambda m, b: block(m, b, 0)), ("Wrong, no answer: stopped", lambda m, b: block(m, b, 1))]:
    lines += ["\\midrule", f"\\multicolumn{{{columns}}}{{l}}{{\\textit{{{title}}}}} \\\\"]
    lines += [f"{label} & " + " & ".join(row(model, b) for b, _ in BENCHMARKS) + " \\\\" for model, label, _ in models]
lines += ["\\midrule", "{Prompts} & " + " & ".join(
    "{" + str(next((results[(m, b)]["n"] for m, _, _ in models if results[(m, b)]), "--")) + "}" for b, _ in BENCHMARKS) + " \\\\"]
lines += ["\\midrule", "{Answered by all} & " + " & ".join("{" + str(len(ids)) + "}" for ids, _ in subsets) + " \\\\"]
lines += ["\\bottomrule", "\\end{tabular}"]
out = os.path.join(OUT_DIR, "capabilities")
with open(f"{out}.tex", "w") as file:
    file.write("\n".join(lines) + "\n")
print(f"[plot] wrote {out}.tex")
