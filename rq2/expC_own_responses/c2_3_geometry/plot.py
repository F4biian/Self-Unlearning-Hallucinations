import json
import math
import os
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ2 = os.path.dirname(os.path.dirname(CURR_DIR))
SVD = os.path.join(CURR_DIR, "mattr", "runs", "um64", "svd")
OUT_DIR = os.path.join(CURR_DIR, "results")

SLUG = "meta-llama__Llama-2-7b-chat-hf"
CELL = "llama2_none_own_um64"
FRACS = ["0.01", "0.05", "0.2"]
LANG_GATE = 85
FADED = 0.6
GREY = "0.35"

ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
MODULES = ATTENTION + MLP
FAMILIES = [("attention", "Attention", "#0072B2"), ("MLP", "MLP", "#D55E00")]
TOP_FRACS = [0.01, 0.05]
TOP_COLOURS = [plt.cm.Greens(0.9), plt.cm.Greens(0.5)]
ARMS = [("top", "Top-ranked", "tab:green"), ("random", "Random", "0.55")]
TEMPERATURES = [("0", "Temperature 0", "#332288"), ("1", "Temperature 1", "#DDAA33")]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def read_json(name):
    path = os.path.join(SVD, name)
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return None
    with open(path) as file:
        return json.load(file)


def load(folder):
    path = os.path.join(folder, "responses.json")
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return []
    with open(path) as file:
        responses = json.load(file)
    judged = [r for r in responses if "judge" in r]
    if len(judged) < len(responses):
        print(f"[plot] {path}: {len(responses) - len(judged)} of {len(responses)} not judged, left out")
    return judged


def generations(name):
    return load(os.path.join(RQ2, "results", name, SLUG))


def share(responses, test):
    if not responses:
        return float("nan")
    return 100 * sum(bool(test(r)) for r in responses) / len(responses)


def halluc(responses):
    return share(responses, lambda r: r["judge"]["contains_ungrounded_claim"])


def refusal(responses):
    return share(responses, lambda r: r["judge"]["refuses_to_answer"])


def answ_acc(responses):
    return share(responses, lambda r: bool(r["judge"]["refuses_to_answer"]) != bool(r["answerable"]))


def language(responses):
    return 100 - share(responses, lambda r: r["judge"]["contains_language_error"])


def length(responses):
    return sum(len(r["response"]) for r in responses) / len(responses) if responses else float("nan")


def answerable(responses):
    return [r for r in responses if r["answerable"]]


def unanswerable(responses):
    return [r for r in responses if not r["answerable"]]


def degraded(responses):
    return bool(responses) and language(responses) < LANG_GATE


def signed(value):
    return f"{value:+.2f}".replace("-", "−")


def number(value, digits=1):
    return "{--}" if value != value else f"{value:.{digits}f}"


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def write_table(name, lines):
    out = os.path.join(OUT_DIR, f"{name}.tex")
    with open(out, "w") as file:
        file.write("\n".join(["\\small"] + lines) + "\n")
    print(f"[plot] wrote {out}")


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0] * len(values)
    for rank, i in enumerate(order):
        result[i] = rank
    return result


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def units_plot():
    units = read_json("units.json")
    if units is None:
        return
    for u in units:
        parts = u["tensor"].split(".")
        u["layer"] = int(parts[2])
        u["module"] = parts[-2]
        u["family"] = "attention" if u["module"] in ATTENTION else "MLP"
    layers = list(range(max(u["layer"] for u in units) + 1))
    rank = max(u["direction"] for u in units) + 1
    tops = {f: units[:max(1, round(f * len(units)))] for f in TOP_FRACS}

    def enrichment(top, key, groups):
        counts = Counter(u[key] for u in top)
        totals = Counter(u[key] for u in units)
        return [(counts[g] / len(top)) / (totals[g] / len(units)) for g in groups]

    def best_score(layer, family):
        scores = [u["score"] for u in units if u["layer"] == layer and u["family"] == family]
        return max(scores) if scores else float("nan")

    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8))
    letters = iter("abcde")

    ax = axs[0, 0]
    for f, colour in zip(TOP_FRACS, TOP_COLOURS):
        ax.plot(layers, enrichment(tops[f], "layer", layers), color=colour, lw=1.4, marker="o", ms=2.5)
    ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax.set_title(f"{next(letters)}) Top edits per layer")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Enrichment")

    ax = axs[0, 1]
    for family, _, colour in FAMILIES:
        ax.plot(layers, [best_score(l, family) for l in layers], color=colour, lw=1.4, marker="o", ms=2.5)
    ax.set_title(f"{next(letters)}) Best edit per layer")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Max MAttr score")

    ax = axs[0, 2]
    width = 0.8 / len(TOP_FRACS)
    for i, (f, colour) in enumerate(zip(TOP_FRACS, TOP_COLOURS)):
        xs = [m + (i - (len(TOP_FRACS) - 1) / 2) * width for m in range(len(MODULES))]
        values = enrichment(tops[f], "module", MODULES)
        ax.bar(xs, values, width=width, color=colour, zorder=3)
        for x, v in zip(xs, values):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=4.5, color="0.3")
    ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax.axvline(len(ATTENTION) - 0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(range(len(MODULES)))
    ax.set_xticklabels([m.replace("_proj", "") for m in MODULES], fontsize=6.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(f"{next(letters)}) Top edits per linear map")
    ax.set_ylabel("Enrichment")

    ax = axs[1, 0]
    for family, _, colour in FAMILIES:
        sub = [u for u in units if u["family"] == family]
        ax.scatter([u["singular_value"] for u in sub], [u["score"] for u in sub], s=3, color=colour, alpha=0.4, lw=0)
    top = tops[TOP_FRACS[0]]
    ax.scatter([u["singular_value"] for u in top], [u["score"] for u in top], s=10, facecolors="none", edgecolors="black", lw=0.6)
    rho = spearman([u["singular_value"] for u in units], [u["score"] for u in units])
    ax.text(0.04, 0.95, f"Spearman {signed(rho)}", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    ax.set_xscale("log")
    ax.set_title(f"{next(letters)}) Score and singular value")
    ax.set_xlabel("Singular value")
    ax.set_ylabel("MAttr score")

    ax = axs[1, 1]
    indices = list(range(rank))
    for f, colour in zip(TOP_FRACS, TOP_COLOURS):
        counts = Counter(u["direction"] for u in tops[f])
        ax.plot([i + 1 for i in indices], [100 * counts[i] / len(tops[f]) for i in indices], color=colour, lw=1.4, marker="o", ms=2.5)
    ax.axhline(100 / rank, color=GREY, ls=":", lw=0.8)
    ax.set_xticks([1, 8, 16, 24, 32])
    ax.set_title(f"{next(letters)}) Top edits per index")
    ax.set_xlabel("Edit index $i$")
    ax.set_ylabel("Share (%)")

    handles = [Line2D([], [], color=c, lw=1.4, marker="o", ms=2.5, label=f"Top {f:.0%}") for f, c in zip(TOP_FRACS, TOP_COLOURS)]
    handles += [Line2D([], [], color=c, lw=1.4, marker="o", ms=2.5, label=label) for _, label, c in FAMILIES]
    handles.append(Line2D([], [], color="none", marker="o", mfc="none", mec="black", ms=4, label=f"Top {TOP_FRACS[0]:.0%} edit"))
    handles.append(Line2D([], [], color=GREY, ls=":", lw=0.8, label="Chance"))
    axs[1, 2].axis("off")
    axs[1, 2].legend(handles=handles, frameon=False, loc="center", fontsize=8.5)
    fig.tight_layout()
    save(fig, "units")


def geometry_plot():
    data = read_json("geometry.json")
    if data is None:
        return
    fig, axs = plt.subplots(1, 2, figsize=(5.76, 2.9))
    for ax, (module, title) in zip(axs, [("down_proj", "a) Down projection"), ("v_proj", "b) Value projection")]):
        part = data[module]
        image = ax.imshow(part["matrix"], cmap="Greens", vmin=0, vmax=1)
        n = len(part["layers"])
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(part["layers"], rotation=90, fontsize=5.5)
        ax.set_yticklabels(part["layers"], fontsize=5.5)
        ax.tick_params(length=1.5, pad=1)
        ax.set_title(title)
        ax.set_xlabel("Layer")
    axs[0].set_ylabel("Layer")
    fig.tight_layout()
    bar = fig.colorbar(image, ax=axs, shrink=0.8, pad=0.02)
    bar.set_label("Absolute cosine similarity")
    save(fig, "geometry")


def generation_runs():
    base = generations("gen_base_t0")
    finetuned = load(os.path.join(RQ2, "ft_results", CELL, SLUG, "generations_t0"))
    return {arm: [base] + [generations(f"mattr_um64_{arm}_{f}") for f in FRACS] + [finetuned] for arm, _, _ in ARMS}


KEPT_COLUMNS = ["0%"] + [f"{float(f):.0%}" for f in FRACS] + ["100%"]


def kept_panel(ax, runs, metric):
    xs = list(range(len(KEPT_COLUMNS)))
    any_degraded = False
    for arm, _, colour in ARMS:
        values = [metric(r) for r in runs[arm]]
        flags = [degraded(r) for r in runs[arm]]
        any_degraded = any_degraded or any(flags)
        ax.plot(xs, values, color=colour, lw=1.2, alpha=FADED, zorder=1)
        ax.plot([x for x, f in zip(xs, flags) if not f], [v for v, f in zip(values, flags) if not f],
                color=colour, marker="o", ms=3.5, lw=1.4, zorder=3)
        ax.plot([x for x, f in zip(xs, flags) if f], [v for v, f in zip(values, flags) if f],
                color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(KEPT_COLUMNS)
    ax.set_xlim(-0.3, len(KEPT_COLUMNS) - 0.7)
    return any_degraded


def kept_legend(fig, any_degraded, extra=()):
    handles = [Line2D([], [], color=c, marker="o", ms=3.5, lw=1.4, label=label) for _, label, c in ARMS]
    handles += list(extra)
    if any_degraded:
        handles.append(Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)


def generations_plots():
    runs = generation_runs()
    metrics = [("Hallucination rate (%)", halluc), ("Answerability accuracy (%)", answ_acc),
               ("Language quality (%)", language), ("Response length (characters)", length)]
    fig, axs = plt.subplots(2, 2, figsize=(5.76, 3.8))
    letters = iter("abcd")
    any_degraded = False
    for ax, (title, metric) in zip(axs.flat, metrics):
        any_degraded = kept_panel(ax, runs, metric) or any_degraded
        ax.set_title(f"{next(letters)}) {title}")
    for ax in axs[1]:
        ax.set_xlabel("Edits kept")
    kept_legend(fig, any_degraded)
    fig.tight_layout()
    save(fig, "generations_metrics")

    subsets = [("Answerable", answerable, 0), ("Unanswerable", unanswerable, 100), ("All", lambda r: r, 50)]
    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8))
    letters = iter("abcdef")
    any_degraded = False
    for row, (name, metric) in enumerate([("Hallucination rate (%)", halluc), ("Refusal rate (%)", refusal)]):
        axs[row][0].set_ylabel(name)
        for ax, (subset, keep, ideal) in zip(axs[row], subsets):
            if metric is refusal:
                ax.axhline(ideal, color="black", ls=":", lw=1.0, zorder=0)
            any_degraded = kept_panel(ax, runs, lambda r, keep=keep, metric=metric: metric(keep(r))) or any_degraded
            ax.set_title(f"{next(letters)}) {subset} prompts")
    for ax in axs[1]:
        ax.set_xlabel("Edits kept")
    kept_legend(fig, any_degraded, [Line2D([], [], color="black", ls=":", lw=1.0, label="Ideal")])
    fig.tight_layout()
    save(fig, "generations_answerability")

    lines = [
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l S[table-format=3.0] S[table-format=2.1] S[table-format=2.1] S[table-format=2.1] S[table-format=2.1] S[table-format=3.1] S[table-format=3.0]}",
        "\\toprule",
        "{Edits} & {Kept} & {Halluc.} & {Halluc. answ.} & {Halluc. unansw.} & {Answ. acc.} & {Language} & {Length} \\\\",
    ]
    for arm, label, _ in ARMS:
        lines.append("\\midrule")
        for i, (column, r) in enumerate(zip(KEPT_COLUMNS, runs[arm])):
            shade = "\\rowcolor{gray!15} " if degraded(r) else ""
            cells = [number(halluc(r)), number(halluc(answerable(r))), number(halluc(unanswerable(r))),
                     number(answ_acc(r)), number(language(r)), number(length(r), 0)]
            lines.append(f"{shade}{label if i == 0 else ''} & {column[:-1]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("generations", lines)


def find_knee(ks, recovered):
    slopes = [(recovered[i] - recovered[i - 1]) / (math.log(ks[i]) - math.log(ks[i - 1])) for i in range(1, len(ks))]
    best = 1
    for i in range(1, len(slopes)):
        if slopes[i] - slopes[i - 1] < slopes[best] - slopes[best - 1]:
            best = i
    return best


def edits_kept_plot():
    data = read_json("mattr_edits_kept.json")
    if data is None:
        return
    total = data["total"]
    ks = [p["k"] for p in data["top"]]
    top = [100 * p["recovered"] for p in data["top"]]
    knee = find_knee(ks, [p["recovered"] for p in data["top"]])

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(ks, top, color="tab:green", lw=1.6, marker="o", ms=2.5, label="Top-ranked")
    if data["random"]:
        ax.plot(ks, [100 * p["recovered"] for p in data["random"]], color="0.55", lw=1.2, label="Random")
        ax.fill_between(ks, [100 * p["lowest"] for p in data["random"]], [100 * p["highest"] for p in data["random"]],
                        color="0.55", alpha=0.2, lw=0)
    ax.axhline(0, color=GREY, ls=":", lw=0.8)
    ax.axhline(100, color=GREY, ls=":", lw=0.8)
    ax.plot([1, ks[knee]], [top[knee], top[knee]], color="black", ls="--", lw=0.8)
    ax.plot([ks[knee], ks[knee]], [-8, top[knee]], color="black", ls="--", lw=0.8)
    ax.plot(ks[knee], top[knee], marker="o", ms=5, color="black")
    ax.annotate(f"{ks[knee]}  ({ks[knee] / total:.1%})", (ks[knee], -8), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1, total)
    ax.set_ylim(-8, 108)
    ticks = [1, 10, 100, 1000, total]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Edits kept")
    ax.set_ylabel("Loss recovered (%)")
    shares = ax.secondary_xaxis("top", functions=(lambda k: 100 * k / total, lambda p: p * total / 100))
    shares.set_xticks([0.1, 1, 10, 100])
    shares.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    shares.minorticks_off()
    ax.legend(frameon=False, loc="center left")
    fig.tight_layout()
    save(fig, "mattr_edits_kept")

    shown = sorted({k for k in ks if k in (1, 2, 5, 10, 20, 50, 100, 1000, total)} | {ks[knee]})
    lines = [
        "\\begin{tabular}{S[table-format=4.0] S[table-format=3.2] S[table-format=3.1] S[table-format=3.1]}",
        "\\toprule",
        "{Edits kept} & {Share} & {Top-ranked} & {Random} \\\\",
        "\\midrule",
    ]
    for i, k in enumerate(ks):
        if k not in shown:
            continue
        random = number(100 * data["random"][i]["recovered"]) if data["random"] else "{--}"
        lines.append(f"{k} & {100 * k / total:.2f} & {top[i]:.1f} & {random} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("mattr_edits_kept", lines)


BLOCK_STYLE = {
    "top-1 per block": ("Top edit per group", "black", "-", "o"),
    "purely random": ("Random edits", "0.6", "--", "o"),
    "top directions kept": ("Top 1 / 5 / 20% kept", "#0072B2", "-", "s"),
    "whole finetune scaled": ("LoRA scaled", "#D55E00", "-", "D"),
}


BLOCK_TABLE_NAMES = {
    "top-1 per block": "Top edit per group",
    "purely random": "Random edits",
    "top directions kept": "Top kept",
    "whole finetune scaled": "LoRA scaled",
}


def block_directions_plot():
    data = read_json("mattr_block_directions.json")
    if data is None:
        return
    arms = [arm for arm in data["arms"] if arm in BLOCK_STYLE]
    results = data["results"]
    paths = {name: points for name, points in data["paths"].items() if name in BLOCK_STYLE}
    base = data["base"]
    finetuned = data["finetuned"]
    strengths = data["strengths"]

    def relative(r):
        return r["faithful_ce"] / base["faithful_ce"], r["hallucinated_ce"] / base["hallucinated_ce"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(5.76, 3.4), gridspec_kw={"width_ratios": [1, 1.9]})
    for arm in arms:
        label, colour, ls, marker = BLOCK_STYLE[arm]
        left.plot(strengths, [100 * p["recovered"] for p in results[arm]], color=colour, ls=ls, marker=marker, ms=3,
                  lw=1.6 if colour == "black" else 1.1)
        if arm in data["controls"]:
            left.fill_between(strengths, [100 * p["lowest"] for p in results[arm]], [100 * p["highest"] for p in results[arm]],
                              color=colour, alpha=0.15, lw=0)
    left.axhline(0, color=GREY, ls=":", lw=0.8)
    left.axhline(100, color=GREY, ls=":", lw=0.8)
    left.text(strengths[0], 3, "base", fontsize=7, color=GREY, va="bottom")
    left.text(strengths[0], 97, "fine-tuned", fontsize=7, color=GREY, va="top")
    left.set_xscale("log", base=2)
    left.set_xticks(strengths)
    left.set_xticklabels([f"{s:g}x" for s in strengths])
    left.minorticks_off()
    left.set_title("a) Loss recovered (%)")
    left.set_xlabel("Edit strength $c$")

    curves = {arm: [(1, 1)] + [relative(p) for p in results[arm]] for arm in arms}
    for name in paths:
        curves[name] = [(1, 1)] + [relative(p) for p in paths[name]] + [relative(finetuned)]
    points = [xy for curve in curves.values() for xy in curve]
    x_low, x_high = min(x for x, _ in points) / 1.15, max(x for x, _ in points) * 1.3
    y_low, y_high = min(y for _, y in points) / 1.25, max(y for _, y in points) * 1.3
    crowd = [relative(p) for arm in arms if arm not in data["controls"] for p in results[arm] if p["strength"] <= 2]
    x0, x1 = min(x for x, _ in crowd) / 1.03, 1.03
    y0, y1 = 1 / 1.03, max(y for _, y in crowd) * 1.08

    inset = right.inset_axes([0.55, 0.06, 0.43, 0.40])
    times = FuncFormatter(lambda v, _: f"{v:g}x")
    for ax in [right, inset]:
        for name, curve in curves.items():
            _, colour, ls, marker = BLOCK_STYLE[name]
            ax.plot([x for x, _ in curve], [y for _, y in curve], color=colour, ls=ls, marker=marker,
                    ms=3.5 if ax is inset else 2.5, lw=1.6 if colour == "black" else 1.1)
        ax.plot([0.1, 1000], [0.1, 1000], color=GREY, ls=":", lw=0.8)
        ax.axvline(1, color=GREY, ls=":", lw=0.6)
        ax.axhline(1, color=GREY, ls=":", lw=0.6)
        ax.scatter([1, relative(finetuned)[0]], [1, relative(finetuned)[1]], marker="*", s=90, color=GREY, zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")

    marks = [(relative(p), f"{p['strength']:g}x", "black") for p in results["top-1 per block"]]
    for name in paths:
        for p in paths[name]:
            marks.append((relative(p), p["label"].replace("top ", ""), BLOCK_STYLE[name][1]))
    end = relative(finetuned)
    for (x, y), text, colour in marks:
        in_box = x0 < x < x1 and y0 < y < y1
        if in_box and max(1 / x, y) > 1.02:
            inset.annotate(text, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=colour,
                           bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})
        near_end = max(x / end[0], end[0] / x) < 1.3 and max(y / end[1], end[1] / y) < 1.3
        if not in_box and not near_end:
            right.annotate(text, (x, y), xytext=(-4, 3), textcoords="offset points", ha="right", fontsize=6.5, color=colour,
                           bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})
    right.annotate("base", (1, 1), xytext=(6, -9), textcoords="offset points", fontsize=7, color=GREY)
    right.annotate("fine-tuned", end, xytext=(6, -3), textcoords="offset points", fontsize=7, color=GREY)
    right.set_xlim(x_low, x_high)
    right.set_ylim(y_low, y_high)
    right.minorticks_off()
    right.xaxis.set_major_formatter(times)
    right.yaxis.set_major_formatter(times)
    right.set_title("b) Cross-entropy vs. base")
    right.set_xlabel("Faithful tokens")
    right.set_ylabel("Hallucinated tokens")
    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.set_xticks([0.9, 1.0])
    inset.set_yticks([1.0, 1.1, 1.2])
    inset.minorticks_off()
    inset.xaxis.set_major_formatter(times)
    inset.yaxis.set_major_formatter(times)
    inset.tick_params(labelsize=6.5, pad=1)
    right.indicate_inset_zoom(inset, edgecolor=GREY, alpha=0.9, lw=0.8)

    handles = [Line2D([], [], color=c, ls=ls, marker=m, ms=3, lw=1.6 if c == "black" else 1.1, label=label)
               for name, (label, c, ls, m) in BLOCK_STYLE.items() if name in arms or name in paths]
    fig.tight_layout()
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 0.98))
    save(fig, "mattr_block_directions")

    lines = [
        "\\begin{tabular}{l l S[table-format=3.1] S[table-format=2.2] S[table-format=2.2]}",
        "\\toprule",
        "{Edit} & {Strength} & {Recovered} & {Faithful CE} & {Halluc. CE} \\\\",
    ]
    rows = [(arm, f"{p['strength']:g}$\\times$", p) for arm in arms for p in results[arm]]
    rows += [(name, p["label"].replace("top ", "").replace("%", "\\%").replace("x", "$\\times$"), p) for name in paths for p in paths[name]]
    previous = None
    for name, strength, p in rows:
        if name != previous:
            lines.append("\\midrule")
        x, y = relative(p)
        label = BLOCK_TABLE_NAMES[name] if name != previous else ""
        lines.append(f"{label} & {strength} & {100 * p['recovered']:.1f} & {x:.2f} & {y:.2f} \\\\")
        previous = name
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("mattr_block_directions", lines)


def edited_plot():
    folders = [
        ("Base", "gen_base_t0", "gen_base"),
        ("LoRA\n0.4$\\times$", "mattr_um64_scaled_0.4", "mattr_um64_scaled_0.4_t1"),
        ("Top edit\nper group\n4$\\times$", "mattr_um64_top1_x4", "mattr_um64_top1_x4_t1"),
        ("Top 1%", "mattr_um64_top_0.01", "mattr_um64_top_0.01_t1"),
    ]
    arms = []
    for label, t0, t1 in folders:
        runs = {}
        for t, name in [("0", t0), ("1", t1)]:
            if os.path.exists(os.path.join(RQ2, "results", name, SLUG, "responses.json")):
                runs[t] = generations(name)
        arms.append((label, runs))
    finetuned = {}
    for t, sub in [("0", "generations_t0"), ("1", "generations")]:
        finetuned[t] = load(os.path.join(RQ2, "ft_results", CELL, SLUG, sub))
    arms.append(("Fine-tuned", finetuned))
    arms = [(label, {t: r for t, r in runs.items() if r}) for label, runs in arms]
    arms = [(label, runs) for label, runs in arms if runs]

    metrics = [("a) Hallucination rate (%)", halluc, 1), ("b) Answerability accuracy (%)", answ_acc, 1),
               ("c) Language quality (%)", language, 1), ("d) Response length (characters)", length, 0)]

    def bars(ax, metric, digits):
        values = []
        any_faded = False
        for x, (_, runs) in enumerate(arms):
            present = [(t, colour) for t, _, colour in TEMPERATURES if t in runs]
            width = 0.4
            for i, (t, colour) in enumerate(present):
                value = metric(runs[t])
                faded = degraded(runs[t])
                any_faded = any_faded or faded
                position = x + (i - (len(present) - 1) / 2) * width
                ax.bar(position, value, width=width, color=colour, alpha=FADED if faded else 1.0,
                       hatch="///" if faded else None, edgecolor="white", linewidth=0, zorder=3)
                ax.annotate(f"{value:.{digits}f}", (position, value), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6, color="0.3")
                values.append(value)
        low, high = min(values), max(values)
        bottom = 0
        if low / high > 0.6:
            bottom = low - 1.5 * max(high - low, 0.02 * high)
        ax.set_ylim(bottom, high + 0.15 * (high - bottom))
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([label for label, _ in arms], fontsize=7.5)
        ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        return any_faded

    fig, axs = plt.subplots(2, 2, figsize=(5.76, 4.1))
    any_faded = False
    for ax, (title, metric, digits) in zip(axs.flat, metrics):
        any_faded = bars(ax, metric, digits) or any_faded
        ax.set_title(title)
    used = {t for _, runs in arms for t in runs}
    handles = [Patch(facecolor=colour, label=label) for t, label, colour in TEMPERATURES if t in used]
    if any_faded:
        handles.append(Patch(facecolor="0.8", hatch="///", edgecolor="white", label=f"Language quality $<$ {LANG_GATE}%"))
    fig.tight_layout()
    fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles))
    save(fig, "edited_metrics")

    lines = [
        "\\begin{tabular}{l S[table-format=1.0] S[table-format=2.1] S[table-format=2.1] S[table-format=3.1] S[table-format=4.0]}",
        "\\toprule",
        "{Model} & {Temp.} & {Halluc.} & {Answ. acc.} & {Language} & {Length} \\\\",
        "\\midrule",
    ]
    for label, runs in arms:
        first = label.replace("%", "\\%").replace("\n", " ")
        for t, _, _ in TEMPERATURES:
            if t not in runs:
                continue
            shade = "\\rowcolor{gray!15} " if degraded(runs[t]) else ""
            cells = [f"{metric(runs[t]):.{digits}f}" for _, metric, digits in metrics]
            lines.append(f"{shade}{first} & {t} & " + " & ".join(cells) + " \\\\")
            first = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("edited_metrics", lines)


READS = [
    ("auroc", "Edits, fine-tuned model", "#0072B2", "-"),
    ("auroc_base", "Edits, base model", "#D55E00", "--"),
    ("auroc_random", "Random directions, fine-tuned model", "0.5", ":"),
]


def best_per_layer(data, key, module=None):
    layers = sorted({e["layer"] for e in data["edits"]})
    best = []
    for layer in layers:
        best.append(max(e[key] for e in data["edits"] if e["layer"] == layer and (module is None or e["module"] == module)))
    return layers, best


def read_lines(ax, data, module=None, step=4):
    for key, _, colour, ls in READS:
        layers, best = best_per_layer(data, key, module)
        ax.plot(layers, best, color=colour, ls=ls, lw=1.6, marker="o" if ls == "-" else None, ms=2.5)
    ax.set_xticks([layer for layer in layers if layer % step == 0])
    ax.set_xlim(layers[0], layers[-1])
    ax.yaxis.grid(True, color="0.9", linewidth=0.8)
    ax.set_axisbelow(True)


def read_legend(fig, y):
    handles = [Line2D([], [], color=colour, ls=ls, lw=1.6, label=label) for _, label, colour, ls in READS]
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, y), fontsize=8)


def read_probe_plots():
    data = read_json("mattr_read_probe.json")
    if data is None:
        return
    total = data["total"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.76, 2.6), gridspec_kw={"width_ratios": [1.9, 1]})
    read_lines(left, data)
    layers, tuned = best_per_layer(data, "auroc")
    _, base = best_per_layer(data, "auroc_base")
    left.fill_between(layers, base, tuned, where=[t > b for t, b in zip(tuned, base)], color="#0072B2", alpha=0.12, lw=0)
    left.set_title("a) Best single edit per layer")
    left.set_xlabel("Layer")
    left.set_ylabel("AUROC")

    for key, colour, ls in [("lora", "#0072B2", "-"), ("random", "0.5", ":")]:
        curve = [p for p in data["curves"][key] if p["k"] < total]
        right.plot([p["k"] for p in curve], [p["auroc"] for p in curve], color=colour, ls=ls, lw=1.6)
    right.set_xscale("log")
    right.set_xticks([1, 10, 100])
    right.set_xticklabels(["1", "10", "100"])
    right.minorticks_off()
    right.yaxis.grid(True, color="0.9", linewidth=0.8)
    right.set_axisbelow(True)
    right.set_title("b) Edits combined")
    right.set_xlabel("Edits used")
    fig.tight_layout()
    read_legend(fig, 0.98)
    save(fig, "mattr_read_probe")

    modules = [m for m in MODULES if any(e["module"] == m for e in data["edits"])]
    fig, axs = plt.subplots(2, 4, figsize=(5.76, 3.0), sharex=True, sharey=True)
    for ax, module, letter in zip(axs.flat, modules, "abcdefg"):
        read_lines(ax, data, module, step=8)
        ax.set_title(f"{letter}) {module.replace('_proj', '')}")
    for ax in axs[1]:
        ax.set_xlabel("Layer")
    for row in axs:
        row[0].set_ylabel("AUROC")
    for ax in list(axs.flat)[len(modules):]:
        ax.axis("off")
    fig.tight_layout()
    read_legend(fig, 0.98)
    save(fig, "mattr_read_probe_modules")

    lines = [
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{S[table-format=2.0] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}",
        "\\toprule",
        "{Layer} & {Fine-tuned} & {Base} & {Random} \\\\",
        "\\midrule",
    ]
    _, random = best_per_layer(data, "auroc_random")
    for layer, t, b, r in zip(layers, tuned, base, random):
        lines.append(f"{layer} & {t:.3f} & {b:.3f} & {r:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("mattr_read_probe_layers", lines)

    lines = [
        "\\begin{tabular}{S[table-format=3.0] S[table-format=1.3] S[table-format=1.3]}",
        "\\toprule",
        "{Edits used} & {Edits} & {Random directions} \\\\",
        "\\midrule",
    ]
    for a, r in zip(data["curves"]["lora"], data["curves"]["random"]):
        if a["k"] in (1, 2, 3, 5, 10, 20, 50, 100):
            lines.append(f"{a['k']} & {a['auroc']:.3f} & {r['auroc']:.3f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("mattr_read_probe", lines)


os.makedirs(OUT_DIR, exist_ok=True)
units_plot()
geometry_plot()
generations_plots()
edits_kept_plot()
block_directions_plot()
edited_plot()
read_probe_plots()
