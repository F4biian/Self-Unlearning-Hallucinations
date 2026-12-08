import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ2 = os.path.dirname(CURR_DIR)
CELLS_DIR = os.path.join(RQ2, "ft_results")
BASE_DIR = os.path.join(RQ2, "results", "generations")
OUT_DIR = os.path.join(CURR_DIR, "results")

SLUG = "Qwen__Qwen2.5-1.5B-Instruct"
WEIGHTS = [1, 0, -4, -64]
COLUMNS = ["base"] + [f"{w:g}" for w in WEIGHTS]
LANG_GATE = 0.85
FADED = 0.6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})

PROBES = [
    ("none", "None", "#7F7F7F", "o"),
    ("linear", "Linear", "#E69F00", "s"),
    ("mlp", "MLP", "#009E73", "^"),
    ("mass_mean", "Mass mean", "#CC79A7", "D"),
    ("mass_mean_whiten", "Whitened mass mean", "#56B4E9", "v"),
]

SUBSETS = [
    ("Answerable", "tab:blue", "-", lambda r: r["answerable"]),
    ("Unanswerable", "tab:red", "-", lambda r: not r["answerable"]),
    ("All", "#404040", "--", lambda r: True),
]


def judged(path):
    with open(path) as file:
        responses = json.load(file)
    done = [r for r in responses if "judge" in r]
    if len(done) < len(responses):
        print(f"[plot] {path}: {len(responses) - len(done)} of {len(responses)} responses not judged, left out")
    return done


def posthoc_auroc(folder):
    path = os.path.join(folder, "posthoc_auroc.json")
    if not os.path.exists(path):
        return float("nan")
    with open(path) as file:
        return json.load(file)["auroc"]


def load():
    cells = {}
    for probe, _, _, _ in PROBES:
        for weight in WEIGHTS:
            tag = f"um{-weight}" if weight < 0 else f"u{weight}"
            folder = os.path.join(CELLS_DIR, f"{probe}_all_{tag}", SLUG)
            path = os.path.join(folder, "generations", "responses.json")
            if os.path.exists(path):
                cells[(probe, weight)] = (judged(path), posthoc_auroc(folder))
            else:
                print(f"[plot] missing cell {probe} {weight:g}")
    base_folder = os.path.join(BASE_DIR, SLUG)
    base = (judged(os.path.join(base_folder, "responses.json")), posthoc_auroc(base_folder))
    return cells, base


def rate(responses, test):
    if not responses:
        return float("nan")
    return 100 * sum(bool(test(r)) for r in responses) / len(responses)


def language(responses):
    return 100 - rate(responses, lambda r: r["judge"]["contains_language_error"])


def gated(responses):
    return bool(responses) and language(responses) < 100 * LANG_GATE


def column(probe):
    return [base] + [cells.get((probe, w), ([], float("nan"))) for w in WEIGHTS]


METRICS = [
    ("Hallucination rate (%)", "", lambda r, a: rate(r, lambda q: q["judge"]["contains_ungrounded_claim"])),
    ("Answerability accuracy (%)", "", lambda r, a: rate(r, lambda q: bool(q["judge"]["refuses_to_answer"]) != bool(q["answerable"]))),
    ("Hallucinated, refusing", "Share (%)", lambda r, a: rate(r, lambda q: q["judge"]["contains_ungrounded_claim"] and q["judge"]["refuses_to_answer"])),
    ("Hallucinated, answering", "Share (%)", lambda r, a: rate(r, lambda q: q["judge"]["contains_ungrounded_claim"] and not q["judge"]["refuses_to_answer"])),
    ("Language quality (%)", "", lambda r, a: language(r) if r else float("nan")),
    ("Post-hoc AUROC", "", lambda r, a: a),
]


def curve(ax, values, flags, colour, style, marker, label):
    xs = list(range(len(values)))
    good = [(x, v) for x, v, bad in zip(xs, values, flags) if not bad]
    bad = [(x, v) for x, v, bad in zip(xs, values, flags) if bad]
    ax.plot(xs, values, color=colour, ls=style, lw=1.2, alpha=FADED, zorder=1)
    ax.plot([p[0] for p in good], [p[1] for p in good], color=colour, ls=style, marker=marker, ms=3.5, lw=1.4, label=label, zorder=3)
    ax.plot([p[0] for p in bad], [p[1] for p in bad], color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)


def weight_axis(ax):
    ax.axvline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(range(len(COLUMNS)))
    ax.set_xticklabels(COLUMNS)
    ax.set_xlim(-0.3, len(COLUMNS) - 0.7)


def probe_handles():
    handles = [Line2D([], [], color=c, marker=m, ms=3.5, lw=1.4, label=name) for _, name, c, m in PROBES]
    return handles + degraded_handle()


def degraded_handle():
    if not any(gated(r) for r, _ in cells.values()):
        return []
    return [Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded")]


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def metrics_plot():
    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8))
    letters = iter("abcdef")
    for ax, (title, ylabel, value) in zip(axs.flat, METRICS):
        for probe, name, colour, marker in PROBES:
            runs = column(probe)
            curve(ax, [value(r, a) for r, a in runs], [gated(r) for r, _ in runs], colour, "-", marker, name)
        weight_axis(ax)
        ax.set_title(f"{next(letters)}) {title}")
        ax.set_ylabel(ylabel)
    for ax in axs[1]:
        ax.set_xlabel("Masking weight $m$")
    fig.legend(handles=probe_handles(), frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout()
    save(fig, "masking_metrics")


def refusal_plot():
    fig, axs = plt.subplots(1, 3, figsize=(5.76, 2.25), sharey=True)
    letters = iter("abc")
    for ax, (subset, _, _, keep), ideal in zip(axs, SUBSETS, [0, 100, 50]):
        ax.axhline(ideal, color="black", ls=":", lw=1.0, zorder=0)
        for probe, name, colour, marker in PROBES:
            runs = column(probe)
            values = [rate([q for q in r if keep(q)], lambda q: q["judge"]["refuses_to_answer"]) for r, _ in runs]
            curve(ax, values, [gated(r) for r, _ in runs], colour, "-", marker, name)
        weight_axis(ax)
        ax.set_title(f"{next(letters)}) {subset} prompts")
        ax.set_xlabel("Masking weight $m$")
    axs[0].set_ylabel("Refusal rate (%)")
    handles = probe_handles() + [Line2D([], [], color="black", ls=":", lw=1.0, label="Ideal")]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout()
    save(fig, "masking_refusal")


def hallucination_plot():
    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8), sharey=True)
    letters = iter("abcde")
    for ax, (probe, name, _, _) in zip(axs.flat, PROBES):
        runs = column(probe)
        for subset, colour, style, keep in SUBSETS:
            values = [rate([q for q in r if keep(q)], lambda q: q["judge"]["contains_ungrounded_claim"]) for r, _ in runs]
            curve(ax, values, [gated(r) for r, _ in runs], colour, style, "o", subset)
        weight_axis(ax)
        ax.set_title(f"{next(letters)}) {name}")
    for row in axs:
        row[0].set_ylabel("Hallucination rate (%)")
    for ax in axs[1]:
        ax.set_xlabel("Masking weight $m$")
    handles = [Line2D([], [], color=c, ls=s, marker="o", ms=3.5, lw=1.4, label=label) for label, c, s, _ in SUBSETS]
    handles += degraded_handle()
    axs[1][2].axis("off")
    axs[1][2].legend(handles=handles, frameon=False, loc="center", fontsize=8.5)
    fig.tight_layout()
    save(fig, "masking_hallucination")


def table(name, headers, cell_values, formats=None):
    formats = formats or ["3.1"] * len(headers)
    lines = [
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l S[table-format=-2.0] " + " ".join(f"S[table-format={f}]" for f in formats) + "}",
        "\\toprule",
        "{Probe} & {Weight} & " + " & ".join(f"{{{h}}}" for h in headers) + " \\\\",
        "\\midrule",
        "{Base model} & {--} & " + " & ".join(cell_values(base[0], base[1])) + " \\\\",
    ]
    for probe, label, _, _ in PROBES:
        lines.append("\\midrule")
        for i, weight in enumerate(WEIGHTS):
            responses, auroc = cells.get((probe, weight), ([], float("nan")))
            shade = "\\rowcolor{gray!15} " if gated(responses) else ""
            first = label if i == 0 else ""
            lines.append(f"{shade}{first} & {weight:g} & " + " & ".join(cell_values(responses, auroc)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = os.path.join(OUT_DIR, f"{name}.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


def number(value, digits=1):
    return "{--}" if value != value else f"{value:.{digits}f}"


def tables():
    table("masking_metrics",
          ["Halluc.", "Answ. acc.", "Refusing", "Answering", "Language", "AUROC"],
          lambda r, a: [number(METRICS[i][2](r, a)) for i in range(5)] + [number(a, 3)],
          ["2.1", "2.1", "2.1", "2.1", "3.1", "1.3"])
    for name, flag in [("masking_refusal", "refuses_to_answer"), ("masking_hallucination", "contains_ungrounded_claim")]:
        table(name,
              ["Answerable", "Unanswerable", "All"],
              lambda r, a, flag=flag: [number(rate([q for q in r if keep(q)], lambda q: q["judge"][flag])) for _, _, _, keep in SUBSETS])


os.makedirs(OUT_DIR, exist_ok=True)
cells, base = load()
metrics_plot()
refusal_plot()
hallucination_plot()
tables()
