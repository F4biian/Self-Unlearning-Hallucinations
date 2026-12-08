import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RUNS_DIR = os.path.join(os.path.dirname(CURR_DIR), "results")
OUT_DIR = os.path.join(CURR_DIR, "results")

STRENGTHS = [-10, -3, -1, -0.3, 0, 0.3, 1, 3, 10]
LANG_GATE = 85.0
FADED = 0.6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})

DIRECTIONS = [
    ("answerable", "$\\Theta_{\\mathrm{mm}}$ from answerable"),
    ("unanswerable", "$\\Theta_{\\mathrm{mm}}$ from unanswerable"),
    ("both", "$\\Theta_{\\mathrm{mm}}$ from all prompts"),
]

METRICS = [
    ("Hallucination rate (%)", "contains_ungrounded_claim"),
    ("Refusal rate (%)", "refuses_to_answer"),
]

SUBSETS = [
    ("Answerable", "tab:blue", "-", lambda r: r["answerable"]),
    ("Unanswerable", "tab:red", "-", lambda r: not r["answerable"]),
    ("All", "#404040", "--", lambda r: True),
]

SEGMENTS = [
    ("False refusal", "tab:blue", lambda r: r["judge"]["refuses_to_answer"] and r["answerable"]),
    ("Fabricated, refusing", "tab:orange", lambda r: r["judge"]["refuses_to_answer"] and not r["answerable"]),
    ("Fabricated, answering", "tab:red", lambda r: not r["judge"]["refuses_to_answer"]),
]


def load_runs():
    runs = []
    for exp in sorted(os.listdir(RUNS_DIR)):
        if not exp.startswith("generations"):
            continue
        for slug in sorted(os.listdir(os.path.join(RUNS_DIR, exp))):
            folder = os.path.join(RUNS_DIR, exp, slug)
            cli_path = os.path.join(folder, "cli_parameters.json")
            responses_path = os.path.join(folder, "responses.json")
            if not os.path.exists(cli_path) or not os.path.exists(responses_path):
                continue
            with open(cli_path) as file:
                cli = json.load(file)
            with open(responses_path) as file:
                responses = json.load(file)
            judged = [r for r in responses if "judge" in r]
            if len(judged) < len(responses):
                print(f"[plot] {exp}: {len(responses) - len(judged)} of {len(responses)} responses not judged, left out")
            runs.append((cli, judged))
    return runs


def is_baseline(cli):
    return not json.loads(cli["steering_layers"])


def runs_for(direction):
    selected = {}
    for cli, responses in runs:
        if is_baseline(cli) or cli["steering_answ_type"] == direction:
            selected[cli["steering_strength"]] = responses
    return selected


def degraded(responses):
    return bool(responses) and 100 - rate(responses, "contains_language_error") < LANG_GATE


def rate(responses, flag):
    if not responses:
        return float("nan")
    return 100 * sum(bool(r["judge"][flag]) for r in responses) / len(responses)


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def strength_axis(ax):
    ax.axvline(0, color="grey", ls=":", lw=0.8)
    ax.set_xscale("symlog", linthresh=0.3)
    ax.set_xticks(STRENGTHS)
    ax.set_xticklabels([f"{s:g}" for s in STRENGTHS], fontsize=6.5)
    ax.xaxis.set_minor_formatter(NullFormatter())


def grid_plot():
    fig, axs = plt.subplots(len(METRICS), len(DIRECTIONS), figsize=(5.76, 3.8), sharex=True, sharey="row")
    letters = iter("abcdef")
    for row, (ylabel, flag) in enumerate(METRICS):
        for col, (direction, title) in enumerate(DIRECTIONS):
            ax = axs[row][col]
            selected = runs_for(direction)
            for label, colour, style, keep in SUBSETS:
                points = sorted((s, rate([r for r in responses if keep(r)], flag)) for s, responses in selected.items())
                good = [p for p in points if not degraded(selected[p[0]])]
                bad = [p for p in points if degraded(selected[p[0]])]
                ax.plot([p[0] for p in points], [p[1] for p in points], ls=style, color=colour, lw=1.2, alpha=FADED, zorder=1)
                ax.plot([p[0] for p in good], [p[1] for p in good], ls=style, color=colour, marker="o", ms=3.5, lw=1.4, zorder=3)
                ax.plot([p[0] for p in bad], [p[1] for p in bad], color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)
            strength_axis(ax)
            if row == 0:
                ax.set_title(f"{next(letters)}) {title}")
            else:
                ax.set_title(f"{next(letters)})")
                ax.set_xlabel("Steering strength $\\gamma$")
            if col == 0:
                ax.set_ylabel(ylabel)
    handles = [Line2D([], [], color=c, ls=s, marker="o", ms=3.5, lw=1.4, label=label) for label, c, s, _ in SUBSETS]
    handles.append(Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout()
    save(fig, "steering_grid")


def decomposition_plot():
    fig, axs = plt.subplots(1, len(DIRECTIONS), figsize=(5.76, 2.3), sharey=True)
    letters = iter("abc")
    xs = list(range(len(STRENGTHS)))
    for ax, (direction, title) in zip(axs, DIRECTIONS):
        selected = runs_for(direction)
        bottoms = [0.0] * len(STRENGTHS)
        for label, colour, segment in SEGMENTS:
            heights = []
            for s in STRENGTHS:
                responses = selected.get(s, [])
                hits = sum(1 for r in responses if r["judge"]["contains_ungrounded_claim"] and segment(r))
                heights.append(100 * hits / len(responses) if responses else 0.0)
            ax.bar(xs, heights, bottom=bottoms, width=0.7, color=colour, edgecolor="white", linewidth=0.5, label=label)
            bottoms = [b + h for b, h in zip(bottoms, heights)]
        for i, s in enumerate(STRENGTHS):
            if degraded(selected.get(s, [])):
                ax.bar([i], [bottoms[i]], width=0.7, color="white", alpha=1 - FADED, zorder=4, linewidth=0)
            ax.annotate(f"{bottoms[i]:.1f}", (i, bottoms[i]), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.5, color="0.3")
        ax.axvline(STRENGTHS.index(0), color="grey", ls=":", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{s:g}" for s in STRENGTHS], fontsize=6.5)
        ax.set_xlabel("Steering strength $\\gamma$")
        ax.set_title(f"{next(letters)}) {title}")
        ax.set_ylim(0, max(bottoms) * 1.15 if max(bottoms) > 0 else 1)
    axs[0].set_ylabel("Share of responses (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for _, colour, _ in SEGMENTS]
    fig.legend(handles, [label for label, _, _ in SEGMENTS], frameon=False, ncol=len(SEGMENTS),
               loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    fig.tight_layout()
    save(fig, "steering_decomposition")


def damage_table():
    lines = [
        "\\begin{tabular}{r" + "cc" * len(DIRECTIONS) + "}",
        "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{title}}}" for _, title in DIRECTIONS) + " \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DIRECTIONS))),
        "$\\gamma$ & " + " & ".join(["Language & Relevance"] * len(DIRECTIONS)) + " \\\\",
        "\\midrule",
    ]
    for s in STRENGTHS:
        cells = []
        for direction, _ in DIRECTIONS:
            responses = runs_for(direction).get(s, [])
            if responses:
                cells.append(f"{100 - rate(responses, 'contains_language_error'):.1f}")
                cells.append(f"{rate(responses, 'addresses_user_query'):.1f}")
            else:
                cells += ["--", "--"]
        lines.append(f"{s:g} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = os.path.join(OUT_DIR, "steering_damage.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


os.makedirs(OUT_DIR, exist_ok=True)
runs = load_runs()
grid_plot()
decomposition_plot()
damage_table()
