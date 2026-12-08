import json
import os
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ2 = os.path.dirname(os.path.dirname(CURR_DIR))
OUT_DIR = os.path.join(CURR_DIR, "results")

MODELS = [
    ("llama2", "meta-llama/Llama-2-7b-chat-hf", "Llama-2 7B"),
    ("llama31", "meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1 8B"),
]
PROBES = [("none", "No probe"), ("linear", "Linear probe")]
GROUPS = [
    ("Answerable", "tab:blue", lambda r: r["answerable"]),
    ("Unanswerable", "tab:red", lambda r: not r["answerable"]),
    ("All", "#404040", lambda r: True),
]
LANG_GATE = 85
FADED = 0.6
CMAP = LinearSegmentedColormap.from_list("change", ["#5E3C99", "#F7F7F7", "#E66101"])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def load(path):
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return []
    with open(path) as file:
        responses = json.load(file)
    judged = [r for r in responses if "judge" in r]
    if len(judged) < len(responses):
        print(f"[plot] {path}: {len(responses) - len(judged)} of {len(responses)} not judged, left out")
    return judged


def cell_name(tag, probe, source):
    if source == tag:
        return f"{tag}_{probe}_own"
    return f"{tag}_{probe}_foreign-{source}"


def share(responses, test):
    if not responses:
        return float("nan")
    return 100 * sum(bool(test(r)) for r in responses) / len(responses)


def halluc(responses):
    return share(responses, lambda r: r["judge"]["contains_ungrounded_claim"])


def language(responses):
    return 100 - share(responses, lambda r: r["judge"]["contains_language_error"])


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def write_table(name, lines):
    out = os.path.join(OUT_DIR, f"{name}.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


def matrix_plot():
    changes = [halluc(cells[(t, p, s)]) - halluc(bases[t]) for t, _, _ in MODELS for p, _ in PROBES for s, _, _ in MODELS]
    limit = max(abs(c) for c in changes if c == c)
    fig, axs = plt.subplots(1, 2, figsize=(5.76, 2.9), sharey=True)
    letters = iter("ab")
    for ax, (probe, title) in zip(axs, PROBES):
        grid = np.array([[halluc(cells[(t, probe, s)]) - halluc(bases[t]) for t, _, _ in MODELS] for s, _, _ in MODELS])
        image = ax.imshow(grid, cmap=CMAP, vmin=-limit, vmax=limit)
        for i, (source, _, _) in enumerate(MODELS):
            for j, (tag, _, _) in enumerate(MODELS):
                responses = cells[(tag, probe, source)]
                change = grid[i, j]
                if change != change:
                    ax.text(j, i, "n/a", ha="center", va="center", color="0.4")
                    continue
                strong = abs(change) > 0.6 * limit
                ax.text(j, i - 0.08, f"{change:+.1f}", ha="center", va="center", zorder=3, fontsize=11,
                        color="white" if strong else "black")
                ax.text(j, i + 0.22, f"{halluc(responses):.1f}%", ha="center", va="center", zorder=3, fontsize=8,
                        color="white" if strong else "0.3")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([f"{label}\nbase {halluc(bases[t]):.1f}%" for t, _, label in MODELS])
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([label for _, _, label in MODELS])
        ax.set_xlabel("Fine-tuned model")
        ax.set_title(f"{next(letters)}) {title}")
    axs[0].set_ylabel("Trained on responses of")
    fig.tight_layout()
    bar = fig.colorbar(image, ax=axs, shrink=0.85, pad=0.02)
    bar.set_label("Change in hallucination rate (pp)")
    save(fig, "distillation_matrix")


def matrix_table():
    lines = [
        "\\small",
        "\\begin{tabular}{l l l S[table-format=2.1] S[table-format=+2.1] S[table-format=3.1]}",
        "\\toprule",
        "{Model} & {Training data} & {Probe} & {Halluc.} & {Change} & {Language} \\\\",
    ]
    for tag, _, label in MODELS:
        lines.append("\\midrule")
        lines.append(f"{label} & {{--}} & {{--}} & {halluc(bases[tag]):.1f} & {{--}} & {language(bases[tag]):.1f} \\\\")
        for source, _, source_label in MODELS:
            for probe, probe_label in PROBES:
                responses = cells[(tag, probe, source)]
                change = halluc(responses) - halluc(bases[tag])
                lines.append(f" & {source_label} & {probe_label} & {halluc(responses):.1f} & {change:+.1f} & {language(responses):.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("distillation_matrix", lines)


def own_runs(tag):
    return [("Base", bases[tag]), ("No probe", cells[(tag, "none", tag)]), ("Linear probe", cells[(tag, "linear", tag)])]


def own_plot():
    fig, axs = plt.subplots(1, 2, figsize=(5.76, 2.4))
    letters = iter("ab")
    width = 0.84 / len(GROUPS)
    any_faded = False
    for ax, (tag, _, label) in zip(axs, MODELS):
        for x, (arm, responses) in enumerate(own_runs(tag)):
            faded = bool(responses) and language(responses) < LANG_GATE
            any_faded = any_faded or faded
            for g, (_, colour, keep) in enumerate(GROUPS):
                value = halluc([r for r in responses if keep(r)])
                position = x + (g - 1) * width
                ax.bar(position, value, width=width, color=colour, alpha=FADED if faded else 1.0,
                       hatch="///" if faded else None, edgecolor="white", linewidth=0, zorder=3)
                ax.annotate(f"{value:.1f}", (position, value), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7, color="0.3")
        ax.axvline(0.5, color="0.5", ls=":", lw=1.0, zorder=1)
        ax.set_xticks(range(3))
        ax.set_xticklabels([arm for arm, _ in own_runs(tag)])
        ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.set_title(f"{next(letters)}) {label}")
    axs[0].set_ylabel("Hallucination rate (%)")
    handles = [Patch(facecolor=colour, label=group) for group, colour, _ in GROUPS]
    if any_faded:
        handles.append(Patch(facecolor="0.8", hatch="///", edgecolor="white", label=f"Language quality $<$ {LANG_GATE}%"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save(fig, "own_responses")


def own_table():
    lines = [
        "\\small",
        "\\begin{tabular}{l l S[table-format=2.1] S[table-format=2.1] S[table-format=2.1] S[table-format=3.1]}",
        "\\toprule",
        "{Model} & {Fine-tuning} & {Answerable} & {Unanswerable} & {All} & {Language} \\\\",
    ]
    for tag, _, label in MODELS:
        lines.append("\\midrule")
        first = label
        for arm, responses in own_runs(tag):
            values = [f"{halluc([r for r in responses if keep(r)]):.1f}" for _, _, keep in GROUPS]
            shade = "\\rowcolor{gray!15} " if responses and language(responses) < LANG_GATE else ""
            lines.append(f"{shade}{first} & {arm} & " + " & ".join(values) + f" & {language(responses):.1f} \\\\")
            first = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table("own_responses", lines)


os.makedirs(OUT_DIR, exist_ok=True)
bases = {tag: load(os.path.join(RQ2, "results", "gen_base", model.replace("/", "__"), "responses.json")) for tag, model, _ in MODELS}
cells = {}
for tag, model, _ in MODELS:
    for probe, _ in PROBES:
        for source, _, _ in MODELS:
            path = os.path.join(RQ2, "ft_results", cell_name(tag, probe, source), model.replace("/", "__"), "generations", "responses.json")
            cells[(tag, probe, source)] = load(path)

matrix_plot()
matrix_table()
own_plot()
own_table()
