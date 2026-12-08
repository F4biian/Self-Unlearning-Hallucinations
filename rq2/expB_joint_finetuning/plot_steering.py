import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS = os.path.join(os.path.dirname(CURR_DIR), "results")
OUT_DIR = os.path.join(CURR_DIR, "results")

SLUG = "Qwen__Qwen2.5-1.5B-Instruct"
STRENGTHS = [(-10, "n10"), (-3, "n3"), (-1, "n1"), (-0.3, "n03"), (0, None), (0.3, "03"), (1, "1"), (3, "3"), (10, "10")]
LANG_GATE = 85
FADED = 0.6

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})

MODELS = [
    ("", "Base model", "black", "o"),
    ("none_all_um64__", "Fine-tuned, no probe", "#7F7F7F", "o"),
    ("mass_mean_whiten_all_um64__", "Fine-tuned, whitened mass mean", "#56B4E9", "v"),
]


def load(prefix, name):
    exp = f"{prefix}generations" if name is None else f"{prefix}generations_both_{name}"
    path = os.path.join(RESULTS, exp, SLUG, "responses.json")
    if not os.path.exists(path):
        print(f"[plot] missing {exp}")
        return []
    with open(path) as file:
        responses = json.load(file)
    judged = [r for r in responses if "judge" in r]
    if len(judged) < len(responses):
        print(f"[plot] {exp}: {len(responses) - len(judged)} of {len(responses)} not judged, left out")
    return judged


def share(responses, flag):
    if not responses:
        return float("nan")
    return 100 * sum(bool(r["judge"][flag]) for r in responses) / len(responses)


def language(responses):
    return 100 - share(responses, "contains_language_error")


METRICS = [
    ("a) Hallucination rate (%)", lambda rs: share(rs, "contains_ungrounded_claim")),
    ("b) Refusal rate (%)", lambda rs: share(rs, "refuses_to_answer")),
    ("c) Language quality (%)", language),
]


def plot():
    fig, axs = plt.subplots(1, 3, figsize=(5.76, 2.3))
    xs = list(range(len(STRENGTHS)))
    any_faded = False
    for ax, (title, metric) in zip(axs, METRICS):
        for prefix, label, colour, marker in MODELS:
            values = [metric(runs[(prefix, name)]) for _, name in STRENGTHS]
            faded = [bool(runs[(prefix, name)]) and language(runs[(prefix, name)]) < LANG_GATE for _, name in STRENGTHS]
            any_faded = any_faded or any(faded)
            ax.plot(xs, values, color=colour, lw=1.2, alpha=FADED, zorder=1)
            ax.plot([x for x, f in zip(xs, faded) if not f], [v for v, f in zip(values, faded) if not f],
                    color=colour, marker=marker, ms=3.5, lw=1.4, zorder=3)
            ax.plot([x for x, f in zip(xs, faded) if f], [v for v, f in zip(values, faded) if f],
                    color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)
        ax.axvline(STRENGTHS.index((0, None)), color="grey", ls=":", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{k:g}" for k, _ in STRENGTHS], fontsize=6.5)
        ax.set_xlabel("Steering strength $\\gamma$")
        ax.set_title(title)
    handles = [Line2D([], [], color=c, marker=m, ms=3.5, lw=1.4, label=label) for _, label, c, m in MODELS]
    if any_faded:
        handles.append(Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "steering")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def table():
    lines = [
        "\\small",
        "\\begin{tabular}{l S[table-format=-2.1] S[table-format=3.1] S[table-format=3.1] S[table-format=3.1]}",
        "\\toprule",
        "{Model} & {$k$} & {Halluc.} & {Refusal} & {Language} \\\\",
    ]
    for prefix, label, _, _ in MODELS:
        lines.append("\\midrule")
        first = label
        for k, name in STRENGTHS:
            responses = runs[(prefix, name)]
            if not responses:
                continue
            shade = "\\rowcolor{gray!15} " if language(responses) < LANG_GATE else ""
            cells = [f"{metric(responses):.1f}" for _, metric in METRICS]
            lines.append(f"{shade}{first} & {k:g} & " + " & ".join(cells) + " \\\\")
            first = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = os.path.join(OUT_DIR, "steering.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


os.makedirs(OUT_DIR, exist_ok=True)
runs = {(prefix, name): load(prefix, name) for prefix, _, _, _ in MODELS for _, name in STRENGTHS}
plot()
table()
