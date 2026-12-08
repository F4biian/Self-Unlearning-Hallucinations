import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ2 = os.path.dirname(os.path.dirname(CURR_DIR))
OUT_DIR = os.path.join(CURR_DIR, "results")

SLUG = "meta-llama__Llama-2-7b-chat-hf"
WEIGHTS = [1, 2, 4, 8, 16, 32]
COLUMNS = ["base", "0"] + [f"{w}" for w in WEIGHTS]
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

NONE = ("No probe", "#7F7F7F", "o")
PROBES = [
    ("linear", "Linear", "#E69F00", "s"),
    ("mass_mean_whiten", "Whitened mass mean", "#56B4E9", "v"),
]


def cell(probe, weight):
    if probe == "linear" and weight == 1:
        return "llama2_linear_own"
    return f"llama2_{probe}_own_lam{weight}"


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


def run(name):
    folder = os.path.join(RQ2, "ft_results", name, SLUG)
    auroc = float("nan")
    metrics = os.path.join(folder, "test_probe_metrics.json")
    if os.path.exists(metrics):
        with open(metrics) as file:
            auroc = json.load(file).get("auroc", float("nan"))
    return load(os.path.join(folder, "generations", "responses.json")), auroc


def share(responses, test):
    if not responses:
        return float("nan")
    return 100 * sum(bool(test(r)) for r in responses) / len(responses)


def language(responses):
    return 100 - share(responses, lambda r: r["judge"]["contains_language_error"])


METRICS = [
    ("Hallucination rate (%)", lambda r, a: share(r, lambda q: q["judge"]["contains_ungrounded_claim"])),
    ("Answerability accuracy (%)", lambda r, a: share(r, lambda q: bool(q["judge"]["refuses_to_answer"]) != bool(q["answerable"]))),
    ("Refusal rate (%)", lambda r, a: share(r, lambda q: q["judge"]["refuses_to_answer"])),
    ("Language quality (%)", lambda r, a: language(r)),
    ("Response length (characters)", lambda r, a: sum(len(q["response"]) for q in r) / len(r) if r else float("nan")),
    ("Probe test AUROC", lambda r, a: a),
]


def faded(responses):
    return bool(responses) and language(responses) < LANG_GATE


def line(ax, xs, runs, metric, colour, marker):
    values = [metric(*r) for r in runs]
    flags = [faded(r[0]) for r in runs]
    ax.plot(xs, values, color=colour, lw=1.2, alpha=FADED, zorder=1)
    ax.plot([x for x, f in zip(xs, flags) if not f], [v for v, f in zip(values, flags) if not f],
            color=colour, marker=marker, ms=3.5, lw=1.4, zorder=3)
    ax.plot([x for x, f in zip(xs, flags) if f], [v for v, f in zip(values, flags) if f],
            color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)
    return any(flags)


def panel(ax, metric, with_auroc=False):
    any_faded = False
    if not with_auroc:
        any_faded = line(ax, [0, 1], [base, none], metric, NONE[1], NONE[2])
    for probe, _, colour, marker in PROBES:
        start = [] if with_auroc else [none]
        xs = list(range(2 - len(start), len(COLUMNS)))
        any_faded = line(ax, xs, start + [probes[(probe, w)] for w in WEIGHTS], metric, colour, marker) or any_faded
    ax.axvline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(range(len(COLUMNS)))
    ax.set_xticklabels(COLUMNS)
    ax.set_xlim(-0.3, len(COLUMNS) - 0.7)
    return any_faded


def legend(fig, any_faded, extra=()):
    handles = [Line2D([], [], color=NONE[1], marker=NONE[2], ms=3.5, lw=1.4, label=NONE[0])]
    handles += [Line2D([], [], color=c, marker=m, ms=3.5, lw=1.4, label=label) for _, label, c, m in PROBES]
    handles += list(extra)
    if any_faded:
        handles.append(Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded"))
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.5)


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


def metrics_plot():
    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8))
    letters = iter("abcdef")
    any_faded = False
    for ax, (title, metric) in zip(axs.flat, METRICS):
        any_faded = panel(ax, metric, title == "Probe test AUROC") or any_faded
        ax.set_title(f"{next(letters)}) {title}")
    for ax in axs[1]:
        ax.set_xlabel("Probe weight $\\lambda$")
    legend(fig, any_faded)
    fig.tight_layout()
    save(fig, "probe_weight_metrics")


def answerable(responses):
    return [r for r in responses if r["answerable"]]


def unanswerable(responses):
    return [r for r in responses if not r["answerable"]]


SUBSETS = [("Answerable", answerable, 0), ("Unanswerable", unanswerable, 100)]
ROWS = [
    ("Hallucination rate (%)", lambda r: share(r, lambda q: q["judge"]["contains_ungrounded_claim"])),
    ("Refusal rate (%)", lambda r: share(r, lambda q: q["judge"]["refuses_to_answer"])),
]


def answerability_plot():
    fig, axs = plt.subplots(2, 2, figsize=(5.76, 3.8))
    letters = iter("abcd")
    any_faded = False
    for row, (name, metric) in enumerate(ROWS):
        axs[row][0].set_ylabel(name)
        for ax, (subset, keep, ideal) in zip(axs[row], SUBSETS):
            if row == 1:
                ax.axhline(ideal, color="black", ls=":", lw=1.0, zorder=0)
            any_faded = panel(ax, lambda r, a, keep=keep, metric=metric: metric(keep(r))) or any_faded
            ax.set_title(f"{next(letters)}) {subset} prompts")
    for ax in axs[1]:
        ax.set_xlabel("Probe weight $\\lambda$")
    legend(fig, any_faded, [Line2D([], [], color="black", ls=":", lw=1.0, label="Ideal")])
    fig.tight_layout()
    save(fig, "probe_weight_answerability")


def number(value, digits=1):
    return "{--}" if value != value else f"{value:.{digits}f}"


def table(name, headers, formats, values):
    lines = [
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l S[table-format=2.0] " + " ".join(f"S[table-format={f}]" for f in formats) + "}",
        "\\toprule",
        "{Probe} & {Weight} & " + " & ".join(f"{{{h}}}" for h in headers) + " \\\\",
        "\\midrule",
    ]
    rows = [("Base model", "{--}", base), ("No probe", "0", none)]
    for probe, label, _, _ in PROBES:
        rows += [(label if i == 0 else "", f"{w}", probes[(probe, w)]) for i, w in enumerate(WEIGHTS)]
    for i, (label, weight, (responses, auroc)) in enumerate(rows):
        if i == 2 or i == 2 + len(WEIGHTS):
            lines.append("\\midrule")
        shade = "\\rowcolor{gray!15} " if faded(responses) else ""
        lines.append(f"{shade}{label} & {weight} & " + " & ".join(values(responses, auroc)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = os.path.join(OUT_DIR, f"{name}.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


def tables():
    table("probe_weight_metrics",
          ["Halluc.", "Answ. acc.", "Refusal", "Language", "Length", "AUROC"],
          ["2.1", "2.1", "2.1", "3.1", "3.0", "1.3"],
          lambda r, a: [number(METRICS[i][1](r, a)) for i in range(4)] + [number(METRICS[4][1](r, a), 0), number(a, 3)])
    table("probe_weight_answerability",
          ["Halluc. answ.", "Halluc. unansw.", "Refusal answ.", "Refusal unansw."],
          ["2.1", "2.1", "2.1", "2.1"],
          lambda r, a: [number(metric(keep(r))) for _, metric in ROWS for _, keep, _ in SUBSETS])


os.makedirs(OUT_DIR, exist_ok=True)
base = (load(os.path.join(RQ2, "results", "gen_base", SLUG, "responses.json")), float("nan"))
none = run("llama2_none_own")
probes = {(probe, w): run(cell(probe, w)) for probe, _, _, _ in PROBES for w in WEIGHTS}
metrics_plot()
answerability_plot()
tables()
