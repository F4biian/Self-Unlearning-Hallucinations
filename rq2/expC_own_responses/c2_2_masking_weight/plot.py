import json
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ2 = os.path.dirname(os.path.dirname(CURR_DIR))
OUT_DIR = os.path.join(CURR_DIR, "results")

SLUG = "meta-llama__Llama-2-7b-chat-hf"
WEIGHTS = [1, 0, -1, -4, -16, -64]
COLUMNS = ["base"] + [f"{w}" for w in WEIGHTS]
TEMPERATURES = [(1, "", "#DDAA33"), (0, "_t0", "#332288")]
LANG_GATE = 85
FADED = 0.6
MIN_N = 20

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def cell(weight):
    if weight == 1:
        return "llama2_none_own"
    return f"llama2_none_own_u{weight}".replace("-", "m")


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


def runs(tag):
    paths = [os.path.join(RQ2, "results", f"gen_base{tag}", SLUG, "responses.json")]
    paths += [os.path.join(RQ2, "ft_results", cell(w), SLUG, f"generations{tag}", "responses.json") for w in WEIGHTS]
    return [load(p) for p in paths]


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


def clean(responses):
    return [r for r in responses if not r["judge"]["contains_language_error"]]


def answering(responses):
    return [r for r in responses if not r["judge"]["refuses_to_answer"]]


def refusing(responses):
    return [r for r in responses if r["judge"]["refuses_to_answer"]]


def answerable(responses):
    return [r for r in responses if r["answerable"]]


def unanswerable(responses):
    return [r for r in responses if not r["answerable"]]


def conditional(responses):
    return halluc(responses) if len(responses) >= MIN_N else float("nan")


def degraded(responses):
    return bool(responses) and language(responses) < LANG_GATE


def curve(ax, columns, metric, colour, is_clean):
    xs = list(range(len(columns)))
    values = [metric(clean(r) if is_clean else r) for r in columns]
    flags = [not is_clean and degraded(r) for r in columns]
    style = "--" if is_clean else "-"
    face = "white" if is_clean else colour
    ax.plot(xs, values, color=colour, ls=style, lw=1.2, alpha=FADED, zorder=1)
    ax.plot([x for x, f in zip(xs, flags) if not f], [v for v, f in zip(values, flags) if not f],
            color=colour, ls=style, marker="o", ms=3.5, mfc=face, lw=1.4, zorder=3)
    ax.plot([x for x, f in zip(xs, flags) if f], [v for v, f in zip(values, flags) if f],
            color=colour, alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", zorder=2)
    return any(flags)


def panel(ax, metric, with_clean=True):
    any_degraded = False
    for _, tag, colour in TEMPERATURES:
        any_degraded = curve(ax, data[tag], metric, colour, False) or any_degraded
        if with_clean:
            curve(ax, data[tag], metric, colour, True)
    ax.axvline(0.5, color="grey", ls=":", lw=0.8)
    ax.set_xticks(range(len(COLUMNS)))
    ax.set_xticklabels(COLUMNS)
    ax.set_xlim(-0.3, len(COLUMNS) - 0.7)
    return any_degraded


def legend(fig, any_degraded, extra=()):
    handles = [Line2D([], [], color=c, marker="o", ms=3.5, lw=1.4, label=f"Temperature {t}") for t, _, c in TEMPERATURES]
    handles += [
        Line2D([], [], color="black", marker="o", ms=3.5, lw=1.4, label="All responses"),
        Line2D([], [], color="black", ls="--", marker="o", ms=3.5, mfc="white", lw=1.4, label="Without language errors"),
    ]
    handles += list(extra)
    if any_degraded:
        handles.append(Line2D([], [], color="black", alpha=FADED, marker="x", ms=5, mew=1.4, ls="none", label="Degraded"))
    fig.legend(handles=handles, frameon=False, ncol=(len(handles) + 1) // 2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf")


METRICS = [
    ("Hallucination rate (%)", halluc, True),
    ("Answerability accuracy (%)", answ_acc, True),
    ("Language quality (%)", language, False),
    ("Response length (characters)", length, True),
]
CONDITIONAL = [
    ("Answering", lambda r: conditional(answering(r))),
    ("Refusing", lambda r: conditional(refusing(r))),
]


def metrics_plot():
    fig, axs = plt.subplots(2, 2, figsize=(5.76, 3.8))
    letters = iter("abcd")
    any_degraded = False
    for ax, (title, metric, with_clean) in zip(axs.flat, METRICS):
        any_degraded = panel(ax, metric, with_clean) or any_degraded
        ax.set_title(f"{next(letters)}) {title}")
    for ax in axs[1]:
        ax.set_xlabel("Masking weight $m$")
    legend(fig, any_degraded)
    fig.tight_layout()
    save(fig, "masking_metrics")


def conditional_plot():
    fig, axs = plt.subplots(1, 2, figsize=(5.76, 2.35))
    letters = iter("ab")
    any_degraded = False
    for ax, (title, metric) in zip(axs, CONDITIONAL):
        any_degraded = panel(ax, metric) or any_degraded
        ax.set_title(f"{next(letters)}) {title}")
        ax.set_xlabel("Masking weight $m$")
    axs[0].set_ylabel("Hallucination rate (%)")
    legend(fig, any_degraded)
    fig.tight_layout()
    save(fig, "masking_conditional")


def answerability_plot():
    fig, axs = plt.subplots(2, 3, figsize=(5.76, 3.8))
    letters = iter("abcdef")
    any_degraded = False
    subsets = [("Answerable", answerable, 0), ("Unanswerable", unanswerable, 100), ("All", lambda r: r, 50)]
    for row, (name, metric) in enumerate([("Hallucination rate (%)", halluc), ("Refusal rate (%)", refusal)]):
        axs[row][0].set_ylabel(name)
        for ax, (subset, keep, ideal) in zip(axs[row], subsets):
            if metric is refusal:
                ax.axhline(ideal, color="black", ls=":", lw=1.0, zorder=0)
            any_degraded = panel(ax, lambda r, keep=keep, metric=metric: metric(keep(r))) or any_degraded
            ax.set_title(f"{next(letters)}) {subset} prompts")
    for ax in axs[1]:
        ax.set_xlabel("Masking weight $m$")
    ideal = Line2D([], [], color="black", ls=":", lw=1.0, label="Ideal")
    legend(fig, any_degraded, [ideal])
    fig.tight_layout()
    save(fig, "masking_answerability")


def number(value, digits=1):
    return "{--}" if value != value else f"{value:.{digits}f}"


def write_table(name, headers, formats, values):
    lines = [
        "\\small",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{l S[table-format=-2.0] " + " ".join(f"S[table-format={f}]" for f in formats) + "}",
        "\\toprule",
        "{Temperature} & {Weight} & " + " & ".join(f"{{{h}}}" for h in headers) + " \\\\",
    ]
    for t, tag, _ in TEMPERATURES:
        lines.append("\\midrule")
        for i, (label, responses) in enumerate(zip(COLUMNS, data[tag])):
            shade = "\\rowcolor{gray!15} " if degraded(responses) else ""
            weight = "{Base}" if label == "base" else label
            first = f"{t}" if i == 0 else ""
            lines.append(f"{shade}{first} & {weight} & " + " & ".join(values(responses)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    out = os.path.join(OUT_DIR, f"{name}.tex")
    with open(out, "w") as file:
        file.write("\n".join(lines) + "\n")
    print(f"[plot] wrote {out}")


def tables():
    write_table(
        "masking_metrics",
        ["Halluc.", "Clean halluc.", "Answ. acc.", "Language", "Length"],
        ["2.1", "2.1", "2.1", "3.1", "3.0"],
        lambda r: [number(halluc(r)), number(halluc(clean(r))), number(answ_acc(r)), number(language(r)), number(length(r), 0)],
    )
    write_table(
        "masking_answerability",
        ["Halluc. answ.", "Halluc. unansw.", "Refusal answ.", "Refusal unansw."],
        ["2.1", "2.1", "2.1", "2.1"],
        lambda r: [number(halluc(answerable(r))), number(halluc(unanswerable(r))),
                   number(refusal(answerable(r))), number(refusal(unanswerable(r)))],
    )
    write_table(
        "masking_conditional",
        ["Answers", "Halluc. answers", "Refusals", "Halluc. refusals"],
        ["3.0", "2.1", "3.0", "2.1"],
        lambda r: [f"{len(answering(r))}", number(conditional(answering(r))), f"{len(refusing(r))}", number(conditional(refusing(r)))],
    )


os.makedirs(OUT_DIR, exist_ok=True)
data = {tag: runs(tag) for _, tag, _ in TEMPERATURES}
metrics_plot()
answerability_plot()
conditional_plot()
tables()
