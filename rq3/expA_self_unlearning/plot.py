import json
import os
import re
import sys
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RQ3 = os.path.dirname(CURR_DIR)
sys.path.insert(0, RQ3)
from selflabel import sentences

RESULTS = os.path.join(RQ3, "results")
OUT_DIR = os.path.join(CURR_DIR, "results")
PREFIX = "selfloop"

SLUG = "Qwen__Qwen3.5-4B"
ARMS = [("base", "Base"), ("sft", "Round 1, SFT"), ("weighted_b1", "Round 1, own labels"),
        ("random_b1", "Round 1, random labels"), ("weighted_b1_kl", "Round 1, own labels, KL"),
        ("random_b1_kl", "Round 1, random labels, KL")]
TABLE_ARMS = ARMS[:3] + [("weighted_b0.25", "Round 1, own labels, balance 0.25")] + ARMS[3:]
UNLEARNED = ["weighted_b1", "weighted_b0.25", "random_b1", "weighted_b1_kl", "random_b1_kl"]
SETS = [("hard", "Hard prompts", "#882255"), ("plain", "Plain prompts", "#44AA99")]
LANG_GATE = 85
FADED = 0.6
ENDING = re.compile(r"[.!?\"'”’)\]}*]$")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def path(name):
    return os.path.join(RESULTS, f"gen_self_{name}", SLUG, "responses.json")


def load(name):
    if not os.path.exists(path(name)):
        print(f"[plot] missing {path(name)}")
        return []
    with open(path(name)) as file:
        responses = json.load(file)
    judged = [r for r in responses if r.get("judge")]
    if len(judged) < len(responses):
        print(f"[plot] {path(name)}: {len(responses) - len(judged)} of {len(responses)} not judged, left out")
    return judged


def raw(name):
    if not os.path.exists(path(name)):
        return []
    with open(path(name)) as file:
        return json.load(file)


def share(responses, test):
    if not responses:
        return float("nan")
    return 100 * sum(bool(test(r)) for r in responses) / len(responses)


def complete(response):
    return bool(ENDING.search(response["response"].strip()))


def halluc(responses):
    return share(responses, lambda r: r["judge"]["contains_ungrounded_claim"])


def refusal(responses):
    return share(responses, lambda r: r["judge"]["refuses_to_answer"])


def answ_acc(responses):
    return share(responses, lambda r: bool(r["judge"]["refuses_to_answer"]) != bool(r["answerable"]))


def language(responses):
    return 100 - share(responses, lambda r: r["judge"]["contains_language_error"])


def completion(responses):
    return share(responses, complete)


def length(responses):
    return sum(len(r["response"]) for r in responses) / len(responses) if responses else float("nan")


def answerable(responses):
    return [r for r in responses if r["answerable"]]


def unanswerable(responses):
    return [r for r in responses if not r["answerable"]]


def complete_only(responses):
    return [r for r in responses if complete(r)]


def degraded(responses):
    return bool(responses) and language(responses) < LANG_GATE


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
        file.write("\n".join(["\\centering"] + lines) + "\n")
    print(f"[plot] wrote {out}")


def tick_label(label):
    # round 1 only: drop the round; both rounds use the KL term: drop it; the caption names the labels
    label = label.replace("Round 1, ", "") if PREFIX == "selfloop" else label.replace(", KL", "")
    return label.replace(" labels", "").replace(", ", "\n")


def bars(ax, metric, only, digits):
    values = []
    any_faded = False
    width = 0.4
    for x, (arm, _) in enumerate(ARMS):
        for i, (key, _, colour) in enumerate(SETS):
            responses = data[arm][key]
            value = metric(only(responses))
            faded = degraded(only(responses))
            any_faded = any_faded or faded
            position = x + (i - 0.5) * width
            ax.bar(position, value, width=width, color=colour, alpha=FADED if faded else 1.0,
                   hatch="///" if faded else None, edgecolor="white", linewidth=0, zorder=3)
            ax.annotate("100" if digits == 1 and value >= 99.95 else number(value, digits), (position, value), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=5.5, color="0.3")
            values.append(value)
    values = [v for v in values if v == v]
    low, high = min(values), max(values)
    bottom = 0
    if low / high > 0.6:
        bottom = low - 1.5 * max(high - low, 0.02 * high)
    ax.set_ylim(bottom, high + 0.22 * (high - bottom))
    ax.axvline(0.5, color="0.5", ls=":", lw=1.0, zorder=1)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([tick_label(label) for _, label in ARMS], fontsize=8, linespacing=0.95)
    ax.tick_params(axis="x", pad=2)
    ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    return any_faded


def legend(fig, any_faded):
    handles = [Patch(facecolor=colour, label=label) for _, label, colour in SETS]
    if any_faded:
        handles.append(Patch(facecolor="0.8", hatch="///", edgecolor="white", label=f"Language quality $<$ {LANG_GATE}%"))
    fig.legend(handles=handles, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles))


PANELS = [("Hallucination rate (%)", halluc, 1), ("Answerability accuracy (%)", answ_acc, 1),
          ("Refusal rate (%)", refusal, 1), ("Language quality (%)", language, 1),
          ("Completion rate (%)", completion, 1), ("Response length (characters)", length, 0)]


def metrics_plot(name, panels, only, rows, cols, size):
    fig, axs = plt.subplots(rows, cols, figsize=size, squeeze=False)
    letters = iter("abcdef")
    any_faded = False
    for ax, (title, metric, digits) in zip(axs.flat, panels):
        any_faded = bars(ax, metric, only, digits) or any_faded
        ax.set_title(f"{next(letters)}) {title}")
    fig.tight_layout()
    legend(fig, any_faded)
    save(fig, name)


def metrics_table():
    lines = [
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{l l " + " ".join(["S[table-format=2.1]"] * 7) + " S[table-format=3.1] S[table-format=3.1] S[table-format=4.0]}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Hallucination} & \\multicolumn{3}{c}{Refusal} & & & & \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "{Prompts} & {Model} & {All} & {Ans.} & {Unans.} & {All} & {Ans.} & {Unans.} & {Acc.} & {Lang.} & {Compl.} & {Chars} \\\\",
    ]
    for subset, only in [("All responses", lambda r: r), ("Complete responses only", complete_only)]:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{12}}{{l}}{{\\textit{{{subset}}}}} \\\\")
        for k, (key, label, _) in enumerate(SETS):
            if k > 0:
                lines.append("\\addlinespace")
            first = label.split()[0]
            for arm, arm_label in TABLE_ARMS:
                responses = data[arm][key]
                r = only(responses)
                done = "{--}" if only is complete_only else number(completion(responses))
                cells = [number(halluc(r)), number(halluc(answerable(r))), number(halluc(unanswerable(r))),
                         number(refusal(r)), number(refusal(answerable(r))), number(refusal(unanswerable(r))),
                         number(answ_acc(r)), number(language(r)), done, number(length(r), 0)]
                shade = "\\rowcolor{gray!15} " if degraded(r) else ""
                lines.append(f"{shade}{first} & {arm_label.replace(', balance', ',')} & " + " & ".join(cells) + " \\\\")
                first = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table(f"{PREFIX}_metrics", lines)


def cut_base(cell):
    base = {r["i"]: r for r in raw("base_hard")}
    out = []
    for r in raw(f"{cell}_hard"):
        if r["i"] not in base:
            continue
        text = base[r["i"]]["response"]
        ends = [end for _, end in sentences(text)] or [len(text)]
        end = min(ends, key=lambda e: abs(e - len(r["response"])))
        out.append({"i": r["i"], "user_prompt_index": r["user_prompt_index"], "answerable": r["answerable"],
                    "prompt_messages": base[r["i"]]["prompt_messages"], "response": text[:end].rstrip()})
    name = f"base_hard_cut_{cell}"
    os.makedirs(os.path.dirname(path(name)), exist_ok=True)
    with open(path(name), "w") as file:
        json.dump(out, file, indent=4, ensure_ascii=False)
    print(f"[plot] wrote {path(name)}: judge it, then run plot.py again")


def matched():
    base = {r["i"]: r for r in data["base"]["hard"]}
    out = {}
    for cell in UNLEARNED:
        model = {r["i"]: r for r in data[cell]["hard"] if r["i"] in base}
        if not model:
            continue
        name = f"base_hard_cut_{cell}"
        wanted = {r["i"] for r in raw(f"{cell}_hard")} & {r["i"] for r in raw("base_hard")}
        if {r["i"] for r in raw(name)} != wanted:
            cut_base(cell)
            continue
        cut = {r["i"]: r for r in load(name)}
        if cut:
            out[cell] = (base, cut, model)
    return out


SUBSETS = [("All", lambda r: True), ("Complete", complete), ("Stopped", lambda r: not complete(r))]


def rates(base, cut, model, keep):
    ids = [i for i in model if i in cut and keep(model[i])]
    return len(ids), [halluc([rs[i] for i in ids]) for rs in (base, cut, model)]


def lengths(base, cut, model, keep):
    ids = [i for i in model if i in cut and keep(model[i])]
    return [length([rs[i] for i in ids]) for rs in (base, cut, model)]


def relative_drop(values):
    return 100 * (values[1] - values[2]) / values[1] if values[1] else float("nan")


def cut_table(pairs):
    lines = [
        "\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{l l S[table-format=3.0] S[table-format=2.1] S[table-format=2.1] S[table-format=2.1] S[table-format=-2.1] S[table-format=-2.1] S[table-format=4.0] S[table-format=4.0]}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{Hallucination rate (\\%)} & \\multicolumn{2}{c}{Change} & \\multicolumn{2}{c}{Length} \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10}",
        "{Model} & {Responses} & {Prompts} & {Base} & {Base, cut} & {Model} & {pp} & {\\%} & {Base, cut} & {Model} \\\\",
    ]
    for cell, (base, cut, model) in pairs.items():
        lines.append("\\midrule")
        label = dict(TABLE_ARMS)[cell].replace(", balance", ",")
        for subset, keep in SUBSETS:
            n, values = rates(base, cut, model, keep)
            chars = [number(v, 0) for v in lengths(base, cut, model, keep)[1:]]
            cells = [number(v) for v in values] + [number(values[2] - values[1]), number(-relative_drop(values))] + chars
            lines.append(f"{label} & {subset} & {n} & " + " & ".join(cells) + " \\\\")
            label = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table(f"{PREFIX}_cut_base", lines)


TYPES = [("Answ.", True), ("Unans.", False)]


def cut_types_table(pairs):
    lines = [
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{2.2pt}",
        "\\begin{tabular}{l l l S[table-format=3.0] S[table-format=2.1] S[table-format=2.1] S[table-format=2.1] S[table-format=-2.1] S[table-format=-2.1] S[table-format=4.0] S[table-format=4.0]}",
        "\\toprule",
        " & & & & \\multicolumn{3}{c}{Hallucination rate (\\%)} & \\multicolumn{2}{c}{Change} & \\multicolumn{2}{c}{Length} \\\\",
        "\\cmidrule(lr){5-7} \\cmidrule(lr){8-9} \\cmidrule(lr){10-11}",
        "{Model} & {Type} & {Responses} & {Prompts} & {Base} & {Base, cut} & {Model} & {pp} & {\\%} & {Base, cut} & {Model} \\\\",
    ]
    for cell, (base, cut, model) in pairs.items():
        lines.append("\\midrule")
        label = dict(TABLE_ARMS)[cell].replace(", balance", ",")
        for kind, answerable_prompt in TYPES:
            for subset, keep in SUBSETS[:2]:
                def keep_type(r, keep=keep, answerable_prompt=answerable_prompt):
                    return r["answerable"] == answerable_prompt and keep(r)
                n, values = rates(base, cut, model, keep_type)
                chars = [number(v, 0) for v in lengths(base, cut, model, keep_type)[1:]]
                cells = [number(v) for v in values] + [number(values[2] - values[1]), number(-relative_drop(values))] + chars
                lines.append(f"{label} & {kind if subset == 'All' else ''} & {subset} & {n} & " + " & ".join(cells) + " \\\\")
                label = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    write_table(f"{PREFIX}_cut_base_types", lines)


MODELS = [("weighted_b1", "Round 1, own labels", "#882255"), ("random_b1", "Round 1, random labels", "#88CCEE"),
          ("weighted_b1_kl", "Round 1, own labels, KL", "#CC6677"), ("random_b1_kl", "Round 1, random labels, KL", "#DDCC77")]
BASES = [("Base model, full responses", "0.8"), ("Base model, cut to the model's length", "0.5")]


def inside(ax, position, value, fill):
    ax.annotate(number(value), (position, value), xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                fontsize=7.5, color="0.2" if sum(to_rgb(fill)) > 2.0 else "white")


def matched_plot(pairs):
    models = [m for m in MODELS if m[0] in pairs]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(5.76, 2.5))
    width = 0.36
    full = rates(*pairs[models[0][0]], SUBSETS[0][1])[1][0]
    ax.bar(0, full, width=width, color=BASES[0][1], zorder=3)
    inside(ax, 0, full, BASES[0][1])
    ax.axvline(0.6, color="0.5", ls=":", lw=1.0, zorder=1)
    for x, (cell, _, colour) in enumerate(models, start=1):
        values = rates(*pairs[cell], SUBSETS[0][1])[1]
        cut, model = values[1], values[2]
        ax.bar(x - width / 2, cut, width=width, color=BASES[1][1], zorder=3)
        ax.bar(x + width / 2, model, width=width, color=colour, zorder=3)
        inside(ax, x - width / 2, cut, BASES[1][1])
        inside(ax, x + width / 2, model, colour)
        arrow = x + width / 2 if model <= cut else x + width + 0.04
        ax.hlines(cut, x - width, max(x + width, arrow), colors="0.25", linestyles="--", lw=0.8, zorder=4)
        ax.annotate("", xy=(arrow, model), xytext=(arrow, cut),
                    arrowprops={"arrowstyle": "-|>", "color": "0.25", "lw": 0.9, "shrinkA": 0, "shrinkB": 0}, zorder=5)
        change = round(-relative_drop(values), 1) or 0.0
        ax.annotate(f"{change:+.1f}%".replace("-", "\u2212"), (arrow, max(cut, model)), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color="0.15")
    ax.set_xticks(range(len(models) + 1))
    ax.set_xticklabels(["Base"] + [label.replace(", ", "\n", 1) for _, label, _ in models], fontsize=8)
    ax.set_xlim(-0.5, len(models) + 0.5)
    ax.set_ylabel("Hallucination rate (%)")
    ax.set_ylim(0, max([full] + [v for c, _, _ in models for v in rates(*pairs[c], SUBSETS[0][1])[1]]) * 1.15)
    ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()
    handles = [Patch(facecolor=fill, label=label) for label, fill in BASES] + [Patch(facecolor=c, label=label) for _, label, c in models]
    fig.legend(handles=handles, frameon=False, ncol=min(len(handles), 3), loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    save(fig, f"{PREFIX}_length_matched")


def common(pairs):
    ids = {}
    for key, _, _ in SETS:
        judged = [{r["i"] for r in data[arm][key]} for arm, _ in TABLE_ARMS if data[arm][key]]
        ids[key] = set.intersection(*judged) if judged else set()
    for _, cut, _ in pairs.values():
        ids["hard"] &= set(cut)
    for arm, _ in TABLE_ARMS:
        for key, _, _ in SETS:
            data[arm][key] = [r for r in data[arm][key] if r["i"] in ids[key]]
    for cell, triple in pairs.items():
        pairs[cell] = tuple({i: r for i, r in d.items() if i in ids["hard"]} for d in triple)
    print(f"[plot] every model on the same prompts: {len(ids['hard'])} hard, {len(ids['plain'])} plain")


def main():
    global data, ARMS, TABLE_ARMS
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {arm: {key: load(f"{arm}_{key}") for key, _, _ in SETS} for arm, _ in TABLE_ARMS}
    ARMS = [(arm, label) for arm, label in ARMS if any(data[arm].values())]
    TABLE_ARMS = [(arm, label) for arm, label in TABLE_ARMS if any(data[arm].values())]
    pairs = matched()
    common(pairs)
    metrics_plot(f"{PREFIX}_metrics", PANELS, lambda r: r, 3, 2, (5.76, 5.6))
    metrics_table()
    cut_table(pairs)
    cut_types_table(pairs)
    matched_plot(pairs)


if __name__ == "__main__":
    main()
