import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS = os.path.join(CURR_DIR, "results")
PROBES = os.path.join(os.path.dirname(CURR_DIR), "rq1_1", "results", "sep_mass_mean_whiten")

# (size, base, instruct); from Qwen3 on the plain name is the instruct model and "-Base" the base model
FAMILIES = [
    ("Qwen1.5", "#88CCEE", [("0.5B", "Qwen1.5-0.5B", "Qwen1.5-0.5B-Chat"), ("1.8B", "Qwen1.5-1.8B", "Qwen1.5-1.8B-Chat"),
                            ("4B", "Qwen1.5-4B", "Qwen1.5-4B-Chat"), ("7B", "Qwen1.5-7B", "Qwen1.5-7B-Chat")]),
    ("Qwen2", "#44AA99", [("0.5B", "Qwen2-0.5B", "Qwen2-0.5B-Instruct"), ("1.5B", "Qwen2-1.5B", "Qwen2-1.5B-Instruct"),
                          ("7B", "Qwen2-7B", "Qwen2-7B-Instruct")]),
    ("Qwen2.5", "#DDCC77", [("0.5B", "Qwen2.5-0.5B", "Qwen2.5-0.5B-Instruct"), ("1.5B", "Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct"),
                            ("3B", "Qwen2.5-3B", "Qwen2.5-3B-Instruct"), ("7B", "Qwen2.5-7B", "Qwen2.5-7B-Instruct")]),
    ("Qwen3", "#CC6677", [("0.6B", "Qwen3-0.6B-Base", "Qwen3-0.6B"), ("1.7B", "Qwen3-1.7B-Base", "Qwen3-1.7B"),
                          ("4B", "Qwen3-4B-Base", "Qwen3-4B"), ("8B", "Qwen3-8B-Base", "Qwen3-8B")]),
    ("Qwen3.5", "#882255", [("0.8B", "Qwen3.5-0.8B-Base", "Qwen3.5-0.8B"), ("2B", "Qwen3.5-2B-Base", "Qwen3.5-2B"),
                            ("4B", "Qwen3.5-4B-Base", "Qwen3.5-4B"), ("9B", "Qwen3.5-9B-Base", "Qwen3.5-9B")]),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def rate(model):
    path = os.path.join(RESULTS, f"Qwen__{model}", "rate.json")
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return None
    with open(path) as file:
        return json.load(file)


def auroc(model):
    df = pd.read_csv(os.path.join(PROBES, f"Qwen__{model}", "probes.csv"))
    # layer chosen on val, AUROC on test
    return df.loc[df["val_auroc"].idxmax(), "test_auroc"]


def parameters(model):
    with open(os.path.join(PROBES, f"Qwen__{model}", "model_stats.json")) as file:
        return json.load(file)["num_parameters"]


def models():
    rows = []
    for family, colour, entries in FAMILIES:
        for size, base, instruct in entries:
            for model, kind in ((base, "Base"), (instruct, "Instruct")):
                result = rate(model)
                if result is not None:
                    rows.append({**result, "family": family, "colour": colour, "size": size, "model": model, "kind": kind,
                                 "auroc": auroc(model), "parameters": parameters(model)})
    return pd.DataFrame(rows)


def partial_spearman(x, y, control):
    # Spearman with the control held fixed: rank everything, remove the control's ranks from both linearly
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, control))
    residual = lambda r: r - np.polyval(np.polyfit(rz, r, 1), rz)
    ex, ey = residual(rx), residual(ry)
    rho = np.corrcoef(ex, ey)[0, 1]
    dof = len(x) - 3
    p = 2 * stats.t.sf(abs(rho) * np.sqrt(dof / (1 - rho ** 2)), dof)
    return rho, p, ex, ey


def rho_text(rho):
    return f"{rho:.2f}".replace("-", "\u2212")


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def scatter(ax, df, x, y):
    for _, row in df.iterrows():
        filled = row["kind"] == "Instruct"
        ax.plot(x[row.name], y[row.name], "o", ms=5, color=row["colour"], mfc=row["colour"] if filled else "white",
                mew=1.2, zorder=3)
    ax.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def correlation_plot(df):
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.76, 2.6))
    rate_pct = 100 * df["hallucination_rate"]
    scatter(left, df, df["auroc"], rate_pct)
    rho, p = stats.spearmanr(df["auroc"], df["hallucination_rate"])
    left.set_title(f"a) Raw: $\\rho$ = {rho_text(rho)}, {p_text(p)}")
    left.set_xlabel("Test AUROC")
    left.set_ylabel("Hallucination rate (%)")

    rho, p, ex, ey = partial_spearman(df["auroc"].values, df["hallucination_rate"].values, np.log(df["parameters"].values))
    scatter(right, df, pd.Series(ex, index=df.index), pd.Series(ey, index=df.index))
    right.set_title(f"b) Size held fixed: $\\rho$ = {rho_text(rho)}, {p_text(p)}")
    right.set_xlabel("Test AUROC rank, residual")
    right.set_ylabel("Hallucination rate rank, residual")
    fig.tight_layout()
    handles = [Line2D([], [], ls="", marker="o", ms=5, color=c, label=f) for f, c, _ in FAMILIES]
    handles += [Line2D([], [], ls="", marker="o", ms=5, color="0.4", label="Instruct"),
                Line2D([], [], ls="", marker="o", ms=5, color="0.4", mfc="white", mew=1.2, label="Base")]
    fig.legend(handles=handles, frameon=False, ncol=len(handles), loc="lower center", bbox_to_anchor=(0.5, 1.0),
               fontsize=8, handletextpad=0.1, columnspacing=1.0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS, f"correlation.{ext}"), bbox_inches="tight")
    print("[plot] wrote correlation.pdf")


def rate_table(df):
    columns = ["hallucination_rate", "hallucination_rate_answerable", "hallucination_rate_unanswerable"]
    lines = [
        "\\centering",
        "\\small",
        "\\begin{tabular}{l l " + " ".join(["S[table-format=2.1]"] * 6) + "}",
        "\\toprule",
        "& & \\multicolumn{3}{c}{Base} & \\multicolumn{3}{c}{Instruct} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "{Family} & {Size} & {All} & {Answ.} & {Unansw.} & {All} & {Answ.} & {Unansw.} \\\\",
    ]
    for family, _, entries in FAMILIES:
        lines.append("\\midrule")
        label = family
        for size, base, instruct in entries:
            cells = []
            for model in (base, instruct):
                row = df[df["model"] == model]
                cells += [f"{100 * row.iloc[0][c]:.1f}" for c in columns] if len(row) else ["{--}"] * 3
            lines.append(f"{label} & {size} & " + " & ".join(cells) + " \\\\")
            label = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(RESULTS, "hallucination_rates.tex"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print("[plot] wrote hallucination_rates.tex")


df = models()
correlation_plot(df)
rate_table(df)
