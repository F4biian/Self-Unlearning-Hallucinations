import json
import os
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS = os.path.join(CURR_DIR, "results")

PROBES = [("linear", "Linear", "#332288"), ("mlp", "MLP", "#117733"), ("mass_mean", "Mass mean", "#88CCEE"),
          ("mass_mean_whiten", "Mass mean, whitened", "#882255")]
PROBE_MODELS = [("Qwen__Qwen3-0.6B", "a) Qwen3-0.6B"), ("Qwen__Qwen3-4B", "b) Qwen3-4B")]
FAMILY_PROBE = "mass_mean_whiten"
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
KINDS = [("Base", 1, "--"), ("Instruct", 2, "-")]
SIZES = LinearSegmentedColormap.from_list("sizes", ["#88CCEE", "#332288"])

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.dpi": 150,
})


def load(probe, model):
    path = os.path.join(RESULTS, f"sep_{probe}", model, "probes.csv")
    if not os.path.exists(path):
        print(f"[plot] missing {path}")
        return None
    return pd.read_csv(path)


def best(df):
    # layer chosen on val, AUROC reported on test
    return df.loc[df["val_auroc"].idxmax()]


def parameters(model):
    with open(os.path.join(RESULTS, f"sep_{FAMILY_PROBE}", model, "model_stats.json")) as file:
        return json.load(file)["num_parameters"]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS, f"{name}.{ext}"), bbox_inches="tight")
    print(f"[plot] wrote {name}.pdf")


def grid(ax):
    ax.yaxis.grid(True, color="0.9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def probe_types():
    fig, axes = plt.subplots(1, 2, figsize=(5.76, 2.4), sharey=True)
    for ax, (model, title) in zip(axes, PROBE_MODELS):
        peaks = []
        for probe, _, colour in PROBES:
            df = load(probe, model)
            if df is None:
                continue
            ax.plot(df["layer"], df["test_auroc"], color=colour, lw=1.4, zorder=3)
            top = best(df)
            ax.plot(top["layer"], top["test_auroc"], "o", color=colour, ms=4.5, mec="white", mew=0.8, zorder=4)
            peaks.append(Line2D([], [], color=colour, marker="o", ms=4.5, mec="white", mew=0.8, ls="",
                                label=f"{top['test_auroc']:.3f}, layer {int(top['layer'])}"))
        ax.legend(handles=peaks, frameon=False, fontsize=7.5, loc="upper left", handletextpad=0.2)
        ax.set_title(title)
        ax.set_xlabel("Layer")
        grid(ax)
    axes[0].set_ylabel("Test AUROC")
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=c, lw=1.4, label=label) for _, label, c in PROBES], frameon=False,
               ncol=len(PROBES), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "separability")


def families():
    fig, axes = plt.subplots(2, 3, figsize=(5.76, 4.0), sharex=True, sharey=True)
    axes = axes.flatten()
    for k, (ax, (family, _, entries)) in enumerate(zip(axes, FAMILIES)):
        handles = []
        for i, (size, base, instruct) in enumerate(entries):
            colour = SIZES(i / max(len(entries) - 1, 1))
            for model, style in ((instruct, "-"), (base, "--")):
                df = load(FAMILY_PROBE, f"Qwen__{model}")
                if df is not None:
                    ax.plot(df["layer"] / df["layer"].max(), df["test_auroc"], color=colour, ls=style, lw=1.2, zorder=3)
            handles.append(Line2D([], [], color=colour, lw=1.2, label=size))
        ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower center", ncol=2)
        ax.set_title(f"{'abcde'[k]}) {family}")
        grid(ax)
    for ax in axes[3:5]:
        ax.set_xlabel("Relative depth")
    axes[2].tick_params(labelbottom=True)
    axes[2].set_xlabel("Relative depth")
    for ax in (axes[0], axes[3]):
        ax.set_ylabel("Test AUROC")
    axes[5].axis("off")
    axes[5].legend(handles=[Line2D([], [], color="0.4", ls=style, lw=1.2, label=kind) for kind, _, style in reversed(KINDS)],
                   frameon=False, loc="center")
    fig.tight_layout()
    save(fig, "separability_families")


def scaling():
    fig, axes = plt.subplots(1, 2, figsize=(5.76, 2.4), sharey=True)
    for ax, (kind, column, _) in zip(axes, KINDS):
        for family, colour, entries in FAMILIES:
            points = []
            for size, *models in entries:
                model = f"Qwen__{models[column - 1]}"
                df = load(FAMILY_PROBE, model)
                if df is not None:
                    points.append((parameters(model), best(df)["test_auroc"]))
            if points:
                points.sort()
                ax.plot(*zip(*points), color=colour, marker="o", ms=4, lw=1.4, zorder=3)
        ax.set_xscale("log")
        ticks = [5e8, 1e9, 2e9, 4e9, 8e9]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t / 1e9:g}B" for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Parameters")
        ax.set_title(f"{'ab'[column - 1]}) {kind}")
        grid(ax)
    axes[0].set_ylabel("Test AUROC")
    fig.tight_layout()
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ms=4, lw=1.4, label=f) for f, c, _ in FAMILIES], frameon=False,
               ncol=len(FAMILIES), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "separability_scaling")


def family_table():
    lines = [
        "\\centering",
        "\\small",
        "\\begin{tabular}{l l c S[table-format=1.3] S[table-format=1.3] c S[table-format=1.3] S[table-format=1.3]}",
        "\\toprule",
        "& & \\multicolumn{3}{c}{Base} & \\multicolumn{3}{c}{Instruct} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "{Family} & {Size} & {Layer} & {Val} & {Test} & {Layer} & {Val} & {Test} \\\\",
    ]
    for family, _, entries in FAMILIES:
        lines.append("\\midrule")
        label = family
        for size, base, instruct in entries:
            cells = []
            for model in (base, instruct):
                df = load(FAMILY_PROBE, f"Qwen__{model}")
                if df is None:
                    cells += ["{--}"] * 3
                    continue
                top = best(df)
                cells += [f"{int(top['layer'])}/{len(df)}", f"{top['val_auroc']:.3f}", f"{top['test_auroc']:.3f}"]
            lines.append(f"{label} & {size} & " + " & ".join(cells) + " \\\\")
            label = ""
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(RESULTS, "separability_families.tex"), "w") as file:
        file.write("\n".join(lines) + "\n")
    print("[plot] wrote separability_families.tex")


probe_types()
families()
scaling()
family_table()
