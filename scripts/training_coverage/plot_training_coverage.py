"""Plot training coverage from the two aggregate CSVs (Python 3, Matplotlib).

Usage: python plot_training_coverage.py --input RESULTS_DIR --output FIGURE_DIR
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ARMS = ("B0", "M0")
CORPORA = ("CREMA-D", "RAVDESS", "EmotionTalk")
COMMON = "common_checkpoint"
FULL = "full_schedule"
COLORS = {"B0": "#9a4d13", "M0": "#006a86"}
MARKERS = {"B0": "s", "M0": "o"}
LABELS = {"B0": "Permanent gap (B0)", "M0": "Full audio available, deletion matched (M0)"}
NOTE = "Source: deterministic mask schedules reconstructed after fitting."


def read_table(path, per_position):
    rows = {}
    names = {s.lower().replace("-", ""): s for s in CORPORA}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["window"] not in (COMMON, FULL):
                continue
            corpus = names[row["corpus"].lower().replace("-", "")]
            key = (corpus, int(row["seed"]), row["arm"], row["window"])
            if per_position:
                key += (int(row["position"]),)
            if key in rows:
                raise ValueError(f"{path}: duplicate row {key}")
            rows[key] = row
    return rows


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    ax.spines["bottom"].set_color("#9aa4a9")


def marker_settings(arm):
    return dict(marker=MARKERS[arm], color=COLORS[arm],
                markerfacecolor="white" if arm == "B0" else COLORS[arm],
                markeredgewidth=1.5, markersize=7 if arm == "B0" else 5)


def draw_legend(fig, y):
    handles = [Line2D([], [], linestyle="none", label=LABELS[arm], **marker_settings(arm))
               for arm in ARMS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, y), ncol=2,
               frameon=False, columnspacing=2, handletextpad=0.3, borderaxespad=0)


def save(fig, directory, name):
    for suffix in ("png", "pdf"):
        options = {"dpi": 320} if suffix == "png" else {
            "metadata": {"CreationDate": None, "ModDate": None}}
        fig.savefig(directory / f"{name}.{suffix}", facecolor="white", **options)
    plt.close(fig)


def paired_figure(table, seeds, out):
    fig, ax = plt.subplots(figsize=(8.2, 5.5))
    fig.subplots_adjust(left=0.33, right=0.965, top=0.76, bottom=0.20)
    ys, labels = [], []
    for i, corpus in enumerate(CORPORA):
        for j, seed in enumerate(seeds[corpus]):
            y = (2 - i) * 3.8 + 2 - j
            a, b = [table[corpus, seed, arm, COMMON] for arm in ARMS]
            if a["epochs"] != b["epochs"] or a["n"] != b["n"]:
                raise ValueError(f"Unmatched horizon or recording population: {corpus}, {seed}")
            values = [float(row["mean_unique"]) for row in (a, b)]
            if not all(0 <= value <= 8 for value in values):
                raise ValueError(f"Invalid mean distinct positions: {values}")
            ys.append(y)
            labels.append(f"{seed}    {int(a['epochs']):>2}")
            ax.plot(values, [y, y], color="#838c92", lw=1.5)
            for arm, value in zip(ARMS, values):
                ax.plot(value, y, linestyle="none", **marker_settings(arm))
        ax.text(-0.47, (2-i)*3.8+1, corpus, transform=ax.get_yaxis_transform(),
                va="center", weight="bold", fontsize=10)
    ax.set(xlim=(-0.15, 8.18), ylim=(-0.65,10.3), xticks=range(9), yticks=ys,
           yticklabels=labels, xlabel="Mean distinct audio positions heard per training recording (of 8)")
    for label in ax.get_yticklabels():
        label.set_fontfamily("DejaVu Sans Mono")
    ax.grid(axis="x", color="#dfe4e6", lw=0.65)
    style_axis(ax)
    ax.text(-0.47, 1.015, "Corpus", transform=ax.transAxes, fontsize=9, color="#47545b")
    ax.text(-0.015, 1.015, "Seed     Epochs", transform=ax.transAxes,
            ha="right", fontsize=9, color="#47545b")
    fig.text(0.034, 0.96, "Distinct positions heard at a matched training horizon",
             va="top", fontsize=14, weight="bold")
    draw_legend(fig, 0.895)
    fig.text(0.034, 0.066, "Epochs = earlier of the two selected checkpoints for each seed. "
             "Each recording has eight positions.", fontsize=8)
    fig.text(0.034, 0.032, NOTE, fontsize=8, color="#47545b")
    save(fig, out, "coverage_by_seed")


def position_figure(table, summary, seeds, out):
    fig, axes = plt.subplots(3, 2, sharex=True, sharey=True, figsize=(8.2, 6.7))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.793, bottom=0.155, hspace=0.27, wspace=0.12)
    titles = ("Common checkpoint horizon", "Full 24-epoch training schedule")
    for i, corpus in enumerate(CORPORA):
        for j, window in enumerate((COMMON, FULL)):
            ax = axes[i,j]
            if i == 0:
                ax.set_title(titles[j], fontsize=10, fontweight="bold", pad=8)
            if j == 0:
                ax.text(-0.26,0.5,corpus, transform=ax.transAxes, ha="center", va="center",
                        rotation=90, fontweight="bold", fontsize=10)
            for arm in ARMS:
                values = []
                for pos in range(1, 9):
                    rates = []
                    for seed in seeds[corpus]:
                        row = table[corpus,seed,arm,window,pos]
                        ref = summary[corpus,seed,arm,window]
                        if row["n"] != ref["n"] or row["epochs"] != ref["epochs"]:
                            raise ValueError(f"Position/summary mismatch: {corpus}, {seed}, {pos}")
                        if window == FULL and int(row["epochs"]) != 24:
                            raise ValueError(f"Unexpected full-schedule horizon: {row['epochs']}")
                        rate = float(row["pct_ever"])
                        if not 0 <= rate <= 100:
                            raise ValueError(f"Invalid percentage at {corpus}, {seed}, {pos}: {rate}")
                        rates.append(rate)
                    values.append(sum(rates)/len(rates))
                ax.plot(range(1,9), values, linestyle="--" if arm=="B0" else "-",
                        lw=1.3, **marker_settings(arm))
            ax.set(xticks=range(1,9), yticks=(0,25,50,75,100), ylim=(-4,106), xlim=(0.73,8.27))
            ax.grid(axis="y", color="#dfe4e6", lw=0.65)
            style_axis(ax)
    fig.text(0.034, 0.965, "Recordings that exposed each position at least once",
             va="top", fontsize=14, weight="bold")
    draw_legend(fig, 0.912)
    fig.text(0.018, 0.47, "Training recordings (%)", ha="center", va="center", rotation=90)
    fig.text(0.565, 0.091, "Position in original recording", ha="center")
    fig.text(0.034, 0.055, "Each point averages three seed-specific percentages with equal weight. "
             "The common horizon is specific to each pair.", fontsize=8)
    fig.text(0.034, 0.029, NOTE, fontsize=8, color="#47545b")
    save(fig, out, "coverage_by_position")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = read_table(args.input/"by_seed.csv", False)
    position = read_table(args.input/"by_position.csv", True)
    seeds = {c: sorted({s for corpus,s,arm,w in summary if corpus==c}) for c in CORPORA}
    if any(len(v) != 3 for v in seeds.values()):
        raise ValueError(f"Expected three seed pairs per corpus, found {seeds}")
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":9, "axes.labelsize":9,
                         "xtick.labelsize":8, "ytick.labelsize":8, "pdf.fonttype":42,
                         "text.color":"#243039", "axes.labelcolor":"#243039"}):
        paired_figure(summary, seeds, args.output)
        position_figure(position, summary, seeds, args.output)


if __name__ == "__main__":
    main()
