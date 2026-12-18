"""Redraws the 2x2 figure of the paper (logical error rate per round vs physical error rate) from sinter CSV files.

Panels: (a) H gate, (b) XY gate, (c) S gate, each against the memory; (d) H gate with the unrotated surface code (SC)
gadget against the Bacon-Shor (BS) gadget. Distances d = 4, 5, 7 (La-cross n = 6, 8, 11).

The data are not part of this repository: generate them first with the mains (or the paper sources), see README.md
and SAMPLING.md. Every series is read from a glob pattern with a {d} placeholder; the defaults are the file names
written by the mains with the default order "paper", launched from the repository root, and by the Bacon-Shor source
launched from bacon_shor/. All the CSV files of a series are summed point by point (same d, same p), as in the paper.

Usage (from the repository root):
    python plot_paper_figure.py
    python plot_paper_figure.py --S "other/logs/data_d{d}/*.csv" --out my_figure
"""
import argparse
import csv
import glob
import json
import math
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.legend_handler import HandlerTuple    # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

DS = [4, 5, 7]
IDX = {d: i for i, d in enumerate(DS)}
SHADES = np.linspace(0.5, 0.9, len(DS))
P_GRID = np.logspace(-4, -2, 14)


def pkey(p):
    """Rounds p to 8 significant digits, so that the same grid point written with different last bits is one key."""
    return float(f"{p:.7e}") if p > 0 else p


EXCLUDED = {(5, pkey(P_GRID[2]))}     # point not shown in the paper figure: d = 5, p index 2


def aggregate(pattern):
    """Sums shots and errors of all the CSV files matching pattern (one per d), per (d, p)."""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in DS:
        for path in glob.glob(pattern.format(d=d)):
            with open(path) as fh:
                reader = csv.DictReader(fh)
                reader.fieldnames = [k.strip() for k in reader.fieldnames]
                for row in reader:
                    p = pkey(float(json.loads(row["json_metadata"].strip())["p"]))
                    out[d][p][0] += int(row["shots"].strip())
                    out[d][p][1] += int(row["errors"].strip())
    return out


def curve(data, d):
    """Points (p, logical error rate per round, error bar) of distance d; points without errors are skipped."""
    xs, ys, es = [], [], []
    for p in sorted(data[d]):
        if (d, p) in EXCLUDED:
            continue
        shots, errors = data[d][p]
        if shots == 0 or errors == 0:
            continue
        pl = errors / shots
        xs.append(p)
        ys.append(1 - (1 - pl) ** (1.0 / d))                                       # per round, d rounds
        es.append(math.sqrt(pl * (1 - pl) / shots) * (1.0 / d) * (1 - pl) ** (1.0 / d - 1))
    return xs, ys, es


def color(colors, d):
    """Color of distance d: from a list or from a colormap."""
    return colors[IDX[d]] if isinstance(colors, list) else colors(SHADES[IDX[d]])


def draw(ax, title, series, tag, on_top=0):
    """Draws two series (name, data, colors, marker, linestyle) on one panel, series[on_top] above the other."""
    for k, (name, data, colors, marker, style) in enumerate(series):
        for d in DS:
            x, y, e = curve(data, d)
            if x:
                ax.errorbar(x, y, yerr=e, fmt=marker + style, color=color(colors, d), capsize=2, ms=4.5, lw=1.4,
                            elinewidth=1.0, zorder=3 if k == on_top else 2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-1)
    ax.set_xlim(1e-4, 1.2e-2)
    ax.set_title(title, fontsize=15, pad=6, loc="center")
    ax.tick_params(axis="both", which="major", labelsize=14, length=5)
    ax.tick_params(axis="both", which="minor", length=2.5)
    ax.grid(which="major", axis="both", alpha=0.4)
    ax.grid(which="minor", axis="x", alpha=0.2)
    handles, labels = [], []
    for name, data, colors, marker, style in series:
        handles.append(Line2D([], [], color=color(colors, 5), marker=marker, ls=style, ms=3.8, lw=1.2))
        labels.append(name)
    for d in DS:
        handles.append(tuple(Line2D([], [], color=color(colors, d), marker=marker, ls=style, ms=3.8, lw=1.2)
                             for _, _, colors, marker, style in series))
        labels.append(f"d = {d}")
    ax.legend(handles, labels, loc="upper left", fontsize=12, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
              handlelength=2.0, handletextpad=0.35, borderpad=0.25, labelspacing=0.15, borderaxespad=0.25,
              frameon=False)
    ax.text(-0.14, 1.11, tag, transform=ax.transAxes, fontsize=16, va="bottom", ha="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--H", default="logs/data_d{d}/H_qL0_d{d}_*.csv")
    parser.add_argument("--XY", default="logs/data_d{d}/XY_q12_X_d{d}_*.csv")
    parser.add_argument("--S", default="logs/data_d{d}/S_qL0_d{d}_*.csv")
    parser.add_argument("--memory", default="logs/data_d{d}/memory_d{d}_*.csv")
    parser.add_argument("--BS", default="bacon_shor/logs/data_d{d}/d{d}_*.csv")
    parser.add_argument("--out", default="paper_figure", help="output name, without extension (.pdf and .png)")
    args = parser.parse_args()

    h, xy, s, mem, bs = (aggregate(p) for p in (args.H, args.XY, args.S, args.memory, args.BS))
    blues, greens, purples, reds = plt.cm.Blues, plt.cm.Greens, plt.cm.Purples, plt.cm.Reds
    orange = [plt.cm.YlOrBr(v) for v in np.linspace(0.40, 0.70, 3)]
    memory = ("memory", mem, reds, "s", "--")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.8), sharex=True, sharey=True)
    draw(axes[0, 0], "H gate", [("H", h, blues, "o", "-"), memory], "(a)")
    draw(axes[0, 1], "XY gate", [("XY", xy, greens, "o", "-"), memory], "(b)")
    draw(axes[1, 0], "S gate", [("S", s, purples, "o", "-"), memory], "(c)")
    draw(axes[1, 1], "H gate: surface code vs BS", [("SC", h, blues, "o", "-"), ("BS", bs, orange, "^", "--")],
         "(d)", on_top=1)
    for ax in axes[1, :]:
        ax.set_xlabel("Physical error rate", fontsize=15)
    for ax in axes[:, 0]:
        ax.set_ylabel("Logical error rate per round", fontsize=15)
    fig.tight_layout(pad=0.4, h_pad=1.8, w_pad=1.4)
    fig.savefig(args.out + ".pdf", bbox_inches="tight")
    fig.savefig(args.out + ".png", dpi=150, bbox_inches="tight")
    print("saved", args.out + ".pdf", "and", args.out + ".png")


if __name__ == "__main__":
    main()
