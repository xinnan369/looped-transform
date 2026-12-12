"""Editable 183 mm vector panels from LC-039B scalar tables only."""
import json
import resource
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from scripts.lc039b_inputs import DEST, DOMAINS

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "svg.fonttype": "none",
                     "svg.hashsalt": "lc039b", "axes.spines.right": False, "axes.spines.top": False,
                     "axes.linewidth": .65, "axes.labelcolor": "#253447", "text.color": "#253447",
                     "xtick.color": "#45586a", "ytick.color": "#45586a", "legend.frameon": False})
COLORS = ("#186580", "#bb6332")


def export(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        bounds = ax.get_tightbbox(renderer)
        assert bounds.x0 >= 0 and bounds.y0 >= 0 and bounds.x1 <= fig.bbox.width and bounds.y1 <= fig.bbox.height
    svg = DEST / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(DEST / f"{name}.png", dpi=300)
    plt.close(fig)


def scatter(data):
    fig, grid = plt.subplots(2, 3, figsize=(183/25.4, 119/25.4), layout="constrained")
    for col, ds in enumerate(DOMAINS):
        frame = data[data.dataset == ds]
        for row in range(2):
            ax = grid[row, col]
            ax.axhline(0, color="#516676", lw=.65, zorder=0)
            if row:
                ax.axvline(0, color="#516676", lw=.65, zorder=0)
                ax.set_xlabel("K4 − K2 count at 512")
            else:
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xlabel("Annotated people per MP")
            for size, color, marker in zip([768, 1024], COLORS, ["o", "^"], strict=True):
                x = frame.iteration_correction if row else frame.heads_mp
                y = frame[f"correction_{size}"] if row else frame[f"delta_absolute_{size}"]
                ax.scatter(x, y, color=color, s=6, marker=marker, alpha=.53, linewidths=0, label=str(size))
            if not col:
                ax.set_ylabel("Count change" if row else "Absolute error change")
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_title(f"{'abcdef'[row*3+col]}   {ds}   (n = {len(frame)})", loc="left", weight="bold", fontsize=8)
    grid[0, 0].legend(loc="upper left", fontsize=6, handletextpad=.1, borderaxespad=.1)
    export(fig, "scale_scatter")


def contributions(stats, iterations, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 112/25.4), layout="constrained")
    for i, (ds, kind) in enumerate([("SHB", "historical"), ("NWPU", "count")]):
        ax = axes[0, i]
        for j, size in enumerate([768, 1024]):
            subset = stats[(stats.dataset == ds) & (stats.stratum == kind) & (stats.contrast == f"{size}-512")]
            x = np.arange(len(subset))
            ax.bar(x + (j-.5)*.37, subset.mae_contribution, width=.36, color=COLORS[j], label=str(size))
        ax.set_xticks(x, [f"{g}\n(n = {n})" for g, n in zip(subset.group, subset.n, strict=True)], fontsize=6.5)
        ax.axhline(0, lw=.7, color="#22303a")
        ax.set_ylabel("Contribution to ΔMAE")
        ax.set_title(("a   SHB historical density groups", "b   NWPU original counts")[i], loc="left", fontsize=8, weight="bold")
        ax.legend(loc="lower left" if i == 0 else "upper left", fontsize=6.5)
    ax = axes[1, 0]
    sub = iterations[iterations.stratum == "all"]
    x = np.arange(3)
    ax.barh(x, sub.improved*100, color=COLORS[0], height=.55, label="Improved")
    ax.barh(x, sub.worse*100, left=sub.improved*100, color="#c7d4da", height=.55, label="Worse")
    for i, val in enumerate(sub.improved):
        ax.text(2, i, f"{100*val:.1f}%", color="white", va="center")
    ax.set_yticks(x, sub.dataset)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Images with lower (blue) or higher (grey) error (%)")
    ax.set_title("c   Iteration 4 versus iteration 2", loc="left", fontsize=8, weight="bold")
    ax = axes[1, 1]
    sub = seeds[(seeds.row == "persistence") & (seeds.group == "high")]
    for j, arm in enumerate(("BJ", "UJ")):
        selected = sub[sub.arm == arm]
        x = np.arange(len(selected))
        ax.bar(x + (j-.5)*.36, 100*selected.under_fraction, width=.35, label=arm, color=COLORS[j])
    ax.set_xticks(x, ["SHA high (53)", "SHB high (107)"])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Undercounted in all three seeds (%)")
    ax.legend(ncols=2, loc="upper left", fontsize=6.5)
    ax.set_title("d   Persistent undercount at 512", loc="left", fontsize=8, weight="bold")
    export(fig, "paired_diagnosis")


if __name__ == "__main__":
    start = time.process_time()
    def load(name):
        return pd.read_csv(DEST / f"{name}.csv")
    scatter(load("diagnostic_per_image"))
    contributions(load("error_contributions"), load("iteration_diagnostics"), load("seed_bias"))
    path = DEST / "resources.json"
    facts = json.loads(path.read_text())
    facts.update(plot_cpu_seconds=time.process_time()-start, matplotlib=mpl.__version__,
                 plot_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    path.write_text(json.dumps(facts, indent=2) + "\n")
