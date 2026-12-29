"""Draw every static figure from results/*.json.   python scripts/figures.py [name ...]"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
INK, INK2, GRID, AXIS, PAPER = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c"]  # one hue, light to dark
SEQ = mpl.colors.LinearSegmentedColormap.from_list("blue", ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd", "#f4f9ff"])
mpl.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.labelsize": 9.5,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "legend.frameon": False, "legend.fontsize": 8.5, "svg.fonttype": "none"})


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def title(ax, text, sub=None):
    ax.text(0, 1.105 if sub else 1.04, text, transform=ax.transAxes, fontsize=11, fontweight=600, va="bottom", color=INK)
    if sub:
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK2)


def compact(v, _=None):
    for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if v >= d * 0.9995:
            return f"{v / d:g}{s}"
    return f"{v:g}"


def logticks(ax, which, ticks, fmt=compact):
    a = getattr(ax, f"{which}axis")
    a.set_major_locator(FixedLocator(ticks)); a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(fmt)); a.set_minor_formatter(NullFormatter())


def dots(ax, x, y, c, **k):
    ax.plot(x, y, "o", ms=k.pop("ms", 7), mfc=c, mec=PAPER, mew=k.pop("mew", 1.5), **k)


def out(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("figures/" + name)


def collapse():
    d = load("synth_collapse")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for c, (s, r) in zip(RAMP, d["curves"].items()):
        y = np.mean(r["missed"], 1)
        for ax, x in ((a, np.array(r["T"])), (b, np.array(d["teff"]))):
            ax.plot(x, y, color=c)
            dots(ax, x, y, c, ms=6)
        a.annotate(f"{float(s):g}", (r["T"][-1], y[-1]), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    a.annotate("signal-to-noise ratio of the labels", (2.5e4, 0.0465), fontsize=8.5, color=INK2, ha="left", va="top")
    for ax in (a, b):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.041, 0.23)
        logticks(ax, "y", [0.05, 0.1, 0.2], lambda v, _: f"{100 * v:.0f}%")
    logticks(a, "x", [1e3, 1e4, 1e5, 1e6, 1e7]); logticks(b, "x", [500, 1000, 2000, 5000, 10000, 20000])
    a.set_ylabel("share of the true signal missed"); a.set_xlabel("training samples"); b.set_xlabel("training samples × signal-to-noise ratio")
    title(a, "Six noise levels, six learning curves", "from 50% noise to 99.7% noise")
    title(b, "The same runs, one curve", "a sample is worth its signal-to-noise ratio")
    out(fig, "collapse")


def regimes():
    d = load("synth_regimes")
    fig = plt.figure(figsize=(11.2, 3.7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.45, 0.18, 1, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    r = d["loss_vs_snr"]
    x, y = [v["snr"] for v in r], np.array([[v["price"], v["lo"], v["hi"]] for v in r])
    ax.axhline(2, color=INK2, lw=1.2, ls=(0, (5, 3))); ax.text(11, 2.03, "weak-signal theory, 2.0", fontsize=8.3, color=INK2, va="bottom", ha="left")
    ax.fill_between(x, y[:, 1], y[:, 2], color=BLUE, alpha=0.12, lw=0); ax.plot(x, y[:, 0], color=BLUE); dots(ax, x, y[:, 0], BLUE)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(0.75, 2.25); logticks(ax, "x", [10, 1, 0.1, 0.01], lambda v, _: f"{v:g}")
    ax.set_xlabel("signal-to-noise ratio of the labels"); ax.set_ylabel("price of the robust loss")
    title(ax, "When does the loss matter?", "only when labels are noisy")
    maps = [np.array(m["missed"], float) for m in d["maps"]]
    lo, hi = np.log(0.085), np.log(0.4)
    for i, (m, g) in enumerate(zip(d["maps"], maps)):
        ax = fig.add_subplot(gs[2 + i]); ax.grid(False)
        ax.pcolormesh(np.log(g), cmap=SEQ, vmin=lo, vmax=hi, edgecolors=PAPER, lw=1.2)
        j = np.unravel_index(g.argmin(), g.shape)
        ax.plot(j[1] + 0.5, j[0] + 0.5, "o", ms=6, mfc=PAPER, mec=INK, mew=1.2)
        ax.set_yticks(np.arange(len(g)) + 0.5, [f"{b:.1f}" if b < 10 else f"{b:.0f}" if b < 1000 else f"{b / 1000:.1f}k" for b in m["batch"]])
        ax.set_xticks(np.arange(len(d["lrs"]))[::2] + 0.5, [f"{v:g}" for v in d["lrs"][::2]], fontsize=7.6)
        ax.set_xlabel("learning rate")
        if i == 0:
            ax.set_ylabel("batch size", labelpad=2)
            ax.text(0, 1.105, "Noise moves the batch axis and nothing else", transform=ax.transAxes, fontsize=11, fontweight=600, va="bottom")
        ax.text(0, 1.03, f"SNR {m['snr']:g}" + (" (darker is better)" if i == 0 else ""), transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK2)
        ax.tick_params(axis="y", labelsize=7.6, pad=1)
    out(fig, "regimes")


ALL = {k: v for k, v in list(globals().items()) if callable(v) and k in ("collapse", "regimes")}
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
