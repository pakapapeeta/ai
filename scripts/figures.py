"""Draw every static figure from results/*.json.   python scripts/figures.py [name ...]"""

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator
from quote_numbers import average_gains

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
INK, INK2, GRID, AXIS, PAPER = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0a2c5c"]  # one hue, light to dark
SEQ = mpl.colors.LinearSegmentedColormap.from_list(
    "blue", ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd", "#f4f9ff"]
)
mpl.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.labelsize": 9.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "svg.fonttype": "none",
    }
)


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def title(ax, text, sub=None):
    ax.text(
        0, 1.105 if sub else 1.04, text, transform=ax.transAxes, fontsize=11, fontweight=600, va="bottom", color=INK
    )
    if sub:
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=8.8, va="bottom", color=INK2)


def compact(v, _=None):
    for d, s in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if v >= d * 0.9995:
            return f"{v / d:g}{s}"
    return f"{v:g}"


def logticks(ax, which, ticks, fmt=compact):
    a = getattr(ax, f"{which}axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(fmt))
    a.set_minor_formatter(NullFormatter())


def dots(ax, x, y, c, marker="o", **k):
    ax.plot(x, y, marker, ms=k.pop("ms", 7), mfc=c, mec=PAPER, mew=k.pop("mew", 1.5), **k)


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
        a.annotate(
            f"{float(s):g}",
            (r["T"][-1], y[-1]),
            xytext=(0, -13),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=INK2,
        )
    a.annotate("signal-to-noise ratio of the labels", (2.5e4, 0.0465), fontsize=8.5, color=INK2, ha="left", va="top")
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.041, 0.23)
        logticks(ax, "y", [0.05, 0.1, 0.2], lambda v, _: f"{100 * v:.0f}%")
    logticks(a, "x", [1e3, 1e4, 1e5, 1e6, 1e7])
    logticks(b, "x", [500, 1000, 2000, 5000, 10000, 20000])
    a.set_ylabel("share of the true signal missed")
    a.set_xlabel("training samples")
    b.set_xlabel("training samples × signal-to-noise ratio")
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
    ax.axhline(2, color=INK2, lw=1.2, ls=(0, (5, 3)))
    ax.text(11, 2.03, "weak-signal theory, 2.0", fontsize=8.3, color=INK2, va="bottom", ha="left")
    ax.fill_between(x, y[:, 1], y[:, 2], color=BLUE, alpha=0.12, lw=0)
    ax.plot(x, y[:, 0], color=BLUE)
    dots(ax, x, y[:, 0], BLUE)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_ylim(0.75, 2.25)
    logticks(ax, "x", [10, 1, 0.1, 0.01], lambda v, _: f"{v:g}")
    ax.set_xlabel("signal-to-noise ratio of the labels")
    ax.set_ylabel("price of the robust loss")
    title(ax, "When does the loss matter?", "only when labels are noisy")
    maps = [np.array(m["missed"], float) for m in d["maps"]]
    lo, hi = np.log(0.085), np.log(0.4)
    for i, (m, g) in enumerate(zip(d["maps"], maps)):
        ax = fig.add_subplot(gs[2 + i])
        ax.grid(False)
        ax.pcolormesh(np.log(g), cmap=SEQ, vmin=lo, vmax=hi, edgecolors=PAPER, lw=1.2)
        j = np.unravel_index(g.argmin(), g.shape)
        ax.plot(j[1] + 0.5, j[0] + 0.5, "o", ms=6, mfc=PAPER, mec=INK, mew=1.2)
        ax.set_yticks(
            np.arange(len(g)) + 0.5,
            [f"{b:.1f}" if b < 10 else f"{b:.0f}" if b < 1000 else f"{b / 1000:.1f}k" for b in m["batch"]],
        )
        ax.set_xticks(np.arange(len(d["lrs"]))[::2] + 0.5, [f"{v:g}" for v in d["lrs"][::2]], fontsize=7.6)
        ax.set_xlabel("learning rate")
        if i == 0:
            ax.set_ylabel("batch size", labelpad=2)
            ax.text(
                0,
                1.105,
                "Noise moves the batch axis and nothing else",
                transform=ax.transAxes,
                fontsize=11,
                fontweight=600,
                va="bottom",
            )
        ax.text(
            0,
            1.03,
            f"SNR {m['snr']:g}" + (" (darker is better)" if i == 0 else ""),
            transform=ax.transAxes,
            fontsize=8.8,
            va="bottom",
            color=INK2,
        )
        ax.tick_params(axis="y", labelsize=7.6, pad=1)
    out(fig, "regimes")


def _identity(ax, lo, hi, ticks):
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.1, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    logticks(ax, "x", ticks, lambda v, _: f"{v:g}")
    logticks(ax, "y", ticks, lambda v, _: f"{v:g}")
    ax.set_aspect("equal")


def _points(ax, rows, color, label, marker="o", x="predicted", y="measured", ms=6.5):
    v = np.array([(r[x], r[y], r["lo"], r["hi"]) for r in rows if r[y] and r["lo"] and r["hi"]], float)
    ax.vlines(v[:, 0], v[:, 2], v[:, 3], color=color, alpha=0.3, lw=1.2, zorder=2)
    ax.plot(v[:, 0], v[:, 1], marker, ms=ms, mfc=color, mec=PAPER, mew=1.0, label=label, zorder=3, ls="none")


def prices():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.5), gridspec_kw={"wspace": 0.24})
    rows = load("synth_prices")["rows"][1:]
    tok, raw = [r for r in rows if "tokens" in r["choice"]], [r for r in rows if "raw" in r["choice"]]
    _points(a, [r for r in rows if r not in tok and r not in raw], BLUE, "robust and sign losses")
    _points(a, [r for r in tok if r["readout"] == "matched"], ORANGE, "tokens, cross-entropy")
    _points(a, raw, AQUA, "raw returns")
    fam = {
        BLUE: ("other widths and depths", "o", ["mlp_width_16", "mlp_width_256", "mlp_4_layers"]),
        ORANGE: ("SGD, Muon", "s", ["mlp_sgd", "mlp_muon"]),
        AQUA: ("GRU, transformer", "^", ["gru", "transformer"]),
    }
    for c, (name, m, keys) in fam.items():
        have = [k for k in keys if (ROOT / "results" / f"synth_arch_{k}.json").exists()]
        if have:
            _points(b, [r for k in have for r in load(f"synth_arch_{k}")["rows"][1:]], c, name, m, ms=7)
    for ax, sub, head in (
        (a, "eleven choices, five noise laws", "Predicted from the noise, measured by training"),
        (b, "seven choices, seven other setups", "The price belongs to the label, not the network"),
    ):
        _identity(ax, 0.1, 4.2, [0.125, 0.25, 0.5, 1, 2, 4])
        ax.set_xlabel("predicted price")
        ax.legend(loc="upper left", handletextpad=0.2, borderpad=0)
        title(ax, head, sub)
    a.set_ylabel("measured price")
    out(fig, "prices")


def readout():
    d, t = load("synth_readout"), load("synth_tokens")
    fig, (a, b, e) = plt.subplots(1, 3, figsize=(13.2, 3.8), gridspec_kw={"wspace": 0.3, "width_ratios": [1.25, 1, 1]})
    theory = [v for v in t["theory"] if v["K"] <= 256]
    K = [v["K"] for v in theory]
    for key, c, name in (("matched", BLUE, "matched readout"), ("mean", ORANGE, "expected value")):
        a.plot(K, [v[key] for v in theory], color=c, lw=1.5, ls=(0, (5, 3)))
        v = np.array([(r["K"], r[key]["measured"], r[key]["lo"], r[key]["hi"]) for r in t["rows"]], float)
        x = v[:, 0] * (1.03 if key == "mean" else 0.97)
        a.vlines(x, v[:, 2], v[:, 3], color=c, alpha=0.35, lw=1.3)
        dots(a, x, v[:, 1], c)
        a.text(310, theory[-1][key], f"{name},\nlinear theory", fontsize=8.3, color=INK2, va="center")
    a.set_xscale("log")
    logticks(a, "x", [2, 4, 8, 16, 32, 64, 128, 256], lambda v, _: f"{v:g}")
    a.set_xlim(1.8, 1100)
    a.set_ylim(0.9, 2.6)
    a.set_xlabel("number of tokens")
    a.set_ylabel("price, relative to squared error")
    title(a, "Networks ignore the readout trap", "dots: trained networks, both readouts")
    for (model, m), c in zip(d["models"].items(), (GRAY, BLUE)):
        b.plot(d["T"], m["one_axis"], color=c)
        dots(b, d["T"], m["one_axis"], c)
        b.text(d["T"][-1] * 1.15, m["one_axis"][-1], model.replace(" ", "\n", 1), fontsize=8.5, color=INK2, va="center")
    b.set_xscale("log")
    b.set_xlim(d["T"][0] * 0.8, d["T"][-1] * 3.8)
    b.set_ylim(0, 1.05)
    logticks(b, "x", [2e4, 1e5, 4e5])
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    b.set_xlabel("training samples")
    title(b, "All outputs learn one direction", "share of 64 logits' variance on a single axis")
    curves = [("squared error", t["squared_error"], GRAY)]
    curves += [
        (f"{r['K']} tokens", r["matched"]["missed"], c)
        for r in t["rows"]
        for k, c in ((16, BLUE), (256, ORANGE))
        if r["K"] == k
    ]
    for _, y, c in curves:
        e.plot(t["T"], y, color=c)
        dots(e, t["T"], y, c, ms=6)
    ends = {"squared error": (6, 3), "16 tokens": (6, -7), "256 tokens": (6, -1)}
    for name, y, _ in curves:
        e.annotate(
            name,
            (t["T"][-1], y[-1]),
            xytext=ends[name],
            textcoords="offset points",
            fontsize=8.5,
            color=INK2,
            va="center",
        )
    e.set_xscale("log")
    e.set_yscale("log")
    e.set_xlim(t["T"][0] * 0.8, t["T"][-1] * 5)
    logticks(e, "x", [2e4, 1e5, 4e5])
    logticks(e, "y", [0.05, 0.1, 0.2, 0.3], lambda v, _: f"{100 * v:.0f}%")
    e.set_xlabel("training samples")
    title(e, "Many tokens start late", "share of the true signal missed")
    out(fig, "readout")


def vocabulary():
    d = load("synth_vocabulary")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4), sharey=True, gridspec_kw={"wspace": 0.1})
    teff = np.array(d["teff"], float)
    for K, c, i in zip(d["tokens"][1:], RAMP[1:5], range(1, 5)):
        for r, ls, mark in zip(d["lab"].values(), ("-", (0, (1, 1.6))), ("o", "s")):
            q = np.array(r["quality"])
            y = q[i] / q[0] - 1
            for ax, x in ((a, teff), (b, teff / K)):
                ax.plot(x, y, color=c, ls=ls, lw=1.8)
                dots(ax, x, y, c, ms=5, marker=mark, label=f"{K:,} tokens" if ls == "-" and ax is a else None)
    for (name, pts), m in zip(d["markets"].items(), ("o", "D")):
        x, y = np.array([(p["r"], p["miss"]) for p in pts if p["r"] <= 256]).T
        b.plot(x, y, m, ms=8 if m == "o" else 7, mfc=PAPER, mec=ORANGE, mew=1.8, zorder=5, label=f"order flow, {name}")
    for ax in (a, b):
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xscale("log")
        ax.set_ylim(-0.5, 0.06)
    logticks(a, "x", [100, 1000, 4000])
    logticks(b, "x", [0.1, 1, 4, 10, 100], lambda v, _: f"{v:g}")
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f}%".replace("-", "−")))
    a.set_ylabel("correlation lost to the vocabulary")
    a.set_xlabel("training samples × signal-to-noise ratio")
    b.set_xlabel("samples × signal-to-noise ratio, per token")
    title(a, "Large vocabularies start late", "against five tokens; solid: SNR 0.1, dotted: SNR 0.02")
    title(b, "Signal per token decides", "the same runs, and 16-token networks on ten markets")
    a.legend(loc="lower right")
    b.legend(loc="lower right")
    out(fig, "vocabulary")


def width():
    d = load("synth_width")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"wspace": 0.24})
    for c, w, i in zip(RAMP[:5], d["widths"], range(5)):
        for r, ls in zip(d["runs"].values(), ("-", (0, (1, 1.6)))):
            a.plot(d["teff"], r["missed"][i], color=c, ls=ls, lw=1.8)
        a.text(d["teff"][-1] * 1.1, d["runs"]["0.3"]["missed"][i][-1], f"{w}", fontsize=8.3, color=INK2, va="center")
    a.set_xscale("log")
    a.set_yscale("log")
    logticks(a, "x", [300, 1000, 3000, 10000, 30000])
    logticks(a, "y", [0.05, 0.1, 0.2, 0.5], lambda v, _: f"{100 * v:.0f}%")
    a.set_xlim(200, 60000)
    a.set_xlabel("training samples × signal-to-noise ratio")
    a.set_ylabel("share of the true signal missed")
    title(a, "Five widths, two noise levels", "solid: SNR 0.3, dotted: SNR 0.03")
    for (s, r), c, m in zip(d["runs"].items(), (BLUE, ORANGE), ("o", "s")):
        b.plot(np.array(r["budget"]) * float(s), r["best_params"], m, ms=8, mfc=c, mec=PAPER, mew=1.2, label=f"SNR {s}")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlabel("compute (parameters × samples) × signal-to-noise ratio")
    b.set_ylabel("best number of parameters")
    logticks(b, "y", d["params"], lambda v, _: compact(round(v, -2)))
    b.legend(loc="upper left")
    title(b, "A noisy budget buys a smaller network", "best size for each compute budget")
    out(fig, "width")


SHOW = [
    "raw returns",
    "clipped at 3",
    "Huber",
    "direction only",
    "Student-t",
    "3 tokens",
    "16 tokens, mean",
    "16 tokens, matched",
    "best label, return only",
    "realised-vol label",
    "shorter horizon",
    "best label, price path",
    "best label, path and flow",
]


def market_prices():
    d = load("market_measured_prices")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    names = SHOW[1:]
    for ax, h in zip(axes, (10, 30, 60)):
        ax.axvline(1, color=AXIS, lw=1)
        for i, n in enumerate(names):
            y = len(names) - 1 - i
            r = [c for c in d["rows"] if c["h"] == h and c["choice"] == n]
            m = np.array([c["measured"] for c in r if c["measured"]], float)
            k = np.exp(np.mean(np.log([c["kappa"] for c in r])))
            ax.plot([k], [y + 0.16], "o", ms=7.5, mfc=PAPER, mec=BLUE, mew=1.8, zorder=4)
            if len(m) > 1:
                g, se = np.mean(np.log(m)), np.std(np.log(m), ddof=1) / np.sqrt(len(m))
                ax.hlines(y - 0.16, np.exp(g - 1.65 * se), np.exp(g + 1.65 * se), color=ORANGE, lw=2.2, alpha=0.45)
                dots(ax, [np.exp(g)], [y - 0.16], ORANGE, ms=7.5)
        ax.set_xscale("log")
        ax.set_xlim(0.18, 32)
        logticks(ax, "x", [0.25, 0.5, 1, 2, 4, 8, 16], lambda v, _: f"{v:g}")
        ax.set_yticks(range(len(names)), names[::-1])
        ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
        title(ax, f"{h} seconds")
        ax.set_xlabel("price, relative to squared error")
    axes[0].plot([], [], "o", ms=7.5, mfc=PAPER, mec=BLUE, mew=1.8, label="registered before training")
    axes[0].plot([], [], "o", ms=7.5, mfc=ORANGE, mec=PAPER, label="measured, ten markets")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.9, 1.035), ncols=2, handletextpad=0.3
    )
    out(fig, "market_prices")


def market_gains():
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.7), gridspec_kw={"wspace": 0.22})
    other = {"realised-vol label", "shorter horizon", "best label, price path", "best label, path and flow"}
    marks = {10: "o", 30: "s", 60: "^"}
    notes = {
        (0, "best label, path and flow", 10): (8, -4, "left", "best label, 10 s"),
        (0, "best label, path and flow", 30): (-9, 2, "right", "best label, 30 s"),
        (0, "best label, path and flow", 60): (-6, -15, "left", "best label, 60 s"),
        (0, "shorter horizon", 60): (9, -4, "left", "20-second label, 60 s"),
        (0, "16 tokens, mean", 60): (9, -3, "left", "16 tokens, 60 s"),
        (-1, "best label, path and flow", 60): (0, -15, "center", "best label, 60 s"),
        (-1, "shorter horizon", 60): (10, 8, "center", "20-s label, 60 s"),
        (-1, "realised-vol label", 60): (9, -4, "left", "realised-vol label, 60 s"),
        (-1, "direction only", 60): (9, -4, "left", "direction only, 60 s"),
    }
    for ax, at, lo, hi, step in ((axes[0], 0, -0.2, 0.4, 0.1), (axes[1], -1, -0.15, 0.07, 0.05)):
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.1, zorder=1)
        ax.axhline(0, color=AXIS, lw=0.9, zorder=0)
        ax.axvline(0, color=AXIS, lw=0.9, zorder=0)
        for n, h, x, y, _ in average_gains(load("market_measured_prices")["curves"], at):
            c = BLUE if n in other else ORANGE
            ax.plot([x], [y], marks[h], ms=7.5, mfc=c, mec=PAPER, mew=1.1, zorder=3)
            if (at, n, h) in notes:
                dx, dy, ha, t = notes[at, n, h]
                ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.3, color=INK2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ticks = np.arange(np.ceil(lo / step - 1e-9), np.floor(hi / step + 1e-9) + 1) * step
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(FixedLocator(ticks))
            a.set_major_formatter(
                FuncFormatter(lambda v, _: f"{100 * v:+.0f}%".replace("-", "−") if abs(v) > 1e-9 else "0")
            )
        ax.set_aspect("equal")
        ax.set_xlabel("IC gain the formula called for")
    axes[0].set_ylabel("IC gain measured")
    title(axes[0], "With the least data", "2,500 to 3,700 samples, averages over markets")
    title(axes[1], "With all the data", "0.3 to 1.9 million samples")
    for c, t in ((BLUE, "label from another outcome"), (ORANGE, "transform of the return")):
        axes[0].plot([], [], "o", ms=7.5, mfc=c, mec=PAPER, label=t)
    for h, m in marks.items():
        axes[0].plot([], [], m, ms=7, mfc=GRAY, mec=PAPER, label=f"{h} s")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncols=5,
        handletextpad=0.2,
    )
    out(fig, "market_gains")


def market_curves(h=60, choice="best label, path and flow"):
    d = load("market_measured_prices")["curves"]
    keys = [k for k in d if k.endswith(f"|{h}")]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), sharex=True, gridspec_kw={"wspace": 0.26, "hspace": 0.34})
    for ax, k in zip(axes.flat, keys):
        c = d[k]
        i, T = c["names"].index(choice), np.array(c["T"])
        ax.plot(T, c["ic"][0], color=GRAY)
        ax.plot(T, np.array(c["predicted"][i], float), color=BLUE, ls=(0, (5, 3)), lw=1.8)
        dots(ax, T, c["ic"][i], ORANGE, ms=6.5)
        ax.set_xscale("log")
        logticks(ax, "x", [3e3, 3e4, 3e5])
        lo, hi = ax.get_ylim()
        step = next(q for q in (0.002, 0.005, 0.01, 0.02, 0.05) if (hi - lo) / q <= 5)
        ax.set_yticks(np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, d=3 if step < 0.01 else 2: f"{v:.{d}f}"))
        ax.text(0, 1.03, k.split("USDT")[0], transform=ax.transAxes, fontsize=10, fontweight=600)
        ax.text(
            0.98,
            0.05,
            f"{c['kappa'][i]:.0f}× data\n{c['A'][i]:.2f}× IC",
            transform=ax.transAxes,
            fontsize=8.3,
            color=INK2,
            ha="right",
        )
    for ax in axes[1]:
        ax.set_xlabel("training samples")
    for ax in axes[:, 0]:
        ax.set_ylabel("IC on test days")
    axes[0, 0].plot([], [], color=GRAY, label="squared error, measured")
    axes[0, 0].plot([], [], color=BLUE, ls=(0, (5, 3)), label="path-and-flow label, registered")
    axes[0, 0].plot([], [], "o", ms=6.5, mfc=ORANGE, mec=PAPER, label="path-and-flow label, measured")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.995), ncols=3)
    out(fig, "market_curves")


def rawflow(choice="best label, path and flow"):
    rows = load("market_rawflow")["rows"]
    get = lambda net, sym, c: next(r for r in rows if (r["network"], r["symbol"], r["choice"]) == (net, sym, c))
    order = [r["symbol"] for r in rows if r["network"] == "mlp" and r["choice"] == choice]
    nets = [("mlp", s) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT") if s in order]
    nets += [("transformer", r["symbol"]) for r in rows if r["network"] == "transformer" and r["choice"] == choice]
    fig, axes = plt.subplots(1, len(nets), figsize=(2.95 * len(nets), 3), gridspec_kw={"wspace": 0.3})
    for ax, key in zip(axes, nets):
        ref, r = get(*key, "squared error"), get(*key, choice)
        T = np.array(r["T"])
        ax.plot(T, ref["ic"], color=GRAY, label="squared error, measured")
        q = np.array(r["predicted"], float)
        ax.plot(T, q, color=BLUE, ls=(0, (5, 3)), lw=1.8, label="path-and-flow label, formula")
        dots(ax, T, r["ic"], ORANGE, ms=6.5, label="path-and-flow label, measured")
        ax.set_xscale("log")
        logticks(ax, "x", [3e3, 3e4, 3e5])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.yaxis.set_major_locator(FixedLocator(np.arange(0, 0.2, 0.02)))
        title(ax, key[1].split("USDT")[0], {"mlp": "two-layer network", "transformer": "transformer"}[key[0]])
        ax.text(0.98, 0.05, f"{r['kappa']:.0f}× data", transform=ax.transAxes, fontsize=8.3, color=INK2, ha="right")
        ax.set_xlabel("training samples")
    axes[0].set_ylabel("IC on test days")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.13), ncols=3)
    out(fig, "rawflow")


def alignment():
    d = load("market_measured_prices")["verdict"]["alignment"]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.axhline(0, color=GRAY, lw=2)
    for which, c, text in (
        ("ridge", BLUE, "alignment from ridge\n(registered)"),
        ("network", ORANGE, "alignment from\nnetworks (after)"),
    ):
        k = sorted((int(key.split("|")[1]) for key in d if key.startswith(which)), reverse=True)
        x, y = [2.0**-v for v in k], [d[f"{which}|{v}"]["too_kind_by"] for v in k]
        ax.plot(x, y, color=c)
        dots(ax, x, y, c, ms=6)
        ax.annotate(
            text,
            (1.25, y[-1] - 0.002 * (which == "network")),
            fontsize=8.5,
            color=INK2,
            va="center",
            annotation_clip=False,
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 0.025)
    logticks(ax, "x", [1, 1 / 4, 1 / 16, 1 / 64, 1 / 256], lambda v, _: "all" if v > 0.9 else f"1/{1 / v:.0f}")
    ax.yaxis.set_major_locator(FixedLocator([-0.02, -0.01, 0, 0.01, 0.02]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f}%".replace("-", "−") if v else "0"))
    ax.set_xlabel("share of the training data")
    ax.set_ylabel("IC called for, minus measured")
    title(ax, "Bias grows with the data", "median over markets, horizons and twelve choices")
    out(fig, "alignment")


def payoff():
    d = load("market_twostep")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, h in zip(axes, ("10", "30", "60")):
        r = d[h]
        x = np.array(r["share"])
        ax.axhline(0, color=GRAY, lw=2)
        for k, c in (("path label", BLUE), ("two-step", ORANGE)):
            ax.fill_between(x, r[k]["lo"], r[k]["hi"], color=c, alpha=0.13, lw=0)
            ax.plot(x, r[k]["gain"], color=c)
            dots(ax, x, r[k]["gain"], c, ms=6)
        ax.set_xscale("log")
        logticks(ax, "x", [1, 1 / 4, 1 / 16, 1 / 64, 1 / 256], lambda v, _: "all" if v > 0.9 else f"1/{1 / v:.0f}")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:+.0f}%".replace("-", "−") if v else "0"))
        ax.set_xlabel("share of the training data")
        title(ax, f"{h} seconds")
    axes[0].set_ylabel("IC gain over squared error")
    axes[0].plot([], [], color=BLUE, label="path-and-flow label alone")
    axes[0].plot([], [], color=ORANGE, label="then fine-tuned on the return")
    axes[0].plot([], [], color=GRAY, label="squared error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.9, 1.06), ncols=3)
    out(fig, "payoff")


ALL = {
    f.__name__: f
    for f in (
        collapse,
        regimes,
        prices,
        readout,
        vocabulary,
        width,
        market_prices,
        market_gains,
        market_curves,
        rawflow,
        alignment,
        payoff,
    )
}
if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        ALL[n]()
