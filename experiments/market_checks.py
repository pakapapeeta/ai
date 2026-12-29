"""Three questions a sceptic should ask of the real-data result.

Delay.    The best label leans on the first seconds of a move. Does its advantage survive if
          the trade can only start half a second, one second or three seconds later?
Placebo.  Train on labels taken from the wrong week, one to six weeks off. Is the test IC zero?
          Not for a single network: any function of these inputs overlaps a little with the
          signal, with a random sign. On average it should be.
Edge.     How many basis points does the forecast earn before costs?

    python market_checks.py [SYMBOL ...]     results/market_checks.json
"""

import sys

import numpy as np
from common import ROOT, Clock, args, save
from market_measure import PASSES, STEPS, WIDTH

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import swarm
from pricedin.swarm import Fit, LossSpec

only = [x for x in sys.argv[1:] if x.endswith("USDT")]
sys.argv = [x for x in sys.argv if x not in only]
a, clock = args(), Clock()
NAMES = ["squared error", "shorter horizon", "best label, price path", "best label, path and flow"]
DELAYS, SEEDS = (0.5, 1, 3, 5), {**dict.fromkeys(NAMES, 3), "placebo": 6}


def main():
    out = []
    for sym in only or (mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS):
        p, X = mk.cached(sym), None
        for h in (30, 60):
            f = ROOT / "data" / "measure" / f"{sym}_{h}.npz"
            if not f.exists():
                continue
            base = np.load(f)
            F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
            X = sc(np.asarray(p.X)) if X is None else X
            C, sig = ch.build(p, F, NAMES), F.vol.sigma(p)
            tr, te = mk.between(p, *mk.TRAIN)[:: h // 10], mk.between(p, *mk.TEST)[:: h // 20]
            names, Ts = [str(n) for n in base["names"]], base["T"]
            wrong = lambda y, weeks: np.roll(y, 7 * weeks * mk.N_GRID)  # labels from whole weeks earlier
            for t in [len(Ts) - 1] if a.quick else sorted({1, len(Ts) // 2, len(Ts) - 1}):
                T = int(Ts[t])
                n = min(STEPS, max(100, T * PASSES // 32))
                kw = dict(width=WIDTH, steps=n, batch=max(8, T * PASSES // n))
                jobs, fits = [], []
                for name in [*NAMES, "placebo"]:
                    c = C["squared error" if name == "placebo" else name]
                    lr = float(
                        base["lrs"][base["best"][names.index("squared error" if name == "placebo" else name), t]]
                    )
                    for s in range(SEEDS[name]):
                        y = wrong(c.label, s + 1) if name == "placebo" else c.label
                        o = np.random.default_rng(1000 * t + s).permutation(tr)[:T]
                        jobs.append((name, s))
                        fits.append(Fit(X, y, LossSpec("mse"), X[te], order=o, lr=lr, seed=s, **kw))
                fc = {j: f[0][:, 0] for j, f in zip(jobs, swarm.run(fits, a.threads))}
                r = p.ret(h)[te]
                for name in [*NAMES, "placebo"]:
                    rec = {
                        "symbol": sym,
                        "h": h,
                        "T": T,
                        "rung": "full" if t == len(Ts) - 1 else "small" if t == 1 else "middle",
                        "choice": name,
                    }
                    rec["ic"] = np.mean([mk.corr(fc[name, s], r / sig[te]) for s in range(SEEDS[name])])
                    for d in DELAYS:
                        late = (r - p.ret(d)[te]) / sig[te]
                        rec[f"ic_after_{d:g}s"] = np.mean([mk.corr(fc[name, s], late) for s in range(SEEDS[name])])
                    g = np.mean([fc[name, s] for s in range(SEEDS[name])], 0) * sig[te]  # forecast back in basis points
                    g = g - np.median(g)
                    for q in (0.10, 0.01):
                        pick = np.abs(g) >= np.quantile(np.abs(g), 1 - q)
                        rec[f"edge_bp_top_{int(100 * q)}pct"] = float(np.mean(np.sign(g[pick]) * r[pick]))
                    out.append(rec)
            clock(f"{sym} {h}s")
    save("market_checks", {"rows": out}, a.quick)
    for h in (30, 60):
        for rung in ("small", "middle", "full"):
            for name in [*NAMES, "placebo"]:
                s = [r for r in out if (r["h"], r["rung"], r["choice"]) == (h, rung, name)]
                b = [r for r in out if (r["h"], r["rung"], r["choice"]) == (h, rung, "squared error")]
                if s:
                    keys = ["ic", *(f"ic_after_{d:g}s" for d in DELAYS)]
                    gain = " ".join(
                        f"{100 * (np.mean([x[k] for x in s]) / np.mean([x[k] for x in b]) - 1):+6.1f}%" for k in keys
                    )
                    print(
                        f"{h}s {rung:6s} {name:26s} IC {np.mean([x['ic'] for x in s]):.4f}  against squared error, delay 0/{'/'.join(map(str, DELAYS))} s: {gain}"
                        f"   edge top 10% {np.mean([x['edge_bp_top_10pct'] for x in s]):.2f} bp, top 1% {np.mean([x['edge_bp_top_1pct'] for x in s]):.2f} bp"
                    )


if __name__ == "__main__":
    main()
