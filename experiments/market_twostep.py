"""Exploratory (not registered): pretrain on the best label, fine-tune on the return.

The path-and-flow label is quiet but slightly biased; the return is unbiased but loud. So
learn the features from the first and correct them with the second. Fine-tuning starts from
the pretrained network with its output rescaled to predict the return, and uses the same
training rows again. "No fine-tuning" is one of the options the validation days may pick.

    python market_twostep.py [SYMBOL ...]     one .npz per symbol and horizon in data/twostep
"""

import sys
import time

import numpy as np
from common import ROOT, args, save
from market_measure import PASSES, STEPS, WIDTH

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin import swarm
from pricedin.swarm import LossSpec

only = [x for x in sys.argv[1:] if x.endswith("USDT")]
sys.argv = [x for x in sys.argv if x not in only]
OUT, LABEL, TUNE = ROOT / "data" / "twostep", "best label, path and flow", (0.0, 1e-4, 3e-4, 1e-3)


def rescale(w: np.ndarray, b: float) -> np.ndarray:
    """Multiply the network's output by b."""
    w = w.copy()
    w[-(WIDTH + 1) :] *= b
    return w


def cell(p, X, F, h, base, threads):
    C = ch.build(p, F, ["squared error", LABEL])
    z, y = C["squared error"].label, C[LABEL].label
    tr = mk.between(p, *mk.TRAIN)[:: max(1, h // 10)]
    va, te = (mk.between(p, *w)[:: max(1, h // 20)] for w in (mk.VALID, mk.TEST))
    Xv, Xt = X[va], X[te]
    names, Ts = [str(n) for n in base["names"]], base["T"]
    col = names.index(LABEL)
    M = np.full((len(Ts), 8, len(np.unique(p.day[te])), 6), np.nan)
    pick = np.zeros(len(Ts), int)
    for t, T in enumerate(Ts):
        T = int(T)
        ns = int(np.isfinite(base["moments"][0, t, :, 0, 0]).sum())
        n = min(STEPS, max(100, T * PASSES // 32))
        order = [
            np.random.default_rng(1000 * t + s).permutation(tr)[:T] for s in range(ns)
        ]  # the same rows as the main run
        kw = dict(width=WIDTH, steps=n, batch=max(8, T * PASSES // n))
        first = swarm.run(
            [
                swarm.Fit(
                    X,
                    y,
                    LossSpec("mse"),
                    X[np.sort(order[s][:100_000])],
                    order=order[s],
                    lr=float(base["lrs"][base["best"][col, t]]),
                    seed=s,
                    keep_weights=True,
                    **kw,
                )
                for s in range(ns)
            ],
            threads,
        )
        init = []
        for s, (f, w) in enumerate(first):
            g, r = f[0][:, 0], z[np.sort(order[s][:100_000])]
            init.append(rescale(w, max(0.0, float(np.cov(g, r)[0, 1] / g.var()))))
        jobs = [(j, s) for j in range(len(TUNE)) for s in range(ns)]
        fits = swarm.run(
            [
                swarm.Fit(
                    X, z, LossSpec("mse"), Xv, order=order[s], lr=TUNE[j], seed=s, init=init[s], keep_weights=True, **kw
                )
                for j, s in jobs
            ],
            threads,
        )
        v = np.full((len(TUNE), ns), np.nan)
        for (j, s), (f, _) in zip(jobs, fits):
            v[j, s] = mk.corr(f[0][:, 0], z[va])
        pick[t] = v.mean(1).argmax()
        w = {k: f[1] for k, f in zip(jobs, fits)}
        out = swarm.run(
            [
                swarm.Fit(X[:1], z[:1], LossSpec("mse"), Xt, width=WIDTH, steps=0, batch=1, init=w[pick[t], s])
                for s in range(ns)
            ],
            threads,
        )
        for s in range(ns):
            M[t, s] = pr.day_moments(out[s][0][:, 0], z[te], p.day[te])
        ic = np.sqrt(np.maximum(pr.corr2(M[t, :ns].sum(1)), 0)).mean()
        b = np.sqrt(np.maximum(pr.corr2(base["moments"][:, t, :ns].sum(2)), 0)).mean(1)
        print(
            f"    T={T:8d}  squared error {b[names.index('squared error')]:.4f}   path label {b[col]:.4f}   two-step {ic:.4f}   (rate {TUNE[pick[t]]:g})",
            flush=True,
        )
    return {"T": Ts, "moments": M, "pick": pick, "tune": TUNE}


def summarise(quick: bool) -> None:
    """Average IC gain over squared error, by share of the training data, with a bootstrap over markets and test days."""
    rng, cells = np.random.default_rng(0), {}
    for f in sorted(OUT.glob("*.npz")):
        two, base = np.load(f), np.load(ROOT / "data" / "measure" / f.name)
        names = [str(n) for n in base["names"]]
        pick = [names.index(n) for n in ("squared error", "shorter horizon", LABEL)]
        M = np.concatenate([base["moments"][pick], two["moments"][None]])  # [choice, T, seed, day, 6]
        cells[f.stem] = (two["T"], M)
    ic = lambda M, d: np.nanmean(np.sqrt(np.maximum(pr.corr2(M[:, :, :, d].sum(3)), 0)), 2)
    out = {}
    for h in (10, 30, 60):
        group = [v for k, v in cells.items() if k.endswith(f"_{h}")]
        if not group:
            continue
        n = min(len(T) for T, _ in group)
        gain = lambda M, d: (ic(M, d) / ic(M, d)[0] - 1)[:, -n:]
        g = np.mean([gain(M, np.arange(M.shape[3])) for _, M in group], 0)
        boot = []
        for _ in range(20 if quick else 300):
            b = [group[i] for i in rng.integers(0, len(group), len(group))]
            boot.append(np.mean([gain(M, rng.integers(0, M.shape[3], M.shape[3])) for _, M in b], 0))
        lo, hi = np.quantile(boot, [0.05, 0.95], 0)
        out[h] = {
            "share": [2.0 ** -(n - 1 - i) for i in range(n)],
            "T_full": [int(T[-1]) for T, _ in group],
            "markets": len(group),
            **{
                k: {"gain": g[i], "lo": lo[i], "hi": hi[i]}
                for i, k in enumerate(("squared error", "shorter horizon", "path label", "two-step"))
            },
        }
        print(f"--- {h} s, IC gain over squared error by share of the data")
        for k in ("shorter horizon", "path label", "two-step"):
            print(f"{k:16s} " + " ".join(f"{100 * v:+6.1f}" for v in out[h][k]["gain"]))
        print(f"{'  90% interval':16s} " + " ".join(f"{100 * u:+.1f}/{100 * v:+.1f}" for u, v in zip(lo[3], hi[3])))
    save("market_twostep", out, quick)


if __name__ == "__main__":
    a = args()
    OUT.mkdir(parents=True, exist_ok=True)
    for sym in only or mk.SYMBOLS:
        p, X = mk.cached(sym), None
        for h in (10, 30, 60):
            src, dst, t0 = ROOT / "data" / "measure" / f"{sym}_{h}.npz", OUT / f"{sym}_{h}.npz", time.time()
            if not src.exists() or dst.exists():
                continue
            F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
            X = sc(np.asarray(p.X)) if X is None else X
            r = cell(p, X, F, h, np.load(src), a.threads)
            np.savez_compressed(dst, **{k: np.asarray(v) for k, v in r.items()})
            print(f"{sym} {h}s done in {time.time() - t0:.0f}s", flush=True)
    summarise(a.quick)
