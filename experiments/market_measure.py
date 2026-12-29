"""Step 2 on real data: train on nested sample sizes, score on an untouched test period.

    python market_measure.py [SYMBOL ...]      one .npz per symbol and horizon in data/measure

For every training choice, sample size T, learning rate and seed, a two-layer network is
trained on T random training rows and forecasts the validation and test days. The rate is
picked on validation days for each choice separately. Scores are kept as per-day moments,
so confidence intervals can resample whole test days.
"""

import sys
import time

import numpy as np
from common import ROOT, args

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin import swarm

only = [x for x in sys.argv[1:] if x.endswith("USDT")]
sys.argv = [x for x in sys.argv if x not in only]
OUT = ROOT / "data" / "measure"

LRS = (1e-3, 3e-3, 9e-3)
WIDTH, STEPS, PASSES = 64, 600, 2  # picked for the squared-error baseline alone, on validation days
SMALLEST = 1900  # bottom rung of the ladder of sample sizes


def ladder(n: int, smallest: int = SMALLEST) -> list[int]:
    T = [n]
    while T[-1] // 2 >= smallest:
        T.append(T[-1] // 2)
    return T[::-1]


def seeds_for(T: int) -> int:
    return 8 if T <= 70_000 else 4 if T <= 700_000 else 2


def measure(
    p,
    X,
    F,
    h,
    *,
    names=None,
    Ts=None,
    seeds=seeds_for,
    lrs=LRS,
    width=WIDTH,
    steps=STEPS,
    passes=PASSES,
    threads=None,
    C=None,
    target=None,
):
    """Per-day score moments [choice, T, seed, day, 6]; seeds a rung does not use are NaN."""
    C = C or ch.build(p, F, names)
    z = ((p.ret(h) if target is None else target) / F.vol.sigma(p)).astype(np.float32)
    tr = mk.between(p, *mk.TRAIN)[:: max(1, h // 10)]
    va, te = (mk.between(p, *w)[:: max(1, h // 20)] for w in (mk.VALID, mk.TEST))
    Xv, Xt = X[va], X[te]
    Ts = Ts or ladder(len(tr))
    fitted = [n for n in C if not (n == "16 tokens, mean" and "16 tokens, matched" in C)]  # one network, two readouts
    col, S = {n: i for i, n in enumerate(C)}, max(seeds(T) for T in Ts)
    M = np.full((len(C), len(Ts), S, len(np.unique(p.day[te])), 6), np.nan)
    V, best = np.full((len(C), len(Ts), len(lrs), S), np.nan), np.zeros((len(C), len(Ts)), int)
    for t, T in enumerate(Ts):
        ns, n = seeds(T), min(steps, max(100, T * passes // 32))
        order = [np.random.default_rng(1000 * t + s).permutation(tr)[:T] for s in range(ns)]
        kw = lambda c, s, lr: dict(
            loss=C[c].spec, w=C[c].weight, width=width, steps=n, batch=max(8, T * passes // n), lr=lr, seed=s
        )
        jobs = [(c, j, s) for c in fitted for j in range(len(lrs)) for s in range(ns)]
        fits = swarm.run(
            [
                swarm.Fit(X, C[c].label, Xe=Xv, order=order[s], keep_weights=True, **kw(c, s, lrs[j]))
                for c, j, s in jobs
            ],
            threads,
        )
        weights = {}
        for (c, j, s), (f, w) in zip(jobs, fits):
            weights[c, j, s] = w
            for name in (
                ("16 tokens, matched", "16 tokens, mean")
                if c == "16 tokens, matched" and "16 tokens, mean" in C
                else (c,)
            ):
                V[col[name], t, j, s] = mk.corr(f[0][:, C[name].read], z[va])
        best[:, t] = np.nan_to_num(V[:, t, :, :ns].mean(-1), nan=-np.inf).argmax(-1)  # a diverged rate never wins
        # Only the rate chosen on validation days ever sees the test days.
        jobs = [(c, s) for c in C for s in range(ns)]
        net = lambda c: "16 tokens, matched" if c == "16 tokens, mean" and "16 tokens, matched" in C else c
        tests = swarm.run(
            [
                swarm.Fit(
                    X[:1],
                    C[c].label[:1],
                    Xe=Xt,
                    init=weights[net(c), best[col[c], t], s],
                    **{**kw(c, s, 0.0), "w": None, "steps": 0, "batch": 1},
                )
                for c, s in jobs
            ],
            threads,
        )
        for (c, s), f in zip(jobs, tests):
            M[col[c], t, s] = pr.day_moments(f[0][:, C[c].read], z[te], p.day[te])
        ic = np.sqrt(np.maximum(pr.corr2(M[:, t, :ns].sum(2)), 0)).mean(1)
        print(f"    T={T:8d} " + " ".join(f"{v:.4f}" for v in ic), flush=True)
    return {"names": list(C), "T": Ts, "moments": M, "valid": V, "best": best, "lrs": lrs}


def main():
    a = args()
    OUT.mkdir(parents=True, exist_ok=True)
    for sym in only or mk.SYMBOLS:
        p, X = mk.cached(sym), None
        for h in (10, 30, 60):
            dst, t0 = OUT / f"{sym}_{h}.npz", time.time()
            if dst.exists() and not a.quick:
                continue
            F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
            if X is None:
                X = sc(np.asarray(p.X))
            kw = dict(seeds=lambda T: 1, Ts=[2000, 8000], lrs=(3e-3,)) if a.quick else {}
            r = measure(p, X, F, h, threads=a.threads, **kw)
            if not a.quick:
                np.savez_compressed(dst, **{k: np.asarray(v) for k, v in r.items()})
            print(f"{sym} {h}s done in {time.time() - t0:.0f}s", flush=True)
            if a.quick:
                return


if __name__ == "__main__":
    main()
