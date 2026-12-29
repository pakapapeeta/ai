"""Robustness: would a wider learning-rate grid change the real-data conclusions?

The registered protocol tried rates of 0.001, 0.003 and 0.009. Some labels often picked an
end of that range. Here three of them are trained again with 0.0003 to 0.027 at three sample
sizes, and we compare the test IC picked from the wide grid with the registered one.
"""

import numpy as np
from common import ROOT, Clock, args, save
from market_measure import LRS, PASSES, STEPS, WIDTH, ladder

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import swarm

a, clock = args(), Clock()
WIDE = (3e-4, *LRS, 2.7e-2)
NAMES = ["squared error", "16 tokens, matched", "best label, path and flow"]
rows = []
for sym in mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS:
    p, X = mk.cached(sym), None
    for h in (10, 30, 60):
        F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
        X = sc(np.asarray(p.X)) if X is None else X
        C = ch.build(p, F, NAMES)
        z = C["squared error"].label
        tr = mk.between(p, *mk.TRAIN)[:: h // 10]
        va, te = (mk.between(p, *w)[:: max(1, h // 20)] for w in (mk.VALID, mk.TEST))
        Xe, nv = X[np.r_[va, te]], len(va)
        for rung, T, S in (("full", len(tr), 2), ("sixteenth", len(tr) // 16, 4), ("smallest", ladder(len(tr))[0], 8)):
            n = min(STEPS, max(100, T * PASSES // 32))
            jobs = [(c, j, s) for c in NAMES for j in range(len(WIDE)) for s in range(S)]
            kw = dict(width=WIDTH, steps=n, batch=max(8, T * PASSES // n))
            fits = [
                swarm.Fit(
                    X,
                    C[c].label,
                    C[c].spec,
                    Xe,
                    order=np.random.default_rng(s).permutation(tr)[:T],
                    lr=WIDE[j],
                    seed=s,
                    **kw,
                )
                for c, j, s in jobs
            ]
            ic = np.zeros((len(NAMES), len(WIDE), S, 2))
            for (c, j, s), f in zip(jobs, swarm.run(fits, a.threads)):
                g = f[0][:, C[c].read if c != "16 tokens, matched" else 0]  # expected-value readout for the token model
                ic[NAMES.index(c), j, s] = mk.corr(g[:nv], z[va]), mk.corr(g[nv:], z[te])
            m = ic.mean(2)
            for i, c in enumerate(NAMES):
                narrow = 1 + int(m[i, 1:4, 0].argmax())
                wide = int(m[i, :, 0].argmax())
                rows.append(
                    {
                        "symbol": sym,
                        "h": h,
                        "rung": rung,
                        "choice": c,
                        "narrow": m[i, narrow, 1],
                        "wide": m[i, wide, 1],
                        "rate": WIDE[wide],
                    }
                )
        clock(f"{sym} {h}s")
save("market_rates", {"rates": WIDE, "rows": rows}, a.quick)
for h in (10, 30, 60):
    for rung in ("smallest", "sixteenth", "full"):
        for c in NAMES:
            s = [r for r in rows if (r["h"], r["rung"], r["choice"]) == (h, rung, c)]
            if s:
                d = np.mean([r["wide"] / r["narrow"] - 1 for r in s])
                print(
                    f"{h}s {rung:10s} {c:28s} wide grid changes test IC by {100 * d:+.1f}%, picks an outer rate in {sum(r['rate'] in (WIDE[0], WIDE[-1]) for r in s)}/{len(s)}"
                )
