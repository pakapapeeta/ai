"""Post hoc: where do robust losses lose their correlation, in ordinary moves or in large ones?

Split each test return into a body and an excess, z = clip(z, -2, 2) + rest. Train squared
error, Huber and direction-only on all the data at the rates chosen in market_measure.py,
and correlate their forecasts with the return, the body and the excess. If robust losses
miss a signal that only shows in large moves, they should match squared error on the body
and fall behind on the excess.
"""

import numpy as np
from common import ROOT, Clock, args, save
from market_measure import PASSES, STEPS, WIDTH

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import swarm

a, clock = args(), Clock()
NAMES, CUT, SEEDS, rows = ["squared error", "Huber", "direction only"], 2.0, 3, []
for sym in mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS:
    p, X = mk.cached(sym), None
    for h in (10, 30, 60):
        F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
        X = sc(np.asarray(p.X)) if X is None else X
        base, C = np.load(ROOT / "data" / "measure" / f"{sym}_{h}.npz"), ch.build(p, F, NAMES)
        names, z = [str(n) for n in base["names"]], C["squared error"].label
        tr, te = mk.between(p, *mk.TRAIN)[:: h // 10], mk.between(p, *mk.TEST)[:: max(1, h // 20)]
        n = min(STEPS, max(100, len(tr) * PASSES // 32))
        jobs = [(c, s) for c in NAMES for s in range(SEEDS)]
        fits = [
            swarm.Fit(
                X,
                C[c].label,
                C[c].spec,
                X[te],
                order=np.random.default_rng(s).permutation(tr),
                width=WIDTH,
                steps=n,
                batch=max(8, len(tr) * PASSES // n),
                lr=float(base["lrs"][base["best"][names.index(c), -1]]),
                seed=s,
            )
            for c, s in jobs
        ]
        body = np.clip(z[te], -CUT, CUT)
        parts = {"return": z[te], "body": body, "excess": z[te] - body}
        ic = {(c, k): [] for c in NAMES for k in parts}
        for (c, _), f in zip(jobs, swarm.run(fits, a.threads)):
            for k, y in parts.items():
                ic[c, k].append(mk.corr(f[0][:, 0], y))
        rows += [{"symbol": sym, "h": h, "choice": c, "part": k, "ic": np.mean(v)} for (c, k), v in ic.items()]
        clock(f"{sym} {h}s")
save("market_tails", {"cut": CUT, "rows": rows}, a.quick)
for h in (10, 30, 60):
    for c in NAMES[1:]:
        q = lambda c, k: np.array([r["ic"] for r in rows if (r["h"], r["choice"], r["part"]) == (h, c, k)])
        print(
            f"{h}s {c:15s} IC against squared error: "
            + "  ".join(
                f"{k} {100 * np.mean(q(c, k) / q(NAMES[0], k) - 1):+.1f}%" for k in ("return", "body", "excess")
            )
        )
