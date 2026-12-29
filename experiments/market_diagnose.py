"""Post hoc, not registered: why did robust losses fall short of their registered price?

The registration priced labels with a ridge pilot. A linear forecast cannot represent a
signal that only shows in unusual states of the market, and if such states are followed by
large moves, that part of the signal lives in the tails, which robust losses discard. Here
every choice is priced again with a network as the pilot (squared error, first 120 days),
on the same later training days as the registration. We also record the average forecast
behind returns of each size, for both pilots: a location shift would bend it back in the
tails, a tail signal would not. Last, the alignment A is measured again with networks in
place of ridge: train on each choice for 120 days, score on the later training days.

That alignment is measured with finite data, so it still contains some of the price: a quiet
label looks a little better aligned than it is. No correction is made for that.
"""

import json

import numpy as np
from common import RESULTS, ROOT, Clock, args, save

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin import swarm
from pricedin.swarm import Fit, LossSpec

a, clock = args(), Clock()
EDGES = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, -0.1, 0.1, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
reg = json.loads((RESULTS / "market_predicted_prices.json").read_text())
out = {}
for sym in mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS:
    p, X = mk.cached(sym), None
    for h in (10, 30, 60):
        F, sc = np.load(ROOT / "data" / "frozen" / f"{sym}_{h}.npy", allow_pickle=True)
        tr = mk.between(p, *mk.TRAIN)
        X = sc(np.asarray(p.X[: tr[-1] + 1])) if X is None else X
        C = ch.build(p, F)
        z = C["squared error"].label
        first, later = tr[p.day[tr] < 120], tr[p.day[tr] >= 120][:: max(1, h // 10)]
        n, T = 600, len(first)
        net = [
            Fit(
                X,
                z[: len(X)],
                LossSpec("mse"),
                X[later],
                order=np.random.default_rng(s).permutation(first),
                width=64,
                steps=n,
                batch=2 * T // n,
                lr=3e-3,
                seed=s,
            )
            for s in range(4)
        ]
        f = np.mean([o[0][:, 0] for o in swarm.run(net, a.threads)], 0)
        lin = ch.apply_ridge(X[later], ch.ridge(X[first], z[first]))
        zl, day = z[later], p.day[later]
        b = np.searchsorted(EDGES, zl, side="right")
        shape = {k: pr.binned_mean(EDGES, zl, (g - g.mean()) / g.std()) for k, g in (("network", f), ("ridge", lin))}
        out[f"{sym}|{h}"] = {
            "ic_network": mk.corr(f, zl),
            "ic_ridge": mk.corr(lin, zl),
            "T0": T / (h / 10),
            "prices": {
                n: dict(zip(("price", "lo", "hi"), pr.price(c.pull[later], zl, f, day, boot=300))) for n, c in C.items()
            },
            "z_mid": pr.binned_mean(EDGES, zl, zl),
            "count": np.bincount(b, minlength=len(EDGES) + 1),
            "forecast_given_return": shape,
        }
        jobs = [n for n in C if n != "16 tokens, mean"]
        fits = [
            Fit(
                X,
                C[n].label[: len(X)],
                C[n].spec,
                X[later],
                w=None if C[n].weight is None else C[n].weight[: len(X)],
                order=np.random.default_rng(s).permutation(first),
                width=64,
                steps=600,
                batch=2 * T // 600,
                lr=3e-3,
                seed=s,
            )
            for n in jobs
            for s in range(2)
        ]
        fc = swarm.run(fits, a.threads)
        ic = {n: np.mean([mk.corr(fc[2 * i + s][0][:, C[n].read], zl) for s in range(2)]) for i, n in enumerate(jobs)}
        i16 = jobs.index("16 tokens, matched")
        ic["16 tokens, mean"] = np.mean([mk.corr(fc[2 * i16 + s][0][:, 0], zl) for s in range(2)])
        out[f"{sym}|{h}"]["A_network"] = {n: ic[n] / ic["squared error"] for n in C}
        r = out[f"{sym}|{h}"]
        clock(
            f"{sym} {h}s IC network {r['ic_network']:.3f} ridge {r['ic_ridge']:.3f} | "
            + "  ".join(
                f"{n}: {reg[f'{sym}|{h}']['prices'][n]['price']:.2f}->{r['prices'][n]['price']:.2f}"
                for n in ("Huber", "direction only", "shorter horizon", "best label, path and flow")
            )
        )
save("market_diagnosis", {"edges": EDGES, "cells": out}, a.quick)
