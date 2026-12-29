"""Exploratory: put the delay into the label.

market_checks.py shows that the registered path labels lean on the first seconds of a move,
which nobody with a second of latency can earn. Here every clock starts one second after the
forecast: the target is the return from one second to sixty, and the path label only sees
what happens after that first second (prices, realised volatility and leaders, no order
flow). Prices are computed first, from training days, by the registered recipe.

    python market_latency.py [SYMBOL ...]     one .npz per symbol in data/latency
"""

import sys
import time
from dataclasses import replace

import numpy as np
from common import ROOT, args, save
from market_measure import measure

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin.synth import shift

only = [x for x in sys.argv[1:] if x.endswith("USDT")]
sys.argv = [x for x in sys.argv if x not in only]
a = args()
DELAY, H, OUT = 1, 60, ROOT / "data" / "latency"
NAMES = ["squared error", "shorter horizon", "best label, price path"]


def late(p: mk.Panel) -> mk.Panel:
    """The same panel with every future price change measured from one second after the forecast."""
    path, lead = np.array(p.path), np.array(p.lead)
    after, lead_after = np.array(mk.PATH_S) > DELAY, np.array(mk.LEAD_S) > DELAY
    path = np.where(after, path - path[:, [mk.PATH_S.index(DELAY)]], 0).astype(np.float32)
    lead = np.where(lead_after, lead - lead[:, :, [mk.LEAD_S.index(DELAY)]], 0).astype(np.float32)
    return replace(p, path=path, lead=lead)


def one(sym):
    p = late(mk.cached(sym))
    tr = mk.between(p, *mk.TRAIN)
    d = p.day[tr]
    P1, P2, P3 = tr[d < 60], tr[(d >= 60) & (d < 120)], tr[d >= 120]
    vol, sc = mk.VolModel.fit(p, tr[::3], H), mk.Scaler.fit(p.X, tr[::11])
    X = sc(np.asarray(p.X))
    z = p.ret(H) / vol.sigma(p)
    pilot = ch.apply_ridge(X, ch.ridge(X[P1], z[P1]))
    F = ch.fit(p, H, vol, pilot, P2)
    C, S, lin = ch.build(p, F, NAMES), P3[:: H // 10], np.r_[P1, P2]
    W = ch.ridge(X[lin], np.stack([c.pull[lin] for c in C.values()], 1))
    price = np.array([pr.price(c.pull[S], z[S], pilot[S], p.day[S], boot=2)[0] for c in C.values()])
    ic = np.array([mk.corr(ch.apply_ridge(X[S], W[:, j]), z[S]) for j in range(len(C))])
    print(
        f"{sym}: priced " + "  ".join(f"{n} {k:.1f} (A {v / ic[0]:.2f})" for n, k, v in zip(C, price, ic)), flush=True
    )
    return {"kappa": price, "A": ic / ic[0], **measure(p, X, F, H, C=C, threads=a.threads)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for sym in only or (mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS):
        dst, t0 = OUT / f"{sym}.npz", time.time()
        if not dst.exists():
            r = one(sym)
            np.savez_compressed(dst, **{k: np.asarray(v) for k, v in r.items()})
            print(f"{sym} done in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        d = np.load(f)
        c = pr.corr2(d["moments"].sum(3))
        ic = np.nanmean(np.sign(c) * np.sqrt(np.abs(c)), 2)
        lt = np.log(d["T"].astype(float))
        for i, n in enumerate(NAMES):
            k = shift(lt, np.maximum(ic[0], 1e-4), np.maximum(ic[i], 1e-4) / d["A"][i]) if i else 1.0
            rows.append(
                {
                    "symbol": f.stem,
                    "choice": n,
                    "kappa": d["kappa"][i],
                    "A": d["A"][i],
                    "measured": k,
                    "T": d["T"],
                    "ic": ic[i],
                    "gain": ic[i] / ic[0] - 1,
                }
            )
    save("market_latency", {"delay": DELAY, "h": H, "rows": rows}, a.quick)
    for n in NAMES[1:]:
        s = [r for r in rows if r["choice"] == n]
        g = np.mean([r["gain"] for r in s], 0)
        print(
            f"{n:26s} registered-style price {np.exp(np.mean(np.log([r['kappa'] for r in s]))):.1f}, measured {np.exp(np.nanmean(np.log([r['measured'] for r in s]))):.1f}; IC gain by T: "
            + " ".join(f"{100 * v:+.1f}%" for v in g)
        )
