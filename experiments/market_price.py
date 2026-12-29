"""Step 1 on real data: price every training choice BEFORE training any market model on it.

Uses training days only (2023-05-18 to 2023-12-31), split in time order:
    first 60 days   a ridge regression on squared error becomes the pilot forecast
    next 60 days    bin edges, readouts and the outcome model are estimated
    the rest        prices, with a bootstrap over days
A price covers a label's noise, not its bias: a label can be easy to predict because it
rewards the wrong thing. So each label also gets one ridge solve (first 120 days, applied to
its pulls) and we record how well that linear forecast predicts the return actually wanted.

The output is committed before experiments/market_measure.py is run.
"""

import numpy as np
from common import ROOT, Clock, args, save

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr

HORIZONS = (10, 30, 60)
FROZEN = ROOT / "data" / "frozen"  # exactly what market_measure.py will train with


def freeze(p: mk.Panel, h: int):
    """Volatility model, scaler, pilot and frozen choice parameters; deterministic."""
    tr = mk.between(p, *mk.TRAIN)
    d = p.day[tr]
    P1, P2, P3 = tr[d < 60], tr[(d >= 60) & (d < 120)], tr[d >= 120]
    vol = mk.VolModel.fit(p, tr[::3], h)
    sc = mk.Scaler.fit(p.X, tr[::11])
    z = p.ret(h) / vol.sigma(p)
    return vol, sc, z, P1, P2, P3


def main():
    a, clock = args(), Clock()
    out = {}
    print("columns: " + " | ".join(ch.ORDER))
    for sym in mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS:
        p = mk.cached(sym)
        X = None
        for h in HORIZONS[:1] if a.quick else HORIZONS:
            vol, sc, z, P1, P2, P3 = freeze(p, h)
            if X is None:
                last = P3[-1] + 1  # nothing after the training period is even scaled here
                X = sc(np.asarray(p.X[:last]))
            pilots = {"squared error": ch.ridge(X[P1], z[P1]), "direction": ch.ridge(X[P1], np.sign(z[P1]))}
            f = {k: np.r_[ch.apply_ridge(X, w), np.zeros(len(z) - last, np.float32)] for k, w in pilots.items()}
            F = ch.fit(p, h, vol, f["squared error"], P2)
            FROZEN.mkdir(parents=True, exist_ok=True)
            np.save(FROZEN / f"{sym}_{h}.npy", np.array([F, sc], dtype=object), allow_pickle=True)
            C = ch.build(p, F)
            S = P3[:: max(1, h // 10)]
            rec = {
                "n": len(S),
                "days": int(len(np.unique(p.day[S]))),
                "zero_share": float(np.mean(z[S] == 0)),
                "pilot_ic": mk.corr(f["squared error"][S], z[S]),
                "kish_raw": float(
                    np.mean(vol.sigma(p)[S].astype(float) ** 2) ** 2 / np.mean(vol.sigma(p)[S].astype(float) ** 4)
                ),
                "vol_beta": vol.beta,
                "prices": {},
            }
            lin = np.r_[P1, P2]
            W = ch.ridge(X[lin], np.stack([c.pull[lin] for c in C.values()], 1))
            for j, (name, c) in enumerate(C.items()):
                k, lo, hi = pr.price(c.pull[S], z[S], f["squared error"][S], p.day[S])
                alt = pr.price(c.pull[S], z[S], f["direction"][S], p.day[S], boot=2)[0]
                rec["prices"][name] = {
                    "price": k,
                    "lo": lo,
                    "hi": hi,
                    "other_pilot": alt,
                    "ridge_ic": mk.corr(ch.apply_ridge(X[S], W[:, j]), z[S]),
                }
            out[f"{sym}|{h}"] = rec
            print(" " * 25 + "ridge IC " + " ".join(f"{v['ridge_ic']:.3f}" for v in rec["prices"].values()))
            clock(
                f"{sym} {h:2d}s  pilot IC {rec['pilot_ic']:.3f}  zeros {rec['zero_share']:.2f}  "
                + " ".join(f"{v['price']:.2f}" for v in rec["prices"].values())
            )
    save("market_predicted_prices", out, a.quick)


if __name__ == "__main__":
    main()
