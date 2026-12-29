"""What the ten markets look like, in training and in test: tick size, zero returns, typical moves,
and how much of the squared error the largest one percent of one-minute moves own.

Prices of coins rose from late 2023 on, so ticks shrank against them and exact zeros became
rarer. That is the drift in the noise law that the registered prices could not know about.
"""

import numpy as np
from common import ROOT, args, save

from pricedin import market as mk

a, rows = args(), []


def top_share(r, share=0.01):
    """Share of the sum of squares held by the largest `share` of the entries."""
    q = np.sort(np.square(r, dtype=np.float64))[::-1]
    return q[: int(len(q) * share)].sum() / q.sum()


for sym in mk.SYMBOLS[1:2] if a.quick else mk.SYMBOLS:
    p = mk.cached(sym)
    rec = {"symbol": sym}
    for name, period in (("train", mk.TRAIN), ("test", mk.TEST)):
        i = mk.between(p, *period)
        rec[name] = {
            "samples": len(i),
            "tick_bp": np.median(p.ticks[i]),
            "zero": {h: np.mean(p.ret(h)[i] == 0) for h in (10, 30, 60)},
            "sd_bp": {h: np.std(p.ret(h)[i]) for h in (10, 30, 60)},
        }
    F, _ = np.load(ROOT / "data" / "frozen" / f"{sym}_60.npy", allow_pickle=True)
    i = mk.between(p, *mk.TRAIN)[::6]
    rec["top_1pct"] = {"raw": top_share(p.ret(60)[i]), "normalised": top_share(p.ret(60)[i] / F.vol.sigma(p)[i])}
    rows.append(rec)
    print(
        f"{sym:9s} tick {rec['train']['tick_bp']:.2f} -> {rec['test']['tick_bp']:.2f} bp   zero 10-s returns "
        f"{100 * rec['train']['zero'][10]:.0f}% -> {100 * rec['test']['zero'][10]:.0f}%   60-s move {rec['train']['sd_bp'][60]:.1f} -> {rec['test']['sd_bp'][60]:.1f} bp"
    )
save("market_describe", {"rows": rows}, a.quick)
