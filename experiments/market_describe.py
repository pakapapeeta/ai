"""What the ten markets look like, in training and in test: tick size, zero returns, typical moves.

Prices of coins rose from late 2023 on, so ticks shrank against them and exact zeros became
rarer. That is the drift in the noise law that the registered prices could not know about.
"""

import numpy as np
from common import args, save

from pricedin import market as mk

a, rows = args(), []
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
    rows.append(rec)
    print(
        f"{sym:9s} tick {rec['train']['tick_bp']:.2f} -> {rec['test']['tick_bp']:.2f} bp   zero 10-s returns "
        f"{100 * rec['train']['zero'][10]:.0f}% -> {100 * rec['test']['zero'][10]:.0f}%   60-s move {rec['train']['sd_bp'][60]:.1f} -> {rec['test']['sd_bp'][60]:.1f} bp"
    )
save("market_describe", {"rows": rows}, a.quick)
