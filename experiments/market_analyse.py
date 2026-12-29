"""Step 3 on real data: turn test-period scores into measured prices and set them beside the
prices committed in step 1. Confidence intervals resample whole test days and seeds.
"""
import json

import numpy as np

from common import RESULTS, ROOT, args, save
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin.choices import ORDER
from pricedin.synth import shift

a = args()
BOOT = 20 if a.quick else 300
pred = json.loads((RESULTS / "market_predicted_prices.json").read_text())
rng = np.random.default_rng(0)
cells, IC = {}, {}


def ic_curves(M, days=None, resample_seeds=False):
    """[choice, T] mean IC over seeds from per-day moments [choice, T, seed, day, 6]."""
    if days is not None:
        M = M[:, :, :, days]
    c = pr.corr2(M.sum(3))
    c = np.sign(c) * np.sqrt(np.abs(c))
    out = np.empty(c.shape[:2])
    for t in range(c.shape[1]):
        n = int(np.isfinite(c[0, t]).sum())
        out[:, t] = c[:, t, rng.integers(0, n, n) if resample_seeds else slice(0, n)].mean(1)
    return out


def reach(logT, ref, cur):
    """How much data `cur` needs to match the reference at full data, as a fraction of it."""
    goal = ref[-1]
    if cur.max() < goal:
        return np.nan
    i = int(np.argmax(cur >= goal))
    if i == 0:
        return np.nan
    t = logT[i - 1] + (goal - cur[i - 1]) / (cur[i] - cur[i - 1]) * (logT[i] - logT[i - 1])
    return float(np.exp(t - logT[-1]))


for key, p in pred.items():
    sym, h = key.split("|")
    f = ROOT / "data" / "measure" / f"{sym}_{h}.npz"
    if not f.exists():
        continue
    d = np.load(f, allow_pickle=False)
    names, M, T = [str(n) for n in d["names"]], d["moments"], d["T"]
    lt, r = np.log(T.astype(float)), names.index("squared error")
    C = ic_curves(M)
    B = [ic_curves(M, rng.integers(0, M.shape[3], M.shape[3]), True) for _ in range(BOOT)]
    IC[key] = {"T": T, "ic": {n: C[i] for i, n in enumerate(names)}}
    for i, n in enumerate(names):
        safe = lambda c: np.maximum(c, 1e-4)
        k = shift(lt, safe(C[r]), safe(C[i])) if i != r else 1.0
        b = np.array([shift(lt, safe(c[r]), safe(c[i])) if i != r else 1.0 for c in B])
        full = np.array([c[i, -1] / c[r, -1] for c in B])
        cells[f"{key}|{n}"] = {
            "symbol": sym, "h": int(h), "choice": n, "predicted": p["prices"][n]["price"], "p_lo": p["prices"][n]["lo"], "p_hi": p["prices"][n]["hi"],
            "measured": k, "lo": np.nanquantile(b, 0.05) if np.isfinite(b).any() else np.nan, "hi": np.nanquantile(b, 0.95) if np.isfinite(b).any() else np.nan,
            "ic_full": C[i, -1], "ic_gain": C[i, -1] / C[r, -1] - 1, "gain_lo": np.quantile(full, 0.05) - 1, "gain_hi": np.quantile(full, 0.95) - 1,
            "reach": reach(lt, C[r], C[i]), "lr": d["lrs"][d["best"][i]]}

rows = list(cells.values())
print(f"{len(IC)} symbol-horizon cells\n")
summary = {}
for h in (10, 30, 60):
    print(f"--- {h}s horizon: geometric mean over symbols")
    for n in ORDER:
        s = [c for c in rows if c["h"] == h and c["choice"] == n]
        if not s:
            continue
        lp, lm = np.log([c["predicted"] for c in s]), np.log([c["measured"] if np.isfinite(c["measured"]) else np.nan for c in s])
        g = [c["ic_gain"] for c in s]
        rec = {"predicted": np.exp(lp.mean()), "measured": np.exp(np.nanmean(lm)), "se": np.nanstd(lm) / np.sqrt(max(1, np.isfinite(lm).sum())), "n": int(np.isfinite(lm).sum()),
               "ic_full": np.mean([c["ic_full"] for c in s]), "ic_gain": np.mean(g), "reach": np.nanmedian([c["reach"] for c in s]) if np.isfinite([c["reach"] for c in s]).any() else np.nan}
        summary[f"{h}|{n}"] = rec
        print(f"{n:26s} predicted {rec['predicted']:6.2f}  measured {rec['measured']:6.2f} (x/ {np.exp(rec['se']):.2f}, n={rec['n']})  IC {rec['ic_full']:.4f} ({100 * rec['ic_gain']:+.1f}%)  matches full-data MSE with {100 * rec['reach']:.0f}% of the data")
skip = {"squared error"}
ok = [c for c in rows if c["choice"] not in skip and np.isfinite(c["measured"])]
if ok:
    p_, m_ = np.log([c["predicted"] for c in ok]), np.log([c["measured"] for c in ok])
    print(f"\n{len(ok)} comparisons: log-correlation {np.corrcoef(p_, m_)[0, 1]:.3f}, median error {100 * (np.exp(np.median(np.abs(m_ - p_))) - 1):.0f}%")
save("market_measured_prices", {"cells": rows, "summary": summary, "curves": IC}, a.quick)
