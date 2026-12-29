"""Step 3 on real data: set measured learning curves beside the registered predictions.

Two comparisons.
  Price.   The sideways shift between a choice's learning curve, divided by its registered
           alignment A, and the squared-error curve, against the registered price.
  Curve.   The registered formula IC(choice, T) = A x IC(squared error, kappa T) at every
           sample size, against the null that the choice makes no difference.
Where kappa T exceeds the data, the squared-error curve is extended with a fitted
three-parameter law. Intervals resample whole test days and seeds.
"""

import json

import numpy as np
from common import RESULTS, ROOT, args, save
from scipy.optimize import least_squares

from pricedin import pricing as pr
from pricedin.choices import ORDER
from pricedin.synth import shift

a = args()
BOOT = 20 if a.quick else 300
RETURN_ONLY = [
    "clipped at 3",
    "Huber",
    "direction only",
    "Student-t",
    "3 tokens",
    "16 tokens, mean",
    "16 tokens, matched",
    "best label, return only",
]
OTHER_OUTCOME = ["shorter horizon", "realised-vol label", "best label, price path", "best label, path and flow"]
pred = json.loads((RESULTS / "market_predicted_prices.json").read_text())
rng = np.random.default_rng(0)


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


def extend(lt, ic):
    """IC as a function of log T: interpolated inside the data, I / sqrt(1 + (T0/T)^b) beyond."""
    law = lambda q, x: q[0] - 0.5 * np.log1p(np.exp(np.clip(np.exp(q[2]) * (q[1] - x), -50, 50)))
    y = np.log(np.maximum(ic, 1e-4))
    q = min(
        (
            least_squares(
                lambda q: law(q, lt) - y,
                [y[-1] + 0.05, lt[0], np.log(b)],
                bounds=([-12, -5, np.log(0.15)], [0, 20, np.log(1.5)]),
            )
            for b in (0.3, 0.7)
        ),
        key=lambda r: r.cost,
    ).x
    lift = y[-1] - law(q, lt[-1])  # join smoothly at the last measured point
    return lambda x: np.where(x <= lt[-1], np.interp(x, lt, ic, left=np.nan), np.exp(law(q, x) + lift))


def reach(lt, ref, cur):
    """Share of the data with which `cur` matches squared error trained on all of it."""
    if cur.max() < ref[-1]:
        return np.nan
    i = int(np.argmax(cur >= ref[-1]))
    if i == 0:
        return np.nan
    t = lt[i - 1] + (ref[-1] - cur[i - 1]) / (cur[i] - cur[i - 1]) * (lt[i] - lt[i - 1])
    return float(np.exp(t - lt[-1]))


rows, IC, law_err = [], {}, []
for key, p in pred.items():
    sym, h = key.split("|")
    f = ROOT / "data" / "measure" / f"{sym}_{h}.npz"
    if not f.exists():
        continue
    d = np.load(f)
    names, M, T = [str(n) for n in d["names"]], d["moments"], d["T"]
    lt, r = np.log(T.astype(float)), names.index("squared error")
    C = ic_curves(M)
    B = [ic_curves(M, rng.integers(0, M.shape[3], M.shape[3]), True) for _ in range(BOOT)]
    base = extend(lt, C[r])
    A = np.array([p["prices"][n]["ridge_ic"] / p["prices"]["squared error"]["ridge_ic"] for n in names])
    K = np.array([p["prices"][n]["price"] for n in names])
    IC[key] = {
        "T": T,
        "names": names,
        "ic": C,
        "A": A,
        "kappa": K,
        "predicted": np.stack([aa * base(lt + np.log(max(k, 1e-6))) for aa, k in zip(A, K)]),
        "measured": np.ones(len(names)),
    }
    pos = lambda c: np.maximum(c, 1e-4)
    for i, n in enumerate(names):
        k = shift(lt, pos(C[r]), pos(C[i]) / A[i]) if i != r else 1.0
        b = np.array([shift(lt, pos(c[r]), pos(c[i]) / A[i]) if i != r else 1.0 for c in B])
        ratio = np.array([c[i, -1] / c[r, -1] for c in B])
        IC[key]["measured"][i] = k
        rows.append(
            {
                "symbol": sym,
                "h": int(h),
                "choice": n,
                "kappa": K[i],
                "k_lo": p["prices"][n]["lo"],
                "k_hi": p["prices"][n]["hi"],
                "A": A[i],
                "measured": k,
                "lo": np.nanquantile(b, 0.05) if np.isfinite(b).any() else np.nan,
                "hi": np.nanquantile(b, 0.95) if np.isfinite(b).any() else np.nan,
                "ic_full": C[i, -1],
                "gain_full": C[i, -1] / C[r, -1] - 1,
                "gain_lo": np.quantile(ratio, 0.05) - 1,
                "gain_hi": np.quantile(ratio, 0.95) - 1,
                "gain_small": C[i, 0] / C[r, 0] - 1,
                "reach": reach(lt, C[r], C[i]),
            }
        )
        if i != r and K[i] > 0.05:
            q = IC[key]["predicted"][i]
            law_err += [
                (n, int(h), int(t), np.log(C[i, j] / q[j]), np.log(C[i, j] / C[r, j]), np.log(q[j] / C[r, j]))
                for j, t in enumerate(T)
                if np.isfinite(q[j])
            ]

print(f"{len(IC)} symbol-horizon cells\n")
summary, geo = {}, lambda v: float(np.exp(np.nanmean(np.log(np.maximum(v, 1e-3)))))
for h in (10, 30, 60):
    if not any(c["h"] == h for c in rows):
        continue
    print(f"--- {h} s, averages over symbols")
    for n in ORDER:
        s = [c for c in rows if c["h"] == h and c["choice"] == n]
        m = np.array([c["measured"] for c in s], float)
        rec = {
            "kappa": geo([c["kappa"] for c in s]),
            "A": np.mean([c["A"] for c in s]),
            "measured": geo(m) if np.isfinite(m).any() else np.nan,
            "determined": int(np.isfinite(m).sum()),
            "ic_full": np.mean([c["ic_full"] for c in s]),
            "gain_full": np.mean([c["gain_full"] for c in s]),
            "gain_small": np.mean([c["gain_small"] for c in s]),
            "reach": np.nanmedian([c["reach"] for c in s]) if np.isfinite([c["reach"] for c in s]).any() else np.nan,
            "reach_n": int(np.isfinite([c["reach"] for c in s]).sum()),
        }
        summary[f"{h}|{n}"] = rec
        print(
            f"{n:26s} kappa {rec['kappa']:6.2f} measured {rec['measured']:6.2f} (n={rec['determined']:2d})  A {rec['A']:.2f}  IC gain: smallest T {100 * rec['gain_small']:+6.1f}%, all data {100 * rec['gain_full']:+5.1f}%"
            f"   reaches full-data squared error with {100 * rec['reach']:.0f}% of the data ({rec['reach_n']}/{len(s)})"
        )

verdict = {}
for label, group in (("return-only choices", RETURN_ONLY), ("other outcomes", OTHER_OUTCOME)):
    s = [c for c in rows if c["choice"] in group and np.isfinite(c["measured"])]
    if len(s) < 3:
        continue
    x, y = np.log([c["kappa"] for c in s]), np.log([c["measured"] for c in s])
    verdict[label] = {
        "n": len(s),
        "of": sum(c["choice"] in group for c in rows),
        "log_corr": np.corrcoef(x, y)[0, 1],
        "median_error": np.exp(np.median(np.abs(y - x))) - 1,
        "bias": np.exp(np.median(y - x)) - 1,
    }
    print(f"\nprice, {label}: {verdict[label]}")
L = [e for e in law_err if e[0] != "absolute error"]
E, N0, G = (np.array([e[i] for e in L]) for i in (3, 4, 5))
verdict["curve"] = {
    "points": len(L),
    "median_abs_error": np.median(np.abs(E)),
    "null_median_abs_error": np.median(np.abs(N0)),
    "r2_of_gain": 1 - np.sum(E**2) / np.sum(N0**2),
    "gain_corr": np.corrcoef(G, N0)[0, 1],
}
print(
    f"\nregistered formula over {len(L)} (cell, choice, T) points: median error {100 * verdict['curve']['median_abs_error']:.1f}% of IC, null {100 * verdict['curve']['null_median_abs_error']:.1f}%, "
    f"explains {100 * verdict['curve']['r2_of_gain']:.0f}% of the variation in IC gains, correlation {verdict['curve']['gain_corr']:.2f}"
)
# Descriptive, not registered: which way the formula pointed, and how much a sideways shift can tell us.
big = np.abs(G) > 0.02
verdict["curve"] |= {
    "sign_right": np.mean(np.sign(G) == np.sign(N0)),
    "sign_right_big": np.mean((np.sign(G) == np.sign(N0))[big]),
    "big_points": int(big.sum()),
    "slope": np.mean(
        [
            np.polyfit(np.log(c["T"][len(c["T"]) // 2 :]), np.log(c["ic"][0][len(c["T"]) // 2 :]), 1)[0]
            for c in IC.values()
        ]
    ),
}
for label, group in (("return-only choices", RETURN_ONLY), ("other outcomes", OTHER_OUTCOME)):
    s = [c for c in rows if c["choice"] in group and np.isfinite(c["measured"])]
    spread = np.std(np.log([c["kappa"] for c in s]))
    se = np.array([np.log(c["hi"] / c["lo"]) / 3.29 for c in s])  # from the 90% interval
    each = []  # one point per learning curve: average log IC gain, registered and measured
    for c in IC.values():
        for i, n in enumerate(c["names"]):
            ok = np.isfinite(c["predicted"][i])
            if n in group:
                each.append([np.mean(np.log(v[ok] / c["ic"][0][ok])) for v in (c["predicted"][i], c["ic"][i])])
    verdict[label] |= {
        "registered_spread": spread,
        "measurement_error": np.nanmedian(se),
        "best_possible_corr": spread / np.hypot(spread, np.nanmedian(se)),
        "gain_corr": np.corrcoef(np.array(each).T)[0, 1],
    }
# Which half of the formula does the work: the price, the alignment, or both?
verdict["halves"] = {}
for label, group in (
    ("return-only choices", RETURN_ONLY),
    ("other outcomes", OTHER_OUTCOME),
    ("all", RETURN_ONLY + OTHER_OUTCOME),
):
    left = {"neither": [], "price only": [], "alignment only": [], "both": []}
    for c in IC.values():
        lt = np.log(c["T"].astype(float))
        base = extend(lt, c["ic"][0])
        for i, n in enumerate(c["names"]):
            if n not in group:
                continue
            moved = np.log(base(lt + np.log(c["kappa"][i])) / c["ic"][0])
            ok = np.isfinite(moved)
            gain, price, bias = np.log(c["ic"][i] / c["ic"][0])[ok], moved[ok], np.log(c["A"][i])
            for k, q in (("neither", 0), ("price only", price), ("alignment only", bias), ("both", price + bias)):
                left[k] += list(gain - q)
    total = np.sum(np.square(left["neither"]))
    for k, v in left.items():
        verdict["halves"][f"{label}|{k}"] = {
            "median_abs_error": np.median(np.abs(v)),
            "r2_of_gain": 1 - np.sum(np.square(v)) / total,
        }
print("\nnot registered:")
for k in verdict:
    print(f"  {k}: " + json.dumps(verdict[k], default=lambda v: round(float(v), 4)))
diag = RESULTS / "market_diagnosis.json"
if diag.exists():  # post hoc: the same formula with better estimates of A and kappa, still from training days
    g, tally = json.loads(diag.read_text())["cells"], {}
    VARIANTS = ("registered", "network alignment", "network alignment, noise removed", "and network prices")
    for which in VARIANTS:
        for label, group in (
            ("return-only choices", RETURN_ONLY),
            ("other outcomes", OTHER_OUTCOME),
            ("all", RETURN_ONLY + OTHER_OUTCOME),
        ):
            e, e0 = [], []
            for key, c in IC.items():
                lt = np.log(c["T"].astype(float))
                base, t0 = extend(lt, c["ic"][0]), np.log(g[key]["T0"])
                for i, n in enumerate(c["names"]):
                    if n not in group:
                        continue
                    k = g[key]["prices"][n]["price"] if which == VARIANTS[3] else c["kappa"][i]
                    A = c["A"][i] if which == "registered" else g[key]["A_network"][n]
                    if which in VARIANTS[2:]:
                        A = A * base(t0) / base(t0 + np.log(k))
                    q = A * base(lt + np.log(k))
                    ok = np.isfinite(q)
                    e += list(np.log(c["ic"][i][ok] / q[ok]))
                    e0 += list(np.log(c["ic"][i][ok] / c["ic"][0][ok]))
            tally[f"{which}|{label}"] = {
                "median_abs_error": np.median(np.abs(e)),
                "r2_of_gain": 1 - np.sum(np.square(e)) / np.sum(np.square(e0)),
                "null": np.median(np.abs(e0)),
            }
            t = tally[f"{which}|{label}"]
            print(
                f"{which:34s} {label:20s} median error {100 * t['median_abs_error']:.1f}% (null {100 * t['null']:.1f}%), explains {100 * t['r2_of_gain']:.0f}%"
            )
    verdict["diagnosis"] = tally
save("market_measured_prices", {"rows": rows, "summary": summary, "curves": IC, "verdict": verdict}, a.quick)
