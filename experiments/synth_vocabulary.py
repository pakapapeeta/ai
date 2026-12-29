"""Exploratory: when can a network afford K return tokens?

A token model has to learn what each token means before tokens can help it. Here vocabularies
of 16 to 1,024 are trained at two noise levels and compared with five tokens, which start
almost at once. If the start-up cost depends on signal per token, r = T x SNR / K, all these
runs fall on one curve. The same quantity is then computed for the 16-token networks trained
on order flow, where it was not looked at until after they had been measured.
"""

import json

import numpy as np
from common import RESULTS, Clock, args, save, tuned

from pricedin import theory as th
from pricedin.swarm import LossSpec
from pricedin.synth import Row, Teacher, curves

a, clock = args(), Clock()
KS, SNRS, LRS, seeds = [5, 16, 64, 256, 1024], [0.1, 0.02], [1e-3 * 2**k for k in range(7)], 12
TEFF = [64 * 2**k for k in range(7)]
if a.quick:
    KS, SNRS, LRS, seeds, TEFF = [5, 16], [0.1], [8e-3], 2, [256, 512]


def spec(K):
    t = th.Tokens.equal_mass(th.T3, K)
    gain = min(0.35, 2.4 / np.sqrt(K))
    return LossSpec("tokens", edges=t.edges, log_prior=np.log(t.p), readout=t.h[:, None], gain=gain)


def laboratory():
    out = {}
    for snr in SNRS:
        Ts = [round(t / snr) for t in TEFF]
        E = curves(
            [Row(spec(K), "t3", snr) for K in KS],
            Ts,
            teacher=Teacher(),
            lrs=LRS,
            seeds=seeds,
            steps=320,
            threads=a.threads,
        )[..., 0]
        # Quality as on market data: correlation with the truth, relative to the five-token network.
        best = [tuned(e) for e in E]
        q = np.sqrt(1 - np.stack([risk.mean(1) for risk, _ in best]))
        out[snr] = {"T": Ts, "quality": q, "lr": [[LRS[i] for i in rate] for _, rate in best]}
        clock(f"snr {snr}")
        for K, v in zip(KS[1:], q[1:] / q[0] - 1):
            print(f"  {K:5d} tokens: " + "  ".join(f"r={t / K:.3g}: {100 * x:+.1f}%" for t, x in zip(TEFF, v)))
    return out


def markets():
    """IC of 16 tokens against what the registered formula calls for, by signal per token, in octaves."""
    pts = {"features": [], "raw flow": []}
    for c in json.loads((RESULTS / "market_measured_prices.json").read_text())["curves"].values():
        i, r2 = c["names"].index("16 tokens, mean"), max(c["ic"][0]) ** 2
        pts["features"] += [
            (T * r2 / (1 - r2) / 16, y / q - 1) for T, y, q in zip(c["T"], c["ic"][i], c["predicted"][i]) if q
        ]
    rows = json.loads((RESULTS / "market_rawflow.json").read_text())["rows"]
    for c in rows:
        if (c["network"], c["choice"]) == ("mlp", "16 tokens, mean"):
            ref = next(
                x for x in rows if (x["network"], x["symbol"], x["choice"]) == ("mlp", c["symbol"], "squared error")
            )
            r2 = max(ref["ic"]) ** 2
            pts["raw flow"] += [
                (T * r2 / (1 - r2) / 16, y / q - 1) for T, y, q in zip(c["T"], c["ic"], c["predicted"]) if q
            ]
    out = {}
    for name, v in pts.items():
        r, miss = np.array(v).T
        octave = np.round(np.log2(r)).astype(int)
        out[name] = [
            {"r": 2.0**o, "miss": miss[octave == o].mean(), "n": int((octave == o).sum())}
            for o in np.unique(octave)
            if (octave == o).sum() >= 3
        ]
        print(f"{name}: " + "  ".join(f"r={p['r']:g}: {100 * p['miss']:+.1f}% (n={p['n']})" for p in out[name]))
    return out


save("synth_vocabulary", {"tokens": KS, "teff": TEFF, "lab": laboratory(), "markets": markets()}, a.quick)
