"""Exploratory: do the registered prices survive a change of input and of architecture?

The registration used 104 engineered features. Here the network sees raw order flow only:
48 bars of 8 channels covering the last 84 seconds (pricedin/rawflow.py). The same labels and
the same days, for the three markets whose bars were kept (scripts/fetch.py --bars).

    python market_rawflow.py mlp          two-layer networks on the flattened bars, three horizons
    python market_rawflow.py transformer  small causal transformers, ETH at 30 s, smaller sample sizes
    python market_rawflow.py summary      set both beside the registered prices
"""

import json
import sys
import time

import numpy as np
import torch
from common import RESULTS, ROOT, args, save
from market_measure import ladder, measure

from pricedin import choices as ch
from pricedin import market as mk
from pricedin import pricing as pr
from pricedin import rawflow as rf
from pricedin.nets import Adam, Transformers, cosine
from pricedin.synth import shift

mode = next((x for x in sys.argv[1:] if x in ("mlp", "transformer", "summary")), "mlp")
sys.argv = [x for x in sys.argv if x != mode]
a = args()
OUT, SYMBOLS = ROOT / "data" / "rawflow", ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
LABELS = [
    "squared error",
    "raw returns",
    "clipped at 3",
    "direction only",
    "16 tokens, mean",
    "shorter horizon",
    "best label, price path",
    "best label, path and flow",
]


def prepare(sym, H):
    """Panel, frozen choices, and scaled tokens placed at the panel's own row numbers."""
    p = mk.cached(sym)
    F, _ = np.load(ROOT / "data" / "frozen" / f"{sym}_{H}.npy", allow_pickle=True)
    step = max(2, H // 10)  # labels never overlap; at 10 s every other sample, to fit in memory
    rows = np.sort(np.concatenate([mk.between(p, *w)[::step] for w in (mk.TRAIN, mk.VALID, mk.TEST)]))
    t0 = time.time()
    raw = rf.load(p, rows)
    train = np.isin(rows, mk.between(p, *mk.TRAIN))
    (tok,) = rf.scale(raw[train][::5], raw)
    print(f"{sym} {H}s: {len(rows)} samples of raw flow in {time.time() - t0:.0f}s", flush=True)
    C = ch.build(p, F, LABELS)
    return p, F, C, rows, tok


class Sub:
    """The part of a panel that `measure` touches, restricted to the loaded rows."""

    def __init__(self, p, rows):
        self.days, self.day, self.ok = p.days, p.day[rows], p.ok[rows]


def ridge_alignment(p, C, rows, X):
    """Alignment A for this input, by the registered recipe: ridge on 120 days, scored on later training days."""
    d = p.day[rows]
    tr = np.isin(rows, mk.between(p, *mk.TRAIN))
    fit, score = np.flatnonzero(tr & (d < 120)), np.flatnonzero(tr & (d >= 120))
    W = ch.ridge(X[fit], np.stack([c.pull[rows][fit] for c in C.values()], 1))
    z = C["squared error"].label[rows][score]
    ic = np.array([mk.corr(ch.apply_ridge(X[score], W[:, j]), z) for j in range(W.shape[1])])
    return ic / ic[list(C).index("squared error")]


def mlp():
    for sym, H in [("ETHUSDT", 60)] if a.quick else [(s, h) for h in (30, 60, 10) for s in SYMBOLS]:
        if (OUT / f"mlp_{sym}_{H}.npz").exists() and not a.quick:
            continue
        p, F, C, rows, tok = prepare(sym, H)
        X = tok.reshape(len(rows), -1).astype(np.float16)
        del tok
        A = ridge_alignment(p, C, rows, X)
        S = Sub(p, rows)
        sub = {
            n: ch.Choice(n, c.spec, c.label[rows], None, None if c.weight is None else c.weight[rows], c.read)
            for n, c in C.items()
        }

        class V:  # the volatility forecast, already evaluated on these rows
            sigma = staticmethod(lambda _: F.vol.sigma(p)[rows])

        G = type("Frozen", (), {"vol": V})
        # training rows are already one horizon apart, so ask `measure` for every one of them
        r = measure(
            S,
            X,
            G,
            10,
            C=sub,
            Ts=ladder(int(np.isin(rows, mk.between(p, *mk.TRAIN)).sum()))[:: 3 if a.quick else 1],
            threads=a.threads,
            target=p.ret(H)[rows],
        )
        if not a.quick:
            np.savez_compressed(OUT / f"mlp_{sym}_{H}.npz", A=A, **{k: np.asarray(v) for k, v in r.items()})


def transformer():
    torch.set_num_threads(a.threads or 4)
    p, F, C, rows, tok = prepare("ETHUSDT", 30)
    names = ["squared error", "shorter horizon", "best label, price path", "best label, path and flow"]
    z, sel = C["squared error"].label[rows], lambda w: np.flatnonzero(np.isin(rows, mk.between(p, *w)))
    tr, va, te = sel(mk.TRAIN), sel(mk.VALID), sel(mk.TEST)[::2]
    x, Y = torch.from_numpy(tok), [torch.from_numpy(C[n].label[rows]) for n in names]
    LRS, S, Ts = (1e-3, 3e-3), 3, [2500, 10_000, 40_000, 160_000]
    if a.quick:
        LRS, S, Ts = (3e-3,), 1, [2500]
    M = np.full((len(names), len(Ts), S, len(np.unique(p.day[rows][te])), 6), np.nan)
    V = np.full((len(names), len(Ts), len(LRS), S), np.nan)
    best = np.zeros((len(names), len(Ts)), int)
    for t, T in enumerate(Ts):
        net = Transformers(len(names) * len(LRS) * S, rf.N_CH, 24, 2, 1, seed=5, members_per_seed=S, length=rf.N_TOK)
        lr = torch.tensor(LRS).repeat_interleave(S).repeat(len(names))[:, None, None]
        opt = Adam(lr=lr)
        opt.init(net.P)
        steps = min(500, max(100, 2 * T // 32))
        B = max(8, 2 * T // steps)
        order = [np.random.default_rng(1000 * t + s).permutation(tr)[:T] for s in range(S)]
        t0 = time.time()
        for k in range(steps):
            idx = torch.from_numpy(np.stack([o[np.arange(k * B, (k + 1) * B) % T] for o in order]))
            out = net(x[idx])[..., 0].view(len(names), len(LRS), S, B)
            with torch.no_grad():
                y = torch.stack([v[idx] for v in Y])[:, None]
                G = (out - y) / B
            opt.step(net.P, torch.autograd.grad(out, net.P, G), cosine(k, steps))
        with torch.no_grad():
            fc = lambda q: (
                torch.cat([net(x[i].expand(S, -1, -1, -1))[..., 0] for i in torch.from_numpy(q).split(2048)], 1)
                .view(len(names), len(LRS), S, -1)
                .numpy()
            )
            fv, ft = fc(va), fc(te)
        for i in range(len(names)):
            for j in range(len(LRS)):
                for s in range(S):
                    V[i, t, j, s] = mk.corr(fv[i, j, s], z[va])
            best[i, t] = V[i, t].mean(-1).argmax()
            for s in range(S):
                M[i, t, s] = pr.day_moments(ft[i, best[i, t], s], z[te], p.day[rows][te])
        print(
            f"    T={T:7d} {time.time() - t0:5.0f}s  "
            + "  ".join(
                f"{n}: {np.sqrt(np.maximum(pr.corr2(M[i, t].sum(1)), 0)).mean():.4f}" for i, n in enumerate(names)
            ),
            flush=True,
        )
    if not a.quick:
        A = ridge_alignment(p, {n: C[n] for n in names}, rows, tok.reshape(len(rows), -1))
        np.savez_compressed(
            OUT / "transformer_ETHUSDT_30.npz", A=A, names=names, T=Ts, moments=M, valid=V, best=best, lrs=LRS
        )


def summary():
    """Learning curves on raw flow against A x IC(squared error, kappa T), with the kappa registered for features."""
    reg, rows = json.loads((RESULTS / "market_predicted_prices.json").read_text()), []
    for f in sorted(OUT.glob("*.npz")):
        d, (net, sym, H) = np.load(f), f.stem.split("_")
        names, T = [str(n) for n in d["names"]], d["T"].astype(float)
        ic = np.nanmean(np.sqrt(np.maximum(pr.corr2(d["moments"].sum(3)), 0)), 2)  # [choice, T]
        r, lt = names.index("squared error"), np.log(T)
        for i, n in enumerate(names):
            k, A = reg[f"{sym}|{H}"]["prices"][n]["price"], float(d["A"][i])
            q = A * pr.extend(lt, ic[r])(lt + np.log(max(k, 1e-6)))
            rows.append(
                {
                    "network": net,
                    "symbol": sym,
                    "h": int(H),
                    "choice": n,
                    "kappa": k,
                    "A": A,
                    "measured": 1.0 if i == r else shift(lt, np.maximum(ic[r], 1e-4), np.maximum(ic[i], 1e-4) / A),
                    "T": T,
                    "ic": ic[i],
                    "predicted": q,
                }
            )
            print(
                f"{net:12s}{sym:9s}{H:>3s}s {n:26s} registered {k:6.2f} measured {rows[-1]['measured']:6.2f}  A {A:.2f}  IC gain by T: "
                + " ".join(f"{100 * v:+.0f}%" for v in ic[i] / ic[r] - 1)
            )
    save("market_rawflow", {"rows": rows}, a.quick)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"mlp": mlp, "transformer": transformer, "summary": summary}[mode]()
