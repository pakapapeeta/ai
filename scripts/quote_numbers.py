"""Every number quoted in the README, the docs and the paper comes from results/*.json.

    python scripts/quote_numbers.py           refresh paper/numbers.json and the marked numbers in *.md
    python scripts/quote_numbers.py --check   fail if any quoted number no longer matches (used in CI)

In Markdown a number is wrapped as  <!--n:key-->4%<!--/n-->  so the text stays readable and
the value can be rewritten in place.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = lambda name: json.loads((ROOT / "results" / f"{name}.json").read_text())
MD = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
pct = lambda v, d=0: f"{100 * v:.{d}f}%"
sign = lambda v, d=0: (f"{100 * v:+.{d}f}%" if round(100 * v, d) else f"{0:.{d}f}%").replace("-", "−")
slug = lambda s: re.sub(r"\W+", "_", s).strip("_").lower()


def synthetic() -> dict:
    n = {}
    d = R("synth_prices")
    rows = [r for r in d["rows"][1:] if r["measured"]]
    p, m = np.array([(r["predicted"], r["measured"]) for r in rows]).T
    err = np.exp(np.abs(np.log(m / p))) - 1
    n["synth_count"] = str(len(rows))
    n["synth_median_error"] = pct(np.median(err))
    n["synth_p90_error"] = pct(np.quantile(err, 0.9))
    n["synth_logcorr"] = f"{np.corrcoef(np.log(p), np.log(m))[0, 1]:.2f}"
    for r in d["rows"]:
        key = slug(f"{r['choice']}_{r['readout']}_{r['law']}")
        n[f"sp_{key}"], n[f"sm_{key}"] = f"{r['predicted']:.2f}", f"{r['measured']:.2f}"
    c = R("synth_collapse")
    e = np.array([np.mean(v["missed"], 1) for v in c["curves"].values()])
    n["collapse_spread"] = pct(np.exp(np.log(e).std(0).mean()) - 1)
    n["collapse_first"], n["collapse_last"] = pct(e[:, 0].mean()), pct(e[:, -1].mean(), 1)
    g = R("synth_regimes")
    for r in g["loss_vs_snr"]:
        n[f"robust_at_{r['snr']:g}"] = f"{r['price']:.2f}"
    for r in g["maps"]:
        q = np.array(r["missed"], float)
        n[f"best_batch_{r['snr']:g}"] = f"{r['batch'][int(np.unravel_index(q.argmin(), q.shape)[0])]:.0f}"
    return n


def architectures() -> dict:
    """Other networks and optimisers. Token models have a wider head than the reference, so they count apart."""
    n, tokens, off = {}, [], {"mlp": [], "seq": []}
    for f in sorted((ROOT / "results").glob("synth_arch_*.json")):
        d = json.loads(f.read_text())
        for r in d["rows"][1:]:
            if r["measured"]:
                n[f"am_{slug(d['setup'])}_{slug(r['choice'])}"] = f"{r['measured']:.2f}"
                if "tokens" in r["choice"]:
                    tokens.append(r["measured"])
                else:
                    off["mlp" if "MLP" in d["setup"] else "seq"].append(abs(np.log(r["measured"] / r["predicted"])))
    for k, v in off.items():
        if v:
            n |= {f"arch_{k}_count": str(len(v)), f"arch_{k}_error": pct(np.exp(np.median(v)) - 1)}
    if tokens:
        n |= {"arch_tok_lo": f"{min(tokens):.2f}", "arch_tok_hi": f"{max(tokens):.2f}"}
    return n


def readouts() -> dict:
    n = {}
    if (ROOT / "results" / "synth_readout.json").exists():
        for model, d in R("synth_readout")["models"].items():
            k = model.split()[0].replace("-", "_")
            for r in d["rows"]:
                line = slug(r["line"])
                n[f"ro_{k}_{line}"], n[f"rt_{k}_{line}"] = f"{r['measured']:.2f}", f"{r['predicted']:.2f}"
            n[f"axis_{k}_lo"], n[f"axis_{k}_hi"] = pct(min(d["one_axis"])), pct(max(d["one_axis"]))
            v = {r["line"]: r for r in d["rows"]}
            for q, tag in (("measured", "gap"), ("predicted", "gapt")):  # what choosing the right readout is worth
                n[f"{tag}_{k}"] = f"{v['tokens, matched'][q] / v['tokens, expected value'][q]:.2f}"
    if (ROOT / "results" / "synth_tokens.json").exists():
        for r in R("synth_tokens")["rows"]:
            for q in ("mean", "matched"):
                n[f"tok{r['K']}_{q}_theory"], n[f"tok{r['K']}_{q}"] = (
                    f"{r[q][x]:.2f}" for x in ("predicted", "measured")
                )
    return n


def vocabulary() -> dict:
    """Start-up cost of a token vocabulary, by signal per token r = T x SNR / K."""
    if not (ROOT / "results" / "synth_vocabulary.json").exists():
        return {}
    d, n, lost = R("synth_vocabulary"), {}, {}
    for r in d["lab"].values():
        q = np.array(r["quality"])
        for i, K in enumerate(d["tokens"][1:], 1):
            for t, v in zip(d["teff"], 1 - q[i] / q[0]):
                lost.setdefault(t / K, []).append(v)
    n |= {f"vocab_lo_{r:g}": pct(min(v)) for r, v in lost.items() if r >= 1}
    n |= {f"vocab_hi_{r:g}": pct(max(v)) for r, v in lost.items() if r >= 1}
    n["vocab_worst"] = pct(max(max(v) for v in lost.values()))
    for name, tag in (("features", "vf"), ("raw flow", "vr")):
        n |= {f"{tag}_{p['r']:g}": pct(-p["miss"]).replace("-", "−") for p in d["markets"][name]}
    t = R("synth_tokens")
    miss = {r["K"]: r["matched"]["missed"] for r in t["rows"]}
    for i, tag in ((0, "first"), (-1, "last")):
        n |= {f"tok{K}_{tag}": pct(miss[K][i]) for K in (16, 256)} | {f"tokmse_{tag}": pct(t["squared_error"][i])}
    cells = R("market_measured_prices")["curves"]
    for h in (10, 60):  # non-overlapping samples that 1,024 tokens need, r = 4, at the average SNR of the ten markets
        r2 = np.array([max(c["ic"][0]) ** 2 for k, c in cells.items() if k.endswith(f"|{h}")])
        need = 4 * 1024 / np.mean(r2 / (1 - r2))
        n[f"need_1024_{h}"], n[f"need_1024_{h}_raw"] = (f"{float(f'{v:.2g}'):,.0f}" for v in (need, 2 * need))
    return n


def market() -> dict:
    if not (ROOT / "results" / "market_measured_prices.json").exists():
        return {}
    d, n = R("market_measured_prices"), {}
    x = lambda v: (
        "n/a"
        if v is None
        else "<0.05"
        if v < 0.05
        else f"{v:.0f}"
        if v >= 9.95
        else f"{v:.1f}"
        if v >= 1.95
        else f"{v:.2f}"
    )
    for key, r in d["summary"].items():
        h, name = key.split("|")
        k = f"{h}_{slug(name)}"
        n[f"k_{k}"], n[f"m_{k}"], n[f"A_{k}"] = x(r["kappa"]), x(r["measured"]), f"{r['A']:.2f}"
        n[f"small_{k}"], n[f"full_{k}"], n[f"ic_{k}"] = (
            sign(r["gain_small"]),
            sign(r["gain_full"]),
            f"{r['ic_full']:.3f}",
        )
        n[f"behind_small_{k}"], n[f"behind_full_{k}"] = pct(-r["gain_small"]), pct(-r["gain_full"])
    losses = ["clipped at 3", "Huber", "direction only", "Student-t", "3 tokens", "16 tokens, mean"]
    pool = lambda q, names, hs=(10, 30, 60): [d["summary"][f"{h}|{m}"][q] for h in hs for m in names]
    n |= {
        "loss_best_small": pct(max(pool("gain_small", losses)), 1),
        "loss_best_full": sign(max(pool("gain_full", losses))),
        "loss_worst_full": sign(min(pool("gain_full", losses))),
    }
    n |= {f"loss_worst_full_{h}": sign(min(pool("gain_full", losses, (h,)))) for h in (10, 30, 60)}
    hits = [
        k
        for k in (
            "Huber",
            "clipped at 3",
            "realised-vol label",
            "shorter horizon",
            "best label, price path",
            "best label, path and flow",
        )
    ]
    n["avg_err_10_30"] = pct(
        np.exp(
            np.median(
                [
                    abs(np.log(d["summary"][f"{h}|{m}"]["measured"] / d["summary"][f"{h}|{m}"]["kappa"]))
                    for h in (10, 30)
                    for m in hits
                ]
            )
        )
        - 1
    )
    v = d["verdict"]
    c = v["curve"]
    n |= {
        "law_points": f"{c['points']:,}",
        "law_error": pct(c["median_abs_error"], 1),
        "law_null": pct(c["null_median_abs_error"], 1),
    }
    n |= {"law_r2": pct(c["r2_of_gain"]), "law_corr": f"{c['gain_corr']:.2f}", "cells": str(len(d["curves"]))}
    for h in (10, 30, 60):  # share of the variance of the return that the best squared-error network explains
        r2 = [max(c["ic"][0]) ** 2 for k, c in d["curves"].items() if k.endswith(f"|{h}")]
        n[f"explained_max_{h}"], n[f"explained_min_{h}"] = pct(max(r2), 1), pct(min(r2), 1)
    for tag, name in (("ret", "return-only choices"), ("out", "other outcomes")):
        if name in v:
            n |= {
                f"{tag}_n": str(v[name]["n"]),
                f"{tag}_corr": f"{v[name]['log_corr']:.2f}".replace("-", "−"),
                f"{tag}_err": pct(v[name]["median_error"]),
                f"{tag}_bias": sign(v[name]["bias"]),
                f"{tag}_spread": pct(v[name]["registered_spread"]),
                f"{tag}_noise": pct(v[name]["measurement_error"]),
                f"{tag}_best_corr": f"{v[name]['best_possible_corr']:.2f}",
                f"{tag}_gain_corr": f"{v[name]['gain_corr']:.2f}",
            }
    for key, r in v["halves"].items():
        group, half = key.split("|")
        k = {"r": "ret", "o": "out", "a": "all"}[group[0]] + "_" + half.split()[0]
        n[f"r2_{k}"], n[f"err_{k}"] = pct(r["r2_of_gain"]).replace("-", "−"), pct(r["median_abs_error"], 1)
    n |= {"sign_right": pct(c["sign_right"]), "sign_right_big": pct(c["sign_right_big"])}
    n |= {"slope": pct(c["slope"], 1), "one_percent": pct(np.exp(0.01 / c["slope"]) - 1)}
    return n | scorecard(d["curves"], d["rows"])


def average_gains(cells: dict, i: int) -> list[tuple]:
    """(choice, horizon, IC gain called for, IC gain measured, markets) at sample size i.

    Averages over the markets where the formula applies, if there are at least five.
    """
    out = []
    for name in next(iter(cells.values()))["names"][1:]:
        for h in (10, 30, 60) if name not in ("raw returns", "absolute error") else ():
            both = []
            for k, c in cells.items():
                j = c["names"].index(name)
                if k.endswith(f"|{h}") and c["predicted"][j][i] is not None:
                    both.append((c["predicted"][j][i] / c["ic"][0][i] - 1, c["ic"][j][i] / c["ic"][0][i] - 1))
            if len(both) >= 5:
                out.append((name, h, *(float(v) for v in np.mean(both, 0)), len(both)))
    return out


def scorecard(cells: dict, rows: list) -> dict:
    """Numbers for "How they came out" in docs/predictions.md."""
    at = lambda c, name, i, kind="ic": cells[c][kind][cells[c]["names"].index(name)][i]
    gain = lambda c, name, i, kind="ic": at(c, name, i, kind) / cells[c]["ic"][0][i] - 1
    worst = lambda i: [c["names"][int(np.argmin([r[i] for r in c["ic"]]))] for c in cells.values()]
    n = {
        "raw_worst_small": str(worst(0).count("raw returns")),
        "raw_worst_full": str(worst(-1).count("raw returns")),
        "abs_worst_full": str(worst(-1).count("absolute error")),
        "flow_wins_small": str(sum(gain(c, "best label, path and flow", 0) > 0 for c in cells)),
        "flow_trails_full": str(sum(gain(c, "best label, path and flow", -1) < 0 for c in cells)),
        "mean_beats_matched": str(sum(at(c, "16 tokens, mean", -1) > at(c, "16 tokens, matched", -1) for c in cells)),
    }
    for sym, h in (("BTC", 10), ("ETH", 10), ("LINK", 60), ("AVAX", 60)):
        c = f"{sym}USDT|{h}"
        n[f"dir_{sym}"], n[f"dirp_{sym}"] = (pct(-gain(c, "direction only", -1, k), 1) for k in ("ic", "predicted"))
    for h in (10, 30, 60):
        r = [np.array(c["ic"][0]) for k, c in cells.items() if k.endswith(f"|{h}")]
        n[f"double_small_{h}"], n[f"double_full_{h}"] = (
            pct(np.mean([v[i + 1] / v[i] - 1 for v in r]), 1) for i in (0, -2)
        )
        n[f"absp_full_{h}"] = pct(
            -np.mean([gain(k, "absolute error", -1, "predicted") for k in cells if k.endswith(f"|{h}")])
        )
        for tag, kind in (("evp", "predicted"), ("evm", "ic")):  # expected value over matched readout, all the data
            lead = lambda k: at(k, "16 tokens, mean", -1, kind) / at(k, "16 tokens, matched", -1, kind) - 1
            n[f"{tag}_{h}"] = pct(np.mean([lead(k) for k in cells if k.endswith(f"|{h}")]), 1)
    for i, tag in ((0, "small"), (-1, "full")):
        for name in next(iter(cells.values()))["names"][1:]:
            for h in (10, 30, 60):
                q = [at(k, name, i, "predicted") for k in cells if k.endswith(f"|{h}")]
                whole = name != "raw returns" and None not in q
                called = [gain(k, name, i, "predicted") for k in cells if k.endswith(f"|{h}")] if whole else []
                n[f"call_{tag}_{h}_{slug(name)}"] = sign(np.mean(called)) if whole else "–"
        x, y = np.array([g[2:4] for g in average_gains(cells, i)]).T
        n[f"avg_count_{tag}"] = str(len(x))
        n[f"avg_corr_{tag}"] = f"{np.corrcoef(x, y)[0, 1]:.2f}"
        n[f"avg_miss_{tag}"], n[f"avg_bias_{tag}"] = (
            f"{100 * v:.1f}" for v in (np.median(np.abs(y - x)), np.median(x - y))
        )
    lost = {k.split("USDT")[0]: gain(k, "absolute error", -1) for k in cells if k.endswith("|10")}
    n |= {"abs_10_most": pct(-min(lost.values())), "abs_10_least": pct(-max(lost.values()))}
    choices = {"clipped at 3", "Huber", "direction only", "Student-t", "3 tokens", "16 tokens, mean"}
    choices |= {"16 tokens, matched", "best label, return only"}
    s = [r for r in rows if r["choice"] in choices and r["measured"] and r["symbol"] != "ADAUSDT"]
    n["ret_corr_no_ada"] = f"{np.corrcoef(*(np.log([r[k] for r in s]) for k in ('kappa', 'measured')))[0, 1]:.2f}"
    if (ROOT / "results" / "market_describe.json").exists():
        m = R("market_describe")["rows"]
        for r in m:
            for w in ("train", "test"):
                k = f"{r['symbol'].split('USDT')[0]}_{w}"
                n[f"tick_{k}"], n[f"zero_{k}"] = f"{r[w]['tick_bp']:.1f}", pct(r[w]["zero"]["10"])
        n |= {f"top1_{k[:3]}": pct(np.mean([r["top_1pct"][k] for r in m])) for k in ("raw", "normalised")}
        z = [r["train"]["zero"]["10"] for r in m]
        n["zero_abs_corr"] = f"{np.corrcoef(z, [lost[r['symbol'].split('USDT')[0]] for r in m])[0, 1]:.2f}".replace(
            "-", "−"
        )
    return n


def followups() -> dict:
    """Two-step training, delay, placebo, latency, raw flow, diagnosis, rates, width, speed."""
    have, n = lambda f: (ROOT / "results" / f"{f}.json").exists(), {}
    if have("market_twostep"):
        for h, r in R("market_twostep").items():
            for k, tag in (("path label", "path"), ("two-step", "two"), ("shorter horizon", "short")):
                n[f"{tag}_first_{h}"], n[f"{tag}_last_{h}"] = sign(r[k]["gain"][0]), sign(r[k]["gain"][-1], 1)
                n[f"{tag}_lo_{h}"], n[f"{tag}_hi_{h}"] = sign(r[k]["lo"][-1], 1), sign(r[k]["hi"][-1], 1)
                n[f"{tag}_quarter_{h}"] = sign(r[k]["gain"][-3], 1)
                n[f"{tag}_behind_{h}"] = pct(-r[k]["gain"][-1], 1)
    if have("market_checks"):
        rows = R("market_checks")["rows"]
        pick = lambda h, rung, c, q: np.mean([r[q] for r in rows if (r["h"], r["rung"], r["choice"]) == (h, rung, c)])
        fake = [pick(h, g, "placebo", "ic") for h in (30, 60) for g in ("small", "middle", "full")]
        real = [pick(h, g, "squared error", "ic") for h in (30, 60) for g in ("small", "middle", "full")]
        n |= {"placebo": f"{np.mean(fake):.3f}".replace("-", "−"), "placebo_worst": f"{max(map(abs, fake)):.3f}"}
        n |= {"real_lo": f"{min(real):.2f}", "real_hi": f"{max(real):.2f}"}
        for h in (30, 60):
            n[f"edge10_{h}"], n[f"edge1_{h}"] = (
                f"{pick(h, 'full', 'squared error', q):.1f}" for q in ("edge_bp_top_10pct", "edge_bp_top_1pct")
            )
            for rung in ("small", "middle", "full"):
                for c, tag in (
                    ("best label, path and flow", "flow"),
                    ("best label, price path", "price"),
                    ("shorter horizon", "short"),
                ):
                    for q, d in (("ic", "0"), ("ic_after_1s", "1"), ("ic_after_3s", "3")):
                        v = pick(h, rung, c, q) / pick(h, rung, "squared error", q) - 1
                        n[f"late{d}_{tag}_{rung}_{h}"], n[f"behind{d}_{tag}_{rung}_{h}"] = sign(v), pct(-v)
    if have("market_latency"):
        rows = R("market_latency")["rows"]
        for c, tag in (("best label, price path", "path"), ("shorter horizon", "short")):
            s = [r for r in rows if r["choice"] == c]
            m = [r["measured"] for r in s if r["measured"]]
            n[f"lat_k_{tag}"], n[f"lat_m_{tag}"] = (
                f"{np.exp(np.mean(np.log(v))):.1f}" for v in ([r["kappa"] for r in s], m)
            )
            g = np.mean([r["gain"] for r in s], 0)
            n[f"lat_first_{tag}"], n[f"lat_last_{tag}"] = sign(g[0]), sign(g[-1])
            n[f"lat_second_{tag}"], n[f"lat_behind_{tag}"] = sign(g[1]), pct(-g[-1])
    if have("market_rawflow"):
        rows, cell = R("market_rawflow")["rows"], lambda r: (r["network"], r["symbol"], r["h"])
        base = {cell(r): np.array(r["ic"]) for r in rows if r["choice"] == "squared error"}
        n |= {"raw_start": f"{base['mlp', 'ETHUSDT', 30][0]:.3f}"}
        if ("transformer", "ETHUSDT", 30) in base:
            n |= {"tf_start": f"{base['transformer', 'ETHUSDT', 30][0]:.3f}"}
        for net, tag in (("mlp", "raw"), ("transformer", "tf")):
            use = [r for r in rows if r["network"] == net and r["choice"] not in ("squared error", "raw returns")]
            if not use:
                continue
            k, m = np.log([[r["kappa"], r["measured"]] for r in use if r["measured"]]).T
            n[f"{tag}_count"], n[f"{tag}_corr"] = str(len(k)), f"{np.corrcoef(k, m)[0, 1]:.2f}"
            n[f"{tag}_price_err"] = pct(np.exp(np.median(np.abs(k - m))) - 1)
            only = [
                r for r in use if r["choice"] in ("clipped at 3", "direction only", "16 tokens, mean") and r["measured"]
            ]
            if len(only) > 2:
                pair = np.log([[r["kappa"], r["measured"]] for r in only]).T
                n[f"{tag}_ret_corr"] = f"{np.corrcoef(pair)[0, 1]:.2f}".replace("-", "−")
            ic = lambda r: np.log(np.array(r["ic"]) / np.array(r["predicted"], float))
            null = lambda r: np.log(np.array(r["ic"]) / base[cell(r)])
            for key, f in (("err", ic), ("null", null)):
                n[f"{tag}_{key}"] = pct(np.nanmedian(np.abs(np.concatenate([f(r) for r in use]))), 1)
            ends = [r["ic"][-1] / base[cell(r)][-1] - 1 for r in use if r["choice"] == "best label, path and flow"]
            n[f"{tag}_wins"], n[f"{tag}_cells"] = str(sum(v > 0 for v in ends)), str(len(ends))
            n[f"{tag}_full_max"] = pct(max(ends))
            for c, h in sorted({(r["choice"], r["h"]) for r in use}):
                one = [r for r in use if (r["choice"], r["h"]) == (c, h)]
                g = np.mean([np.array(r["ic"]) / base[cell(r)] - 1 for r in one], 0)
                called = [r["predicted"][0] / base[cell(r)][0] - 1 for r in one if r["predicted"][0]]
                key = f"{h}_{slug(c)}"
                n[f"{tag}_small_{key}"], n[f"{tag}_full_{key}"] = sign(g[0]), sign(g[-1])
                n[f"{tag}_gains_{key}"] = (", ".join(pct(v) for v in g[:-1]) + " and " + pct(g[-1])).replace("-", "−")
                n[f"{tag}_call_{key}"] = sign(np.mean(called)) if called else "–"
                for w, name in (("kappa", "k"), ("measured", "m")):
                    v = [r[w] for r in one if r[w]]
                    n[f"{tag}_{name}_{key}"] = f"{np.exp(np.mean(np.log(v))):.1f}" if v else "n/a"
    if have("market_tails"):
        ic = {(r["symbol"], r["h"], r["choice"], r["part"]): r["ic"] for r in R("market_tails")["rows"]}
        for c, tag in (("Huber", "huber"), ("direction only", "dir")):
            for h in (10, 30, 60):
                for part in ("body", "excess"):
                    v = [ic[k] / ic[k[0], h, "squared error", part] - 1 for k in ic if k[1:] == (h, c, part)]
                    n[f"tail_{tag}_{part}_{h}"] = pct(-np.mean(v))
    if have("market_rates"):
        r = R("market_rates")["rows"]
        n["rates_max"] = pct(
            max(
                abs(np.mean([x["wide"] / x["narrow"] - 1 for x in r if (x["h"], x["rung"], x["choice"]) == k]))
                for k in {(x["h"], x["rung"], x["choice"]) for x in r}
            ),
            1,
        )
    if have("market_measured_prices"):
        for key, v in R("market_measured_prices")["verdict"].get("alignment", {}).items():
            which, k = key.split("|")
            n[f"kind_{which}_{k}"], n[f"off_{which}_{k}"] = sign(v["too_kind_by"], 1), pct(abs(v["too_kind_by"]), 1)
            n[f"aerr_{which}_{k}"], n[f"ar2_{which}_{k}"] = pct(v["median_abs_error"], 1), pct(v["r2_of_gain"])
    if have("market_diagnosis"):
        cells = R("market_diagnosis")["cells"]
        for h in (10, 30, 60):
            here = [c for k, c in cells.items() if k.endswith(f"|{h}")]
            for name in here[0]["A_network"]:
                n[f"AN_{h}_{slug(name)}"] = f"{np.mean([c['A_network'][name] for c in here]):.2f}"
    if have("bench"):
        b = R("bench")
        n["speed_vs_loop"], n["speed_vs_batched"] = (
            f"{b['swarm'] / b[k]:.0f}" for k in ("pytorch, one network at a time", "pytorch, batched ensemble")
        )
        n["speed_swarm"] = f"{b['swarm'] / 1e6:.1f}"
    return n


SECTIONS = [synthetic, architectures, readouts, vocabulary, market, followups]


def collect() -> dict:
    n = {}
    for s in SECTIONS:
        n.update(s())
    return n


def main() -> int:
    check, n, bad = "--check" in sys.argv, collect(), []
    for f in MD:
        if not f.exists():
            continue
        text = f.read_text()
        for k in set(re.findall(r"<!--n:(\w+)-->", text)) - set(n):
            bad.append(f"{f.name}: unknown number '{k}'")
        new = re.sub(r"<!--n:(\w+)-->.*?<!--/n-->", lambda m: f"<!--n:{m[1]}-->{n.get(m[1], '?')}<!--/n-->", text)
        if new != text:
            if check:
                bad.append(f"{f.name}: quoted numbers are stale, run scripts/quote_numbers.py")
            else:
                f.write_text(new)
    j = json.dumps(n, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    out = ROOT / "paper" / "numbers.json"
    if check:
        if not out.exists() or out.read_text() != j:
            bad.append("paper/numbers.json is stale, run scripts/quote_numbers.py")
    else:
        out.write_text(j)
    print("\n".join(bad) if bad else f"{len(n)} numbers in step with results/")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
