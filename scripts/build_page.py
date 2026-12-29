"""Assemble docs/index.html from docs/page.template.html, docs/page.json (text) and results/.

python scripts/build_page.py [--market results/market_measured_prices.json] [--out docs/index.html]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import quote_numbers  # noqa: E402

R = lambda n: json.loads((ROOT / "results" / f"{n}.json").read_text())
r3 = lambda v: None if v is None or not np.isfinite(v) else float(f"{v:.3g}")
LAW = {
    "Gaussian": "Gaussian noise",
    "t5": "Student-t, 5 d.o.f.",
    "Laplace": "Laplace noise",
    "t3": "Student-t, 3 d.o.f.",
    "t2.5": "Student-t, 2.5 d.o.f.",
}


def data(market: Path) -> dict:
    c = R("synth_collapse")
    out = {
        "collapse": {
            "snr": [float(k) for k in c["curves"]],
            "T": [v["T"] for v in c["curves"].values()],
            "missed": [[r3(np.mean(m)) for m in v["missed"]] for v in c["curves"].values()],
        }
    }
    pts = [
        {
            "n": r["choice"] + (f", {r['readout']}" if r["readout"] else ""),
            "w": LAW[r["law"]],
            "p": r3(r["predicted"]),
            "m": r3(r["measured"]),
            "lo": r3(r["lo"]),
            "hi": r3(r["hi"]),
        }
        for r in R("synth_prices")["rows"][1:]
        if r["measured"]
    ]
    for f in sorted((ROOT / "results").glob("synth_arch_*.json")):
        d = json.loads(f.read_text())
        pts += [
            {
                "n": r["choice"],
                "w": d["setup"],
                "p": r3(r["predicted"]),
                "m": r3(r["measured"]),
                "lo": r3(r["lo"]),
                "hi": r3(r["hi"]),
                "arch": 1,
                "tok": int("tokens" in r["choice"]),
            }
            for r in d["rows"][1:]
            if r["measured"]
        ]
    out["scatter"] = [p for p in pts if p["lo"] and p["hi"]]
    m = json.loads(market.read_text())
    names = next(iter(m["curves"].values()))["names"]
    out["gains"] = [
        {"n": n, "h": h, "all": int(i < 0), "c": r3(c), "m": r3(v), "k": k}
        for i in (0, -1)
        for n, h, c, v, k in quote_numbers.average_gains(m["curves"], i)
    ]
    out["market"] = {
        "names": names,
        "symbols": sorted(
            {k.split("|")[0] for k in m["curves"]},
            key=[
                "BTCUSDT",
                "ETHUSDT",
                "SOLUSDT",
                "BNBUSDT",
                "XRPUSDT",
                "DOGEUSDT",
                "ADAUSDT",
                "LINKUSDT",
                "AVAXUSDT",
                "LTCUSDT",
            ].index,
        ),
        "cells": {
            k: {
                "T": v["T"],
                "ic": [[float(f"{x:.4f}") for x in row] for row in v["ic"]],
                "k": [r3(x) for x in v["kappa"]],
                "a": [r3(x) for x in v["A"]],
                "pred": [[None if x is None else float(f"{x:.4f}") for x in row] for row in v["predicted"]],
            }
            for k, v in m["curves"].items()
        },
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", type=Path, default=ROOT / "results" / "market_measured_prices.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "index.html")
    a = ap.parse_args()
    text, n = json.loads((ROOT / "docs" / "page.json").read_text()), quote_numbers.collect()
    fill = lambda s: re.sub(r"\{([\w.]+)\}", lambda m: n[m[1]], s)
    items = lambda L: "".join(f"<li><b>{fill(a)}</b>{fill(b)}</li>" for a, b in L)
    html = (ROOT / "docs" / "page.template.html").read_text()
    for k, v in text.items():
        body = (
            items(v)
            if k in ("rules", "broke")
            else "".join(f"<p>{fill(p)}</p>" for p in v)
            if isinstance(v, list)
            else fill(v)
        )
        html = html.replace("{{" + k + "}}", body)
    left = re.findall(r"\{\{\w+\}\}", html)
    assert not left, f"unfilled: {left}"
    html = html.replace("/*DATA*/null", json.dumps(data(a.market), separators=(",", ":")))
    a.out.write_text(html)
    print(f"{a.out}, {len(html) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
