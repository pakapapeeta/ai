"""From simulated exchange files to labels: the whole market layer on three markets and three days."""

import subprocess

import numpy as np
import pytest
from market_sim import write_day
from test_tickforge import BIN

from pricedin import choices as ch
from pricedin import market as mk
from pricedin.tickdata import read_tf

DAYS = ["2023-10-11", "2023-10-12", "2023-10-13"]
OUTAGE = (40_000, 40_400)  # seconds after midnight on the second day, SOL only


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("tf")
    for m, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT")):
        (root / sym).mkdir()
        for d, name in enumerate(DAYS):
            hole = OUTAGE if (sym, d) == ("SOLUSDT", 1) else None
            book, trades, *_ = write_day(root, seed=10 * m + d, defects=False, day=d, outage=hole)
            cmd = [str(BIN), str(book), str(trades), str(root / sym / f"{name}.tf")]
            subprocess.run(cmd, check=True, capture_output=True)
    return root


@pytest.fixture(scope="module")
def panel(data):
    return mk.load("SOLUSDT", DAYS[0], DAYS[-1], data=data)


def test_labels_are_future_mid_changes(panel, data):
    f = read_tf(data / "SOLUSDT" / f"{DAYS[2]}.tf")
    rows = np.flatnonzero(panel.day == 2)
    for i in (0, 1234, 8000):
        k = int((f.col("t")[i] - f.qc["day0"]) / 500)
        for h in (1, 10, 60, 300):
            assert panel.ret(h)[rows[i]] == pytest.approx(f.mids[k + 2 * h] - f.mids[k], abs=1e-3)
    b = read_tf(data / "BTCUSDT" / f"{DAYS[2]}.tf")
    k = int((b.col("t")[77] - b.qc["day0"]) / 500)
    assert panel.lead[rows[77], 0, mk.LEAD_S.index(30)] == pytest.approx(b.mids[k + 60] - b.mids[k], abs=1e-3)


def test_samples_near_an_outage_are_masked(panel):
    t = 1_800 + 3.5 + 10 * np.arange(mk.N_GRID)  # seconds after midnight
    ok = panel.ok[panel.day == 1]
    spoiled = (t > OUTAGE[0] - 50) & (t < OUTAGE[1])
    assert not ok[spoiled].any()
    assert ok[(t < OUTAGE[0] - 120) | (t > OUTAGE[1] + 120)].mean() > 0.95


def test_every_training_choice_builds(panel):
    rows = np.flatnonzero(panel.ok)
    vol = mk.VolModel.fit(panel, rows, 30)
    sig = vol.sigma(panel)
    assert (vol.beta >= 0).all() and (sig > 0).all()
    pilot = np.random.default_rng(0).normal(size=len(sig)).astype(np.float32) + panel.ret(30) / sig
    F = ch.fit(panel, 30, vol, pilot, rows)
    C = ch.build(panel, F)
    assert list(C) == ch.ORDER
    for c in C.values():
        assert np.isfinite(c.label).all() and np.isfinite(c.pull).all() and len(c.label) == len(sig)
    # the return-only best label may depend on nothing but the return
    z = C["squared error"].label
    y = C["best label, return only"].label
    order = np.argsort(z)
    assert len(np.unique(y)) <= 64 and np.corrcoef(z[order], y[order])[0, 1] > 0.5


def test_outcome_flow_stops_at_midnight(panel):
    O = mk.outcomes(panel, np.ones(len(panel.day), np.float32), flow=True)
    last = np.flatnonzero(np.diff(panel.day))
    assert (O[last, -4:] == 0).all() and (O[last - 5, -4:] != 0).any()


def test_ridge_agrees_with_least_squares():
    r = np.random.default_rng(3)
    X = r.normal(size=(5000, 4)).astype(np.float32)
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + 3 + r.normal(size=5000)
    w = ch.ridge(X, y, lam=1e-6)
    want = np.linalg.lstsq(np.c_[X, np.ones(5000)], y, rcond=None)[0]
    assert np.allclose(w, want, atol=1e-4) and np.allclose(ch.apply_ridge(X, w), X @ want[:4] + want[4], atol=1e-4)
