"""tickforge against a slow, independently written reference that recomputes every sum from scratch."""

import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
from market_sim import DAY0, write_day

from pricedin.tickdata import AUX, BARS, FEATURES, TAUS, read_tf

BIN = Path(__file__).parent.parent / "cpp" / "tickforge"


@pytest.fixture(scope="module")
def day(tmp_path_factory):
    if not BIN.exists():
        subprocess.run(["make", "-C", str(BIN.parent)], check=True)
    d = tmp_path_factory.mktemp("sim")
    book, trades, rows, trd = write_day(d)
    subprocess.run([str(BIN), str(book), str(trades), str(d / "o.tf"), "--bars"], check=True, capture_output=True)
    return read_tf(d / "o.tf"), rows, trd


def clean(rows):
    """Drop crossed and repeated rows and forbid time running backwards, as documented."""
    out, last_id, last_t = [], -1, -1
    for i, bp, bq, ap, aq, t, _ in rows:
        if ap <= bp or i <= last_id:
            continue
        last_id, last_t = i, max(t, last_t)
        out.append((last_t, round(bp, 8), bq, round(ap, 8), aq))
    return out


def test_quality_counters(day):
    d, rows, trd = day
    assert d.qc["repeated"] == 1 and d.qc["crossed"] == 1 and d.qc["late_quote"] == 1
    assert d.qc["quotes"] == len(clean(rows)) - 1 and d.qc["trades"] == len(trd)
    assert d.qc["tick_e8"] == 10_000_000


def test_samples_match_direct_sums(day):
    d, rows, trd = day
    q = clean(rows)
    t = np.array([r[0] for r in q])
    bp, bq, ap, aq = (np.array([r[k] for r in q]) for k in range(1, 5))
    m, im = np.log((bp + ap) / 2), (bq - aq) / (bq + aq)
    e = np.zeros(len(q))
    for k in range(1, len(q)):
        e[k] = (
            bq[k] * (bp[k] >= bp[k - 1])
            - bq[k - 1] * (bp[k] <= bp[k - 1])
            - aq[k] * (ap[k] <= ap[k - 1])
            + aq[k - 1] * (ap[k] >= ap[k - 1])
        )
    r = np.r_[0, np.diff(m)]
    tt = np.array([x[0] for x in trd])
    vol = np.array([x[1] for x in trd])
    sg = np.where([x[2] for x in trd], -vol, vol)
    F = {n: i for i, n in enumerate(FEATURES)}
    for row in (0, 1, 777, 4000, d.x.shape[0] - 1):
        g = int(d.aux[row, 0])
        assert (g - DAY0) % 10_000 == 3_500
        n, nt = np.searchsorted(t, g, side="right"), np.searchsorted(tt, g, side="right")
        assert d.aux[row, AUX.index("mid")] == pytest.approx((bp[n - 1] + ap[n - 1]) / 2, rel=1e-12)
        assert d.aux[row, AUX.index("quote_age")] == g - t[n - 1]
        assert d.aux[row, AUX.index("c_ofi")] == pytest.approx(e[:n].sum(), rel=1e-9)
        dep = d.aux[row, AUX.index("depth")]
        slow = (np.exp(-(g - tt[:nt]) / 1e6) * vol[:nt]).sum() / 1000 + 1e-12
        for k, tau in enumerate(TAUS):
            w, wt = np.exp(-(g - t[:n]) / 1e3 / tau), np.exp(-(g - tt[:nt]) / 1e3 / tau)
            rv = (w * r[:n] ** 2).sum() / tau * 1e8
            assert d.aux[row, 4 + k] == pytest.approx(rv, rel=1e-6, abs=1e-12)
            f = lambda name: float(d.x[row, F[f"{name}_{tau:g}s"]])
            assert f("ofi") == pytest.approx((w * e[:n]).sum() / ((w * abs(e[:n])).sum() + 0.1 * dep), abs=2e-3)
            assert f("tflow") == pytest.approx(
                (wt * sg[:nt]).sum() / ((wt * vol[:nt]).sum() + 0.1 * tau * slow), abs=2e-3
            )
            # time-weighted averages of a piecewise-constant path, integrated exactly
            edge = np.exp(-(g - np.r_[t[:n], g]) / 1e3 / tau)
            hold = np.diff(edge)
            hold[0] += edge[0]
            if tau <= 100:
                assert f("imb") == pytest.approx((hold * im[:n]).sum(), abs=2e-3)
            sig = math.sqrt(d.aux[row, 4 + 7] / 1e8 + d.aux[row, AUX.index("floor_var")] / 1e8)
            assert f("ret") == pytest.approx(
                (m[n - 1] - (hold * m[:n]).sum()) / (sig * math.sqrt(tau)), rel=3e-3, abs=3e-3
            )


def test_mid_path_and_bars(day):
    d, rows, trd = day
    q = clean(rows)
    t = np.array([r[0] for r in q])
    m = np.log([(r[1] + r[3]) / 2 for r in q])
    for k in (3000, 9999, 100_001, 172_000):
        n = np.searchsorted(t, DAY0 + 500 * k, side="right")
        assert d.mids[k] == pytest.approx((m[n - 1] - m[0]) * 1e4, abs=1e-3)
    ret = d.bars[:, BARS.index("ret")].astype(np.float64)
    assert ret[40_000:41_000].sum() == pytest.approx(
        (
            m[np.searchsorted(t, DAY0 + 250 * 41_000, side="right") - 1]
            - m[np.searchsorted(t, DAY0 + 250 * 40_000, side="right") - 1]
        )
        * 1e4,
        abs=0.05,
    )


def test_interleaved_shards_are_put_back_in_order(tmp_path):
    """The vendor sometimes riffles two recorder shards together, one row from each in turn."""
    import zipfile

    book, trades, rows, _ = write_day(tmp_path, 30_000, 3_000, defects=False)
    run = lambda out: (
        subprocess.run(
            [str(BIN), str(book), str(trades), str(tmp_path / out), "--bars"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    assert '"shards":1' in run("a.tf")
    cut = 21_000
    a, b, mixed = rows[:cut], rows[cut:], []
    while a or b:
        mixed += a[:2] + b[:1]
        a, b = a[2:], b[1:]
    with zipfile.ZipFile(book, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "b.csv", "h\n" + "".join(f"{i},{p:.8f},{q:.8f},{r:.8f},{s:.8f},{t},{u}\n" for i, p, q, r, s, t, u in mixed)
        )
    assert '"shards":2' in run("b.tf")
    assert (tmp_path / "a.tf").read_bytes() == (tmp_path / "b.tf").read_bytes()


def test_no_lookahead(tmp_path):
    """Corrupting the future must not change a single past sample."""
    book, trades, rows, _ = write_day(tmp_path, defects=False)
    subprocess.run([str(BIN), str(book), str(trades), str(tmp_path / "a.tf")], check=True, capture_output=True)
    cut = len(rows) // 2
    import zipfile

    with zipfile.ZipFile(book, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "b.csv",
            "h\n"
            + "".join(
                f"{a},{(b if i < cut else b * 1.5):.8f},{c:.8f},{(dd if i < cut else dd * 1.5):.8f},{e:.8f},{f},{g}\n"
                for i, (a, b, c, dd, e, f, g) in enumerate(rows)
            ),
        )
    subprocess.run([str(BIN), str(book), str(trades), str(tmp_path / "b.tf")], check=True, capture_output=True)
    a, b = read_tf(tmp_path / "a.tf"), read_tf(tmp_path / "b.tf")
    past = a.aux[:, 0] < rows[cut][5]
    assert past.sum() > 1000 and np.array_equal(a.x[past], b.x[past]) and not np.array_equal(a.x[~past], b.x[~past])


def test_corrupt_input_is_an_error(tmp_path):
    book, trades, *_ = write_day(tmp_path, 5000, 500)
    book.write_bytes(book.read_bytes()[: book.stat().st_size // 2])
    p = subprocess.run([str(BIN), str(book), str(trades), str(tmp_path / "x.tf")], capture_output=True, text=True)
    assert p.returncode == 1 and "truncated" in p.stderr and not (tmp_path / "x.tf").exists()


def test_malformed_row_is_an_error(tmp_path):
    """One unreadable field must stop the run, not silently shift the columns after it."""
    import zipfile

    book, trades, *_ = write_day(tmp_path, 5000, 500)
    with zipfile.ZipFile(trades) as z:
        txt = z.read("t.csv").decode().splitlines()
    txt[200] = txt[200].replace(".", ".1x", 1)
    with zipfile.ZipFile(trades, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("t.csv", "\n".join(txt) + "\n")
    p = subprocess.run([str(BIN), str(book), str(trades), str(tmp_path / "x.tf")], capture_output=True, text=True)
    assert p.returncode == 1 and "malformed row 200" in p.stderr
