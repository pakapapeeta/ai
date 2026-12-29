"""A toy exchange. Produces files in the vendor's format so tests ship no vendor data."""

import zipfile

import numpy as np

DAY0 = 1_696_982_400_000


def write_day(folder, n_quotes=60_000, n_trades=9_000, seed=0, tick=0.1, defects=True, day=0, outage=None):
    r = np.random.default_rng(seed)
    start = DAY0 + day * 86_400_000
    tq = start + np.sort(r.integers(5, 86_390_000, n_quotes))
    if outage:  # the recorder goes silent between two times of day, in seconds
        inside = (tq > start + outage[0] * 1000) & (tq < start + outage[1] * 1000)
        tq = np.sort(np.where(inside, start + outage[0] * 1000, tq))
    bid = np.round(27_000 / tick) + np.cumsum(r.choice([-1, 0, 0, 0, 0, 1], n_quotes))
    spr = r.choice([1, 1, 1, 1, 2, 3], n_quotes)
    bq, aq = np.round(r.lognormal(0, 1, n_quotes), 3) + 0.001, np.round(r.lognormal(0, 1, n_quotes), 3) + 0.001
    ids = np.cumsum(r.integers(1, 9, n_quotes)) + 10**12
    rows = [
        [int(ids[i]), bid[i] * tick, bq[i], (bid[i] + spr[i]) * tick, aq[i], int(tq[i]), int(tq[i]) + 4]
        for i in range(n_quotes)
    ]
    if defects:  # duplicated row, crossed book, and a timestamp that runs backwards
        rows.insert(500, list(rows[498]))
        rows[900][3] = rows[900][1]
        rows[1500][5] = rows[1498][5] - 7
    tt = start + np.sort(r.integers(5, 86_390_000, n_trades))
    qty = np.round(r.lognormal(-2, 1.2, n_trades), 3) + 0.001
    side = r.random(n_trades) < 0.5
    fmt = [f"{v:.3f}" for v in qty]
    fmt[40], fmt[41] = "1.2232241E3", "2.0184565E2"  # the vendor does this for large sizes
    book, trades = folder / "book.zip", folder / "trades.zip"
    with zipfile.ZipFile(book, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "b.csv",
            "update_id,best_bid_price,best_bid_qty,best_ask_price,best_ask_qty,transaction_time,event_time\n"
            + "".join(f"{a},{b:.8f},{c:.8f},{d:.8f},{e:.8f},{f},{g}\n" for a, b, c, d, e, f, g in rows),
        )
    with zipfile.ZipFile(trades, "w", zipfile.ZIP_DEFLATED) as z:  # short decimals: the other branch of the parser
        z.writestr(
            "t.csv",
            "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n"
            + "".join(
                f"{i},{27_000 + i % 7},{fmt[i]},{i},{i},{tt[i]},{str(bool(side[i])).lower()}\n" for i in range(n_trades)
            ),
        )
    trd = [(int(tt[i]), float(fmt[i]), bool(side[i])) for i in range(n_trades)]
    return book, trades, rows, trd
