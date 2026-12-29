# The data, and what was wrong with it

## Source

Binance's public archive of USD-margined perpetual futures, read from its S3 origin. Two files per
symbol and day: `bookTicker`, every change of the best bid and ask, and `aggTrades`, every trade with
its aggressor side. Ten symbols (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, LINK, AVAX, LTC), 320 days from
16 May 2023 to 30 March 2024, the last day the vendor published quotes in this form.

That is 219 GB compressed, 1.69 TB of CSV, 17.1 billion quotes and 1.4 billion trades. Nothing raw is
stored. [`scripts/fetch.py`](../scripts/fetch.py) checks each archive against the vendor's SHA-256,
streams it through [`cpp/tickforge.cpp`](../cpp/tickforge.cpp) and deletes it. The full run took about 50
minutes on four cores and left 15 GB of derived samples. This repository contains no vendor data.

## Defects

**Two recorders riffled into one file.** On 54 symbol-days, mostly BTC and ETH in February 2024, the
quote file holds two or three sorted recordings interleaved row by row. Consecutive lines are hours apart:

    update_id       bid        time (UTC)
    3980447018125   117.092    00:00:00.004
    3986428847357   112.633    23:17:10.507
    3980447018245   117.092    00:00:00.006
    3986428847361   112.633    23:17:10.507

Read in file order, SOL jumps four percent and back on every line. A reader that drops rows whose update
id goes backwards throws away between half and 99 percent of the day and reports no error. The first
version of this pipeline did exactly that, and a counter gave it away: 1.29 billion rows rejected and gaps
of 85,000 seconds. The fix splits such files into their sorted runs and merges them. A test riffles a
clean simulated day and requires bit-identical output.

**Scientific notation.** Trades of ten million coins or more are written `1.2232241E7`. A parser that
stops at the `E` shifts every later column by one. It now reads exponents, and any row that does not end
exactly at a newline stops the run.

**Partial days and outages.** 16 and 17 May 2023 begin mid-session and 22 September 2023 is incomplete;
all three are dropped. On 8 March 2024 all ten symbols stop for 66 minutes, and five other days have gaps
of more than two minutes. Samples whose inputs or labels touch an outage are masked.

## From events to samples

One sample every ten seconds, offset by 3.5 seconds from round clock times, on which scheduled orders
cluster. A sample stamped *t* sees every event up to *t* and nothing later; a test corrupts the future of
a simulated day and requires all earlier samples to be unchanged to the bit.

Each sample carries 56 features of its own market: order-flow imbalance, trade imbalance and price moves
at eight time scales from 0.25 to 1,000 seconds, realised volatility, queue imbalance, activity rates, the
state of the book. It also carries the 24 flow features of two large markets (BTC and ETH, or SOL in place
of the market being forecast).

Labels are log changes of the mid price over 10, 30 or 60 seconds, divided by a volatility forecast. That
forecast is a non-negative mix of past realised variances at eight time scales, fitted on training days.

| period | days | use |
|---|---|---|
| 18 May to 31 Dec 2023 | 227 | training, pilot forecast, prices |
| 1 to 20 Jan 2024 | 20 | learning rates |
| 21 Jan to 30 Mar 2024 | 70 | test |

## Speed

`tickforge` inflates, parses, merges and featurises about 3.5 million rows a second per core during the
full run, and seven million when it has the machine to itself. Decompression is Intel's ISA-L. Decimal
fields are parsed eight digits at a time. Decay factors come from a table because time gaps are small
integers, and the eight time scales update in one vector operation.
