# Registered predictions for real order flow

*Committed before any of the fourteen alternatives to squared error was trained on, and before
anything was scored on the test period (21 January to 30 March 2024). The predictions use
training days only (18 May to 31 December 2023). The one market model trained earlier was the
squared-error baseline, on three symbols and scored on validation days, to pick the network
size.*

## What is being predicted

Ten Binance perpetual futures, three horizons (10, 30 and 60 seconds), fifteen ways to train the
same two-layer network. Quality is the IC: the correlation between forecast and
volatility-normalised return on the test days.

Each training choice gets two numbers in advance.

- **Price κ.** The squared correlation of the loss's per-sample pull with a pilot forecast,
  relative to squared error. It says how many samples of squared-error training one sample is
  worth.
- **Alignment A.** Some labels are easy to learn because they reward a slightly different thing.
  One ridge solve per label, on 120 days, measures how useful the function it teaches is for the
  return we want, relative to squared error.

Then every learning curve follows from the squared-error curve alone:

    IC(choice, T) = A × IC(squared error, κ T)

## The numbers

Geometric mean of κ and mean of A over the ten symbols, as "κ · A". The 450 individual
predictions are in [`results/market_predicted_prices.json`](../results/market_predicted_prices.json).

| training choice | 10 s | 30 s | 60 s |
|---|---|---|---|
| raw returns | <0.05 · 0.30 | <0.05 · 0.21 | <0.05 · 0.16 |
| clipped at 3 | 1.11 · 1.00 | 1.09 · 1.00 | 1.09 · 1.00 |
| Huber | 1.20 · 0.99 | 1.17 · 0.98 | 1.17 · 0.96 |
| absolute error | 1.08 · 0.96 | 1.02 · 0.96 | 1.01 · 0.92 |
| direction only | 1.08 · 0.96 | 1.02 · 0.96 | 1.01 · 0.92 |
| Student-t | 1.06 · 0.96 | 1.12 · 0.96 | 1.13 · 0.92 |
| 3 tokens | 1.09 · 0.97 | 1.07 · 0.96 | 1.07 · 0.93 |
| 16 tokens, mean | 1.10 · 1.00 | 1.09 · 1.00 | 1.09 · 0.99 |
| 16 tokens, matched | 1.24 · 0.98 | 1.21 · 0.97 | 1.23 · 0.94 |
| shorter horizon | 1.53 · 0.97 | 2.00 · 0.99 | 2.23 · 1.01 |
| realised-vol label | 1.27 · 0.97 | 1.32 · 0.96 | 1.42 · 0.91 |
| best label, return only | 1.25 · 0.98 | 1.22 · 0.97 | 1.24 · 0.93 |
| best label, price path | 3.85 · 0.95 | 7.16 · 0.94 | 11.35 · 0.95 |
| best label, path and flow | 5.52 · 0.98 | 10.86 · 0.97 | 17.63 · 0.98 |

## What I expect

1. For the choices that only transform the return (clipping to 16 tokens, and the return-only
   best label) the measured κ, after dividing out A, tracks the registered κ symbol by symbol.
   Pass: log-correlation above 0.7 and a median error under 25%.
2. Squared error on raw returns is the worst choice everywhere. A few crash minutes own the loss.
3. "Direction only" beats squared error where κ says so (BTC and ETH at 10 s) and loses where it
   says so (LINK and AVAX at 60 s).
4. The two path labels win by a wide margin when data is short, because κ is 4 to 18. At full
   data the squared-error curve has flattened, A takes over, and the margin shrinks or reverses.
5. Absolute error breaks the formula at 10 s. Up to 48% of returns are exactly zero there, the
   median is zero whatever the inputs say, and the network should learn close to nothing.
6. Both readouts of the 16-token network score the same, against the linear theory's 1.10
   versus 1.24. The synthetic experiments already showed this.

## Protocol

Two hidden layers of 64 units, Adam, two passes, learning rate chosen per choice and sample size
on validation days (1 to 20 January 2024). Architecture and passes were picked for squared error
alone, so the baseline had first pick. Samples are spaced one horizon apart so labels never
overlap. Intervals resample whole test days.

---

## How they came out

*Added after the measurements. Everything above the line stands as it was committed before them.*

The formula first, since everything rests on it. Over <!--n:law_points-->3,210<!--/n--> combinations of
market, horizon, choice and sample size its median error is <!--n:law_error-->1.6%<!--/n--> of the IC.
Assuming that the choice makes no difference gives <!--n:law_null-->2.6%<!--/n-->. It called the direction of
the change right <!--n:sign_right-->84%<!--/n--> of the time, and <!--n:sign_right_big-->93%<!--/n--> of the
time when it called for more than 2%. It explains <!--n:law_r2-->52%<!--/n--> of the variation in IC gains.
Absolute error (see 5) and raw returns (a price too close to zero to place on a curve) are not in these
figures.

Neither half of the formula does this alone. The price without the alignment explains
<!--n:r2_all_price-->−9%<!--/n-->, the alignment without the price <!--n:r2_all_alignment-->26%<!--/n-->. And
they divide the work. For the eight choices that only transform the return, the alignment explains
<!--n:r2_ret_alignment-->58%<!--/n--> and adding the price changes nothing
(<!--n:r2_ret_both-->57%<!--/n-->): on these labels a loss is worth at most a quarter more data, and data has
become cheap. For labels built from other outcomes each half alone is useless
(<!--n:r2_out_price-->−5%<!--/n--> and <!--n:r2_out_alignment-->−7%<!--/n-->) and both together explain
<!--n:r2_out_both-->47%<!--/n-->.

Then the six expectations.

1. **Failed.** The log-correlation is <!--n:ret_corr-->−0.11<!--/n-->, far under the bar of 0.7. The median
   error is <!--n:ret_err-->18%<!--/n-->, inside the bar of 25%. Both had to pass.
2. **Half right.** With the least data raw returns are the worst choice in <!--n:raw_worst_small-->26<!--/n-->
   of 30 cells. With all of it they are worst in <!--n:raw_worst_full-->9<!--/n--> and absolute error in
   <!--n:abs_worst_full-->19<!--/n-->.
3. **Half right, through a slip of mine.** Direction only loses at LINK and AVAX as expected. It does not
   win at BTC and ETH: with all the data it ends <!--n:dir_BTC-->4.1%<!--/n--> and <!--n:dir_ETH-->3.2%<!--/n-->
   behind squared error. I had read κ and forgotten A. The formula uses both, and said
   <!--n:dirp_BTC-->3.0%<!--/n--> and <!--n:dirp_ETH-->2.8%<!--/n-->.
4. **Held.** With the least data the path-and-flow label is ahead in <!--n:flow_wins_small-->30<!--/n--> of
   30 cells, by <!--n:small_10_best_label_path_and_flow-->+7%<!--/n-->,
   <!--n:small_30_best_label_path_and_flow-->+21%<!--/n--> and
   <!--n:small_60_best_label_path_and_flow-->+24%<!--/n--> on average at 10, 30 and 60 seconds. With all the
   data it trails in <!--n:flow_trails_full-->30<!--/n--> of 30, by about 5%.
5. **Held.** At 10 seconds absolute error ends <!--n:behind_full_10_absolute_error-->26%<!--/n--> behind squared error,
   where the formula says <!--n:absp_full_10-->3%<!--/n-->. The damage runs from <!--n:abs_10_least-->10%<!--/n-->
   to <!--n:abs_10_most-->51%<!--/n--> and follows the share of zero returns (correlation
   <!--n:zero_abs_corr-->−0.80<!--/n--> over the ten markets). "Close to nothing" was too strong, and the
   share of zeros reaches <!--n:zero_ADA_train-->57%<!--/n--> in ADA, more than the 48% I wrote.
6. **Failed, and again the formula knew better.** With all the data the expected value beats the matched
   readout in <!--n:mean_beats_matched-->30<!--/n--> of 30 cells. The formula had called for that in all 30, by
   <!--n:evp_10-->1.5%<!--/n-->, <!--n:evp_30-->2.4%<!--/n--> and <!--n:evp_60-->4.9%<!--/n--> at the three horizons,
   and the networks gave <!--n:evm_10-->1.2%<!--/n-->, <!--n:evm_30-->2.5%<!--/n--> and
   <!--n:evm_60-->5.4%<!--/n-->. Carrying the laboratory result over by hand, I had again left out A.

### Why the first one failed

The bar left no room. Registered prices of the eight return-only choices differ by about
<!--n:ret_spread-->12%<!--/n-->, and a measured price is uncertain by about <!--n:ret_noise-->12%<!--/n-->. A
perfect forecast would have reached a correlation of roughly <!--n:ret_best_corr-->0.70<!--/n-->. I should
have worked that out before writing 0.7.

A price is also a fragile thing to measure on a flat curve. In the upper half of the squared-error curves
the IC rises by <!--n:slope-->2.7%<!--/n--> when the data grows by a factor of e. One percent of error in the
IC, or in A, then moves the measured price by <!--n:one_percent-->45%<!--/n-->. Compared on the IC itself
the same registered numbers do well: over the 240 learning curves of these eight choices, the average gain
the formula called for and the average gain measured have a correlation of
<!--n:ret_gain_corr-->0.77<!--/n-->. That comparison was not registered.

And the noise law moved. Coins got dearer over the winter, so ticks shrank against them. In ADA the tick
went from <!--n:tick_ADA_train-->3.4<!--/n--> to <!--n:tick_ADA_test-->1.6<!--/n--> basis points and the share
of exactly-zero returns over 10 seconds from <!--n:zero_ADA_train-->57%<!--/n--> to
<!--n:zero_ADA_test-->25%<!--/n-->. Leaving ADA out lifts the correlation, but only to
<!--n:ret_corr_no_ada-->0.15<!--/n-->.

### Bias is not a constant

The formula gives each label one alignment A for all sample sizes. Split its errors by sample size and
that turns out to be its main fault. With a 64th of the data the formula is off by <!--n:kind_ridge_6-->−0.2%<!--/n--> in the
median, which is nothing. With all the data it is too kind by <!--n:off_ridge_0-->1.7%<!--/n-->.

[`market_diagnose.py`](../experiments/market_diagnose.py) measures the alignment again, on the same training
days, with networks in place of ridge. Now the formula is right with all the data (<!--n:kind_network_0-->−0.2%<!--/n-->) and too
harsh with a 64th (<!--n:kind_network_6-->−2.1%<!--/n-->). A network that has seen more data has learned finer functions of its
inputs, and those are where labels disagree. For robust losses they disagree about large moves
([`market_tails.py`](../experiments/market_tails.py)): at 60 seconds Huber trails squared error by
<!--n:tail_huber_body_60-->3%<!--/n--> in its correlation with the part of a return inside two standard deviations, and by
<!--n:tail_huber_excess_60-->38%<!--/n--> with the part beyond. The network alignment also sees the failure of absolute error
coming, at <!--n:AN_10_absolute_error-->0.58<!--/n--> for 10 seconds where ridge said <!--n:A_10_absolute_error-->0.96<!--/n-->.

![Alignment from ridge fits small samples, alignment from networks fits large ones](../figures/alignment.png)

### The same prices on raw order flow

This test was planned but not registered. The prices in it are the registered ones.
[`market_rawflow.py`](../experiments/market_rawflow.py) takes the 104 features away and gives the networks
bars of raw order flow. The labels and their registered prices stay. Alignment is measured again on the new
input. Over <!--n:raw_count-->54<!--/n--> comparisons (Bitcoin, Ether and Solana, whose bars were kept, at three horizons), registered and measured price have a log-correlation of
<!--n:raw_corr-->0.93<!--/n--> and a median error of <!--n:raw_price_err-->18%<!--/n-->. The formula misses the IC by <!--n:raw_err-->2.8%<!--/n--> in the median, against
<!--n:raw_null-->4.5%<!--/n--> for assuming that the choice makes no difference.

Raw flow leaves more to learn, so the learning curves stay steep and sideways shifts can be measured. That
helps the labels built from other outcomes. The choices that only transform the return still cannot be told
apart: their registered prices are as close together as before, and on their own they reach a
log-correlation of <!--n:raw_ret_corr-->0.01<!--/n-->.
