#let N = json("numbers.json")
#let n(key) = { if key in N { N.at(key) } else { text(red)[?#key?] } }
#set document(title: "Priced in Data")
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.2cm), numbering: "1", number-align: right)
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.95em)
#set math.equation(numbering: "(1)")
#set heading(numbering: "1.")
#show heading: set text(size: 11.5pt)
#show heading: set block(above: 1.5em, below: 0.8em)
#show figure.caption: set text(size: 9.2pt)
#show figure.caption: set align(left)
#show link: set text(fill: rgb("#1b4f9e"))
#set figure(gap: 0.9em, placement: auto)
#show ref: it => {
  if it.element != none and it.element.func() == math.equation {
    link(it.target)[(#numbering("1", ..counter(math.equation).at(it.target)))]
  } else { it }
}
#let corr = math.op("corr")
#let SNR = math.op("SNR")

#align(center)[
  #text(size: 19pt)[Priced in Data]
  #v(-0.4em)
  #text(size: 12.5pt)[What a training choice is worth when labels are almost all noise]
]
#v(0.8em)

#include "abstract.typ"

= The question

A model of short-horizon returns learns from future prices, and those are almost all noise. The best forecast in this paper explains #n("explained_max_10") of the variance of a ten-second return in Bitcoin, its easiest market, and #n("explained_min_60") of a one-minute return in Avalanche, its hardest. People who train such models carry a drawer of remedies. Divide the return by its volatility. Clip it. Use Huber's loss, or predict direction and forget about size. Cut returns into tokens and train with cross-entropy, as language models do. Train on ten-second moves to forecast sixty-second ones. Each has its defenders and usually a backtest.

These look like separate tricks. This note argues that they are one trick with different strengths. When noise is what limits learning, a loss function has a single job, which is to get signal out of each label. A better loss is then worth a definite number of extra samples. Statistics has a name for that number: relative efficiency, from Fisher's papers of the 1920s. It is computed from the noise alone.

So the claim to test is blunt. _Every training choice has a price in units of data, and the price can be read off before anything is trained._ We test it first where the true signal is known, then on 17 billion order-book updates, with the predictions committed to the repository before the measurements were run.

= A loss is a multiplier on data

Let $z$ be a label with unit variance and $x$ the inputs. The signal is weak, meaning that $x$ moves the distribution of $z$ only slightly:
$ p(z | x) = p_0(z) [1 + mu(x) h(z)], $ <weak>
where $mu(x)$ is the signal and $h$ says in which direction labels lean when the signal is on. If the signal is a shift, $h = -p'_0 \/ p_0$. A loss $ell(z, f)$ acts on the network only through its pull on the forecast,
$ g(z) = - lr((partial ell) / (partial f) |)_(f = f_0), $ <pull>
taken at the best constant forecast $f_0$. Averaged over a minibatch of $B$ samples, the gradient has a mean proportional to $EE[g h] thin mu(x)$ minus a restoring term, and a covariance proportional to $EE[g^2] \/ B$. Divide one by the other: training on $ell$ is, step for step, squared-error training on clean targets $mu(x)$ blurred by noise of variance $EE[g^2] \/ EE[g h]^2$. To this order nothing else about the loss reaches the optimiser. That holds for any first-order optimiser, since all of them see the loss only through its gradients.

Two consequences follow. First, sample size and batch size matter only through $T times SNR$ and $B times SNR$. Second, replacing squared error by another loss multiplies the effective number of samples by
$ kappa = (corr(g, mu)^2) / (corr(z, mu)^2). $ <price>
We call $kappa$ the _price_ of the choice. By the Cauchy–Schwarz inequality no pull beats $g prop h$, where $kappa$ equals the variance of the noise times its Fisher information. By Bayes' rule that optimum is
$ h(z) prop EE[mu(x) | z]. $ <best>
In words, the best label is the posterior mean of the signal given what happened afterwards. In the language of state-space models, one should train the filter on the output of the smoother.

*Weights.* Squared error on raw returns $r = sigma z$ is squared error on $z$ with weights $sigma^2$. Its price is $EE[sigma^2]^2 \/ EE[sigma^4]$, which is Kish's effective sample size from survey statistics.

*Tokens.* Cut $z$ into $K$ bins, train by cross-entropy, and read a forecast $sum_k a_k p_k (x)$ off the predicted probabilities. If the $K$ outputs are independent noisy estimates, reading with $a_k$ is worth the same as squared error on the label $a_(k(z))$. Expected-value readout, $a_k = EE[z | k]$, then gives back squared error on binned returns. Only the matched readout $a_k = EE[h | k]$ collects the efficiency of cross-entropy. Section 4 shows where this argument breaks.

*Pricing without knowing $mu$.* On real data the signal is unknown, but any forecast $hat(mu)$ made without sight of the labels can stand in for it. Its errors are unrelated to later noise, so they cancel in the ratio @price. A poor pilot gives a noisy price, not a biased one.

= A laboratory where the signal is known

We draw inputs from a 12-dimensional Gaussian, pass them through a fixed random network to get $mu(x)$, add noise, and train small networks on the result. Because $mu$ is known, model quality is measured without label noise, as the share of the true signal that the forecast misses, $1 - corr(f, mu)^2$. Every loss gets its own learning-rate sweep at every sample size.

#figure(image("../figures/collapse.svg", width: 100%), caption: [Networks trained on labels from 50% to 99.7% noise. Plotted against $T times SNR$, the curves from six noise levels agree to within #n("collapse_spread").]) <fcollapse>

*The currency exists.* Six signal-to-noise ratios give six learning curves (@fcollapse). Counted as $T times SNR$ they are one curve, over a 330-fold range of noise. Noise acts on the optimiser the way theory says as well. Maps of quality over learning rate and number of steps look the same at SNR 1, 0.1 and 0.01 (@fregimes, right). The best rate stays put and the best batch goes from #n("best_batch_1") to #n("best_batch_0.1") to #n("best_batch_0.01"). Rolnick et al. #cite(<rolnick>) saw this effect in image classification; in the weak-signal limit it is an exact exchange rate.

#figure(image("../figures/prices.svg", width: 100%), caption: [Left: predicted against measured price for eleven training choices under five noise laws. Right: the same predictions tested with other networks and optimisers. No parameter is fitted in either panel.]) <fprices>

*Prices are predictable.* @fprices sets predicted prices beside measured ones, where "measured" means the sideways shift between two learning curves of trained networks. Over #n("synth_count") comparisons the median error is #n("synth_median_error") and the log-correlation #n("synth_logcorr"). With fat-tailed labels (Student-t with 2.5 degrees of freedom) a Student-t loss is predicted to be worth #n("sp_student_t__t2_5") times squared error and measures #n("sm_student_t__t2_5"). Predicting only the direction is worth #n("sp_sign__t2_5") and measures #n("sm_sign__t2_5"). With Gaussian labels the same choice wastes a third of the data, predicted #n("sp_sign__gaussian"), measured #n("sm_sign__gaussian"). The largest misses (hollow points) are token models read by their expected value, which do far better than predicted; Section 4 is about them. Next come losses with a corner at zero on Laplace noise, whose peaked density makes the weak-signal expansion converge slowly.

*The price belongs to the label.* We changed the width from 16 to 256, the depth to four layers, the optimiser to SGD and to Muon, and the network to a GRU and a small transformer that read sequences (@fprices, right). For losses on a single output the prices stay where they were on every MLP: over #n("arch_mlp_count") comparisons the median error is #n("arch_mlp_error"). On the two sequence models they hold less tightly (#n("arch_seq_count") comparisons, #n("arch_seq_error")). A sign loss measures #n("am_gru_sign_t3") on the GRU and #n("am_transformer_sign_t3") on the transformer where theory says 1.62, a Student-t loss #n("am_gru_student_t_t3") and #n("am_transformer_student_t_t3") where it says 2.00. Both models were still finding the signal at the largest samples we could afford.

Token models are less obedient. With Adam on MLPs sixteen tokens measure #n("am_mlp_4_layers_16_tokens_t3") to #n("am_mlp_width_256_16_tokens_t3") where theory says 1.98, but with SGD it is #n("am_mlp_sgd_16_tokens_t3") and on the GRU #n("am_gru_16_tokens_t3"). Section 2 compares losses on the same network, and sixteen outputs make it a different one. What that does to the speed of learning changes with the optimiser and the architecture. The theory has nothing to say about it, and why the two cases go in opposite directions is open.

#figure(image("../figures/regimes.svg", width: 100%), caption: [Left: the Student-t loss on Student-t labels is worth nothing extra when labels are clean and approaches its theoretical price as they get noisier. Right: missed signal over learning rate and batch size at fixed $T times SNR$.]) <fregimes>

*Clean labels are different.* At SNR 10 the robust loss is worth #n("robust_at_10") times squared error, at SNR 1 it is worth #n("robust_at_1"), and at SNR 0.01, #n("robust_at_0.01") (theory: 2.0). This is one reason why intuition from images or text does not carry over. There, the loss is a detail.

#include "sections.typ"

#v(0.6em)
#text(size: 9pt)[Code, data notes and the registered predictions: #link("https://github.com/pakapapeeta/ai"). The code, the experiments and the draft of this text were made with Claude Code.]

#show bibliography: set text(size: 9.2pt)
#bibliography("refs.yml", title: "References", style: "ieee")
