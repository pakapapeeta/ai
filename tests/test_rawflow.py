import numpy as np

from pricedin.rawflow import N_CH, N_TOK, tokens_for_day


def test_tokens_cover_the_past_exactly_once():
    r = np.random.default_rng(0)
    bars = r.normal(size=(1000, N_CH)).astype(np.float16)
    k = np.array([400, 777])
    t = tokens_for_day(bars, k)
    assert t.shape == (2, N_TOK, N_CH)
    for i, e in enumerate(k):
        b = bars[e - 336:e].astype(np.float64)                        # 84 s of 250 ms bars, nothing newer
        assert np.allclose(t[i, -1], b[-1], atol=1e-5)                # newest token is the last completed bar
        assert np.allclose(t[i, :, 0].sum(), b[:, 0].sum(), atol=1e-3)  # returns add up
        assert np.allclose(t[i, 0, 5], b[:16, 5].mean(), atol=1e-5)   # imbalance is averaged


def test_tokens_ignore_the_future():
    bars = np.random.default_rng(1).normal(size=(1000, N_CH)).astype(np.float16)
    a = tokens_for_day(bars, np.array([500]))
    bars[500:] = 99
    assert np.array_equal(a, tokens_for_day(bars, np.array([500])))
