import numpy as np
import pytest

from pricedin.synth import shift

T = np.log(6400.0 * 2 ** np.arange(8))


@pytest.mark.parametrize("k", [0.15, 0.6, 1.0, 1.7, 5.0])
def test_recovers_a_known_multiplier(k):
    risk = lambda t: 1 / (1 + (np.exp(t) / 5000) ** 0.4)
    assert shift(T, risk(T), risk(T + np.log(k))) == pytest.approx(k, rel=0.03)


def test_refuses_to_guess():
    assert np.isnan(shift(T, np.exp(-0.3 * T), np.exp(-0.3 * (T + 9))))
    assert np.isnan(shift(T[:3], np.exp(-0.3 * T[:3]), np.exp(-0.3 * (T[:3] + 1))))
