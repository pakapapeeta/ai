import numpy as np
import pytest

from pricedin.synth import envelope, shift

T = np.log(6400.0 * 2 ** np.arange(8))


@pytest.mark.parametrize("k", [0.15, 0.6, 1.0, 1.7, 5.0])
def test_recovers_a_known_multiplier(k):
    risk = lambda t: 1 / (1 + (np.exp(t) / 5000) ** 0.4)
    assert shift(T, risk(T), risk(T + np.log(k))) == pytest.approx(k, rel=0.03)


def test_refuses_to_guess():
    assert np.isnan(shift(T, np.exp(-0.3 * T), np.exp(-0.3 * (T + 9))))
    assert np.isnan(shift(T[:3], np.exp(-0.3 * T[:3]), np.exp(-0.3 * (T[:3] + 1))))


def test_a_diverged_learning_rate_never_wins():
    """[lr, seed]: the second rate is best, one seed of the third blew up."""
    risk = np.array([[0.3, 0.3], [0.2, 0.2], [0.1, np.nan]])
    tuned, best = envelope(risk)
    assert best == 1
    np.testing.assert_array_equal(tuned, [0.2, 0.2])
