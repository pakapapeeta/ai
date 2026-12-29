"""The prices must reproduce textbook efficiencies before any network depends on them."""
import numpy as np
import pytest

from pricedin import theory as th


def t_scale(nu):
    return np.sqrt((nu - 2) / nu)


@pytest.mark.parametrize("law", [th.GAUSS, th.LAPLACE, th.T3, th.T5])
def test_laws_are_normalised(law):
    assert law.mean(law.z) == pytest.approx(0, abs=1e-9)
    assert law.var == pytest.approx(1, rel=0.01)
    assert law.mean(law.z * law.h) == pytest.approx(1, rel=0.01)  # a unit shift moves the mean by one


def test_textbook_efficiencies():
    assert th.price(th.mae(), th.GAUSS) == pytest.approx(2 / np.pi, rel=2e-3)
    assert th.price(th.mae(), th.LAPLACE) == pytest.approx(2, rel=1e-2)
    assert th.price(th.huber(1.345), th.GAUSS) == pytest.approx(0.95, abs=2e-3)       # Huber's tuning constant
    assert th.price(th.mae(), th.T3) == pytest.approx(4 * 3 * 0.36755 ** 2, rel=1e-2)
    for nu in (3.0, 5.0):
        fisher = nu * (nu + 1) / ((nu - 2) * (nu + 3))
        law = th.unit_t(nu)
        assert law.fisher * law.var == pytest.approx(fisher, rel=1e-2)
        assert th.price(th.student(nu, t_scale(nu)), law) == pytest.approx(fisher, rel=1e-2)


def test_sign_and_two_tokens_are_the_same_thing():
    two = th.Tokens.equal_mass(th.GAUSS, 2)
    for r in ("mean", "matched"):
        assert two.price(th.GAUSS, r) == pytest.approx(2 / np.pi, rel=2e-3)
    assert th.price(th.sign_logistic(), th.GAUSS) == pytest.approx(2 / np.pi, rel=2e-3)


@pytest.mark.parametrize("law", [th.GAUSS, th.LAPLACE, th.T3, th.T5])
def test_no_loss_beats_fisher(law):
    cap = law.fisher * law.var * (1 + 1e-6)
    for p in (th.mse(), th.mae(), th.huber(1), th.clipped_mse(2), th.sign_logistic(), th.student(4, 0.7)):
        assert th.price(p, law) <= cap
    for K in (2, 4, 16, 64):
        t = th.Tokens.equal_mass(law, K)
        assert t.price(law, "mean") <= t.price(law, "matched") * (1 + 1e-9) <= cap * (1 + 1e-9)


def test_fine_tokens_approach_fisher_only_with_the_matched_readout():
    t = th.Tokens.equal_mass(th.T3, 512)
    assert t.price(th.T3, "matched") == pytest.approx(2.0, rel=0.02)
    assert t.price(th.T3, "mean") < 1.35


def test_kish():
    assert th.kish(np.ones(10)) == 1
    s = np.exp(np.random.default_rng(0).normal(0, 0.5, 2_000_000))
    assert th.kish(s ** 2) == pytest.approx(np.exp(-4 * 0.25), rel=0.02)
