import numpy as np
import pytest

from pricedin import pricing as pr
from pricedin import theory as th


@pytest.fixture(scope="module")
def world():
    r = np.random.default_rng(1)
    n = 3_000_000
    mu = r.normal(size=n)
    z = 0.1 * mu + r.standard_t(3, n) / np.sqrt(3)  # 1% signal
    return r, mu, z, np.repeat(np.arange(300), n // 300)


def test_price_from_data_matches_theory(world):
    r, mu, z, day = world
    for pull, want in ((np.sign(z), th.price(th.mae(), th.T3)), (np.clip(z, -1, 1), th.price(th.huber(1), th.T3))):
        k, lo, hi = pr.price(pull, z, mu, day)
        assert lo < k < hi and k == pytest.approx(want, rel=0.06)


def test_a_bad_pilot_does_not_bias_the_price(world):
    r, mu, z, day = world
    good = pr.price(np.sign(z), z, mu, day)[0]
    poor = pr.price(np.sign(z), z, 0.5 * mu + r.normal(size=len(mu)), day)[0]
    assert poor == pytest.approx(good, rel=0.08)


def test_bootstrap_is_over_days(world):
    r, mu, z, day = world
    m = pr.day_moments(z, mu, day)
    assert m.shape == (300, 6) and pr.corr2(m.sum(0)) == pytest.approx(np.corrcoef(z, mu)[0, 1] ** 2, rel=1e-9)


def test_edges_keep_zero_returns_together():
    z = np.r_[np.zeros(500), np.linspace(-3, 3, 501)]
    e = pr.quantile_edges(z, 8)
    b = np.searchsorted(e, z, side="right")
    assert len(set(b[:500])) == 1 and (np.diff(e) > 0).all()


def test_student_scale():
    z = 0.7 * np.random.default_rng(0).standard_t(4, 400_000)
    assert pr.student_scale(z, 4.0) == pytest.approx(0.7, rel=0.01)


def test_the_example_runs_and_ranks_labels():
    import runpy
    from contextlib import redirect_stdout
    from io import StringIO
    from pathlib import Path

    with redirect_stdout(StringIO()) as f:
        runpy.run_path(str(Path(__file__).parent.parent / "examples" / "price_your_labels.py"))
    rows = {line[:28].strip(): float(line[28:36]) for line in f.getvalue().splitlines()[1:]}
    assert rows["squared error"] == 1.0
    assert rows["first 10 s of the move"] > 4 > rows["direction only"] > 0.5


def test_a_learning_curve_can_be_extended_past_the_data():
    """Exact at the measured points, continuous at the last one, and right ten times further out."""
    curve = lambda lt: 0.12 / np.sqrt(1 + np.exp(-0.6 * (lt - np.log(5_000))))
    lt = np.log(2_500 * 2.0 ** np.arange(8))
    f = pr.extend(lt, curve(lt))
    np.testing.assert_allclose(f(lt), curve(lt), rtol=1e-12)
    np.testing.assert_allclose(f(lt[-1] + 1e-9), curve(lt[-1]), rtol=1e-6)
    np.testing.assert_allclose(f(lt[-1] + np.log(10)), curve(lt[-1] + np.log(10)), rtol=0.01)
    assert np.isnan(f(lt[0] - 0.1))


def test_affordable_tokens_counts_signal_not_samples():
    assert pr.affordable_tokens(1_000_000, 0.5) == 250_000
    assert pr.affordable_tokens(1_000_000, 0.01) == 2525
    assert pr.affordable_tokens(100_000, 0.01) == 252  # a tenth of the data, a tenth of the vocabulary
