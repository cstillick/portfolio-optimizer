import random
from src.optimizer import optimize, cov_matrix, port_stats, returns_from_prices

def _synth(n, mu, sigma, seed):
    r = random.Random(seed); return [r.gauss(mu, sigma) for _ in range(n)]

def test_weights_sum_to_one():
    series = [_synth(150, 0.001, 0.01, 1), _synth(150, 0.0008, 0.012, 2)]
    res = optimize(series, seed=7)
    assert abs(sum(res["weights"]) - 1.0) < 1e-9
    assert all(w >= 0 for w in res["weights"])

def test_returns_from_prices():
    r = returns_from_prices([100, 110, 99])
    assert abs(r[0]-0.1) < 1e-9 and abs(r[1]+0.1) < 1e-9

def test_diversification_lowers_vol():
    # two uncorrelated equal assets -> min-var combo beats either alone
    a = _synth(300, 0.0, 0.02, 1); b = _synth(300, 0.0, 0.02, 99)
    cov, mus = cov_matrix([a, b])
    _, solo = port_stats([1, 0], mus, cov)
    _, mix = port_stats([0.5, 0.5], mus, cov)
    assert mix < solo
