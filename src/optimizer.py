"""Markowitz mean-variance portfolio optimization with a pure-Python (no numpy)
covariance estimator and a long-only minimum-variance / efficient-frontier solver."""
import math, random

def mean(xs):
    return sum(xs) / len(xs)

def returns_from_prices(prices):
    return [(prices[i] / prices[i-1] - 1) for i in range(1, len(prices))]

def cov_matrix(series):
    """series: list of return lists (one per asset, equal length)."""
    n = len(series); m = len(series[0]); mus = [mean(s) for s in series]
    cov = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            cov[i][j] = sum((series[i][k]-mus[i])*(series[j][k]-mus[j]) for k in range(m)) / (m-1)
    return cov, mus

def port_stats(weights, mus, cov):
    ret = sum(w*mu for w, mu in zip(weights, mus))
    var = sum(weights[i]*weights[j]*cov[i][j]
              for i in range(len(weights)) for j in range(len(weights)))
    return ret, math.sqrt(max(var, 0.0))

def optimize(series, target=None, iters=20000, seed=None):
    """Random-search long-only optimizer. If target return given, minimize variance
    subject to E[r] >= target; else maximize Sharpe (rf=0)."""
    rnd = random.Random(seed); cov, mus = cov_matrix(series); n = len(series)
    best_w = None; best_score = None
    for _ in range(iters):
        raw = [rnd.random() for _ in range(n)]; s = sum(raw)
        w = [x/s for x in raw]
        ret, vol = port_stats(w, mus, cov)
        if target is not None:
            if ret < target:
                continue
            score = -vol
        else:
            score = ret / vol if vol > 0 else -1e9
        if best_score is None or score > best_score:
            best_score = score; best_w = w
    if best_w is None:
        # target unreachable by any long-only mix: fall back to max-return asset
        best_w = [0.0]*n; best_w[mus.index(max(mus))] = 1.0
    ret, vol = port_stats(best_w, mus, cov)
    return {"weights": best_w, "return": ret, "vol": vol,
            "sharpe": ret/vol if vol else 0.0}

def efficient_frontier(series, points=10, seed=None):
    cov, mus = cov_matrix(series)
    lo, hi = min(mus), max(mus)
    out = []
    for k in range(points):
        t = lo + (hi-lo)*k/(points-1)
        out.append(optimize(series, target=t, iters=5000, seed=seed))
    return out
