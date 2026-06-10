# Portfolio Optimizer

Markowitz mean-variance portfolio optimization in pure Python. Estimates the covariance matrix from asset return series, then finds the long-only maximum-Sharpe portfolio and traces the efficient frontier (minimum variance subject to a target return). Demonstrates that diversification lowers portfolio volatility.

## Run

```bash
python3 -m src.main   # demo
python3 -m pytest -q  # tests
```

## Status

Scaffold with a working core implementation and smoke tests. Stdlib-only so it runs anywhere; extend as desired.
