from .optimizer import optimize, efficient_frontier
# synthetic daily returns for 3 assets
import random
def synth(n, mu, sigma, seed):
    r = random.Random(seed); return [r.gauss(mu, sigma) for _ in range(n)]
def main():
    series = [synth(250, 0.0008, 0.012, 1),
              synth(250, 0.0005, 0.008, 2),
              synth(250, 0.0011, 0.020, 3)]
    best = optimize(series, seed=42)
    print("Max-Sharpe weights:", [round(w,3) for w in best["weights"]])
    print(f"  E[r]/day={best['return']:.5f}  vol={best['vol']:.5f}  Sharpe={best['sharpe']:.3f}")
    print("Efficient frontier (vol, ret):")
    for p in efficient_frontier(series, points=5, seed=42):
        print(f"  vol={p['vol']:.5f}  ret={p['return']:.5f}")
if __name__ == "__main__":
    main()
