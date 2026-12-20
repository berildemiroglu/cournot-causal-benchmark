"""Summarize a robustness run next to the main run (fixed share, kappa = 0, slow learners, policy cells).

Usage:
    python scripts/summarize_robustness.py results/robust_bernoulli_raw.csv [results/main_raw.csv]

For each N it prints: number of replications, share of converged markets, the true effects, the gap
(TE-SP-DE)/DE in percent, and for each estimator the mean relative bias of the own-treatment coefficient
against DE and against TE-SP (percent, with the standard error over replications). For exposure-aware
estimators it also prints the relative bias of the GTE estimate against the global effect.
"""
import sys
import numpy as np
import pandas as pd

EST = ["naive", "within", "did", "dml", "cforest", "ols_exposure", "dml_exposure", "cforest_exposure"]


def per_rep(df):
    t = df[df.quantity == "tau_D"].copy()
    t["bDE"] = 100 * (t.est / t.true_DE - 1)
    t["bTS"] = 100 * (t.est / (t.true_TE - t.true_SP) - 1)
    g = df[(df.quantity == "GTE")].copy()
    g["bG"] = 100 * (g.est / g.true_GTE - 1)
    return t, g


def summarize(path, label, cellpat=None):
    df = pd.read_csv(path)
    if cellpat:
        df = df[df.cell.str.contains(cellpat)]
    t, g = per_rep(df)
    print(f"\n=== {label}: {path} ===")
    for N in sorted(df.N.unique()):
        d = df[df.N == N]
        truth = d.drop_duplicates("rep")
        reps = truth.rep.nunique()
        de, te, sp, gte = truth.true_DE.mean(), truth.true_TE.mean(), truth.true_SP.mean(), truth.true_GTE.mean()
        print(f"\nN={N}  reps={reps}  converged={truth.conv.mean():.2f}  DE={de:.1f} TE={te:.1f} SP={sp:.1f} GTE={gte:.1f}"
              f"  gap (TE-SP-DE)/DE = {100*(te-sp-de)/de:.1f}%")
        print(f"  {'estimator':18s} {'bias vs DE %':>14s} {'bias vs TE-SP %':>17s} {'bias GTE %':>12s}")
        for e in EST:
            a = t[(t.N == N) & (t.estimator == e)]
            if a.empty:
                continue
            f = lambda x: f"{x.mean():6.1f} ({x.std(ddof=1)/np.sqrt(len(x)):.1f})" if len(x) > 1 else f"{x.mean():6.1f}"
            b = g[(g.N == N) & (g.estimator == e)].dropna(subset=["est"])
            gtxt = f(b.bG) if len(b) else "      -"
            print(f"  {e:18s} {f(a.bDE):>14s} {f(a.bTS):>17s} {gtxt:>12s}")


if __name__ == "__main__":
    summarize(sys.argv[1], "robustness run")
    if len(sys.argv) > 2:
        summarize(sys.argv[2], "main run, same cells (fixed share, kappa 0, slow, policy)", cellpat=r"_fixed_k0\.0_slow_policy")
