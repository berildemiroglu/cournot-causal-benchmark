"""Compare two runs of the main design (e.g. the main run and an independent replication with new seeds).

Usage:
    python scripts/compare_replication.py results/main_raw.csv results/replication_raw.csv

For every policy cell x estimator x quantity it reports the mean relative bias (mean estimate minus truth, divided by
the truth) in both runs, and the difference. The truth is the mean of the paired-world truth over repetitions of that run,
and the target is the one used in the paper: DE for tau_D, GTE for GTE and gamma_G.
Summary lines: how many pairs differ by more than 0.10 (the SESOI of the protocol) and whether the sign agrees.
"""
import sys
import numpy as np
import pandas as pd

TARGET = {"tau_D": "true_DE", "GTE": "true_GTE", "gamma_G": "true_GTE"}


def rel_bias(path):
    df = pd.read_csv(path)
    df = df[df.est.notna() & (df.quantity != "ERROR") & (df.placebo == 0)]
    rows = []
    for (cell, est, q), d in df.groupby(["cell", "estimator", "quantity"]):
        if q not in TARGET:
            continue
        tv = d.drop_duplicates("rep")[TARGET[q]].mean()
        rows.append(dict(cell=cell, estimator=est, quantity=q, n=len(d),
                         rel_bias=(d.est.mean() - tv) / tv if tv else np.nan))
    return pd.DataFrame(rows)


def main():
    a, b = rel_bias(sys.argv[1]), rel_bias(sys.argv[2])
    m = a.merge(b, on=["cell", "estimator", "quantity"], suffixes=("_A", "_B"))
    m["diff"] = m.rel_bias_B - m.rel_bias_A
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print(m.round(3).to_string(index=False))
    print(f"\npairs compared: {len(m)}")
    print(f"mean |difference| in relative bias: {m['diff'].abs().mean():.3f}")
    print(f"max  |difference| in relative bias: {m['diff'].abs().max():.3f}")
    print(f"pairs with |difference| > 0.10: {(m['diff'].abs() > 0.10).sum()}")
    print(f"pairs with the same sign of bias: {(np.sign(m.rel_bias_A) == np.sign(m.rel_bias_B)).sum()} of {len(m)}")
    print(f"pairs with the same side of the 0.10 band: "
          f"{((m.rel_bias_A.abs() < 0.10) == (m.rel_bias_B.abs() < 0.10)).sum()} of {len(m)}")


if __name__ == "__main__":
    main()
