"""Static Cournot-Nash benchmark for the four effects (DE, TE, SP, GTE).

The same market as the simulator (P = a - b Q, a=100, b=1, c_i = 20 + U[-3,3], per-unit subsidy s=5 for treated firms),
but every firm plays the one-shot Nash equilibrium instead of learning. Effects are computed from the same worlds as in
`truths()` of src/cournot_sim.py: no policy, realized assignment, all treated, and one randomly chosen firm flipped.

Usage:
    python scripts/nash_benchmark.py                       # prints a table for N = 4, 6, 8, 12, 16 (fixed share, kappa = 0)
    python scripts/nash_benchmark.py --markets 200000 --seed 1
"""
import argparse
import numpy as np

A, B, S = 100.0, 1.0, 5.0


def nash_profits(c_eff):
    """Cournot-Nash profits for marginal costs c_eff, shape (M, N), with corner solutions (firms may stay out).

    With b = 1 the equilibrium price p solves p = (a + sum of the costs of active firms) / (k + 1), where the active
    firms are the k lowest-cost firms with c_i < p; an active firm produces q_i = p - c_i and earns q_i^2.
    """
    assert B == 1.0
    M, N = c_eff.shape
    cs = np.sort(c_eff, axis=1)
    k = np.arange(1, N + 1)[None, :]
    p_k = (A + np.cumsum(cs, axis=1)) / (k + 1)
    n_active = (cs < p_k).sum(axis=1)          # the condition holds for a prefix of the sorted costs
    p = p_k[np.arange(M), n_active - 1]
    q = np.maximum(p[:, None] - c_eff, 0.0)
    return q ** 2


def effects(M, N, m, rng):
    costs = 20.0 + rng.uniform(-3.0, 3.0, size=(M, N))
    # random assignment of exactly m treated firms per market (kappa = 0)
    order = np.argsort(rng.standard_normal((M, N)), axis=1)
    D = np.zeros((M, N))
    np.put_along_axis(D, order[:, :m], 1.0, axis=1)
    j = rng.integers(0, N, size=M)
    Dflip = D.copy()
    idx = np.arange(M)
    Dflip[idx, j] = 1.0 - Dflip[idx, j]
    Y0 = nash_profits(costs)
    Yobs = nash_profits(costs - S * D)
    Yall = nash_profits(costs - S)
    Yflip = nash_profits(costs - S * Dflip)
    de = ((Yobs[idx, j] - Yflip[idx, j]) * np.where(D[idx, j] == 1, 1.0, -1.0)).mean()
    te = np.mean([(Yobs[k][D[k] == 1] - Y0[k][D[k] == 1]).mean() for k in range(M)])
    sp = np.mean([(Yobs[k][D[k] == 0] - Y0[k][D[k] == 0]).mean() for k in range(M)])
    gte = (Yall - Y0).mean()
    return de, te, sp, gte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print(f"{'N':>3} {'DE':>8} {'TE':>8} {'SP':>8} {'GTE':>8} {'TE-SP':>8} {'(TE-SP-DE)/DE':>14}")
    for N in (4, 6, 8, 12, 16):
        de, te, sp, gte = effects(a.markets, N, N // 2, rng)
        print(f"{N:>3} {de:8.2f} {te:8.2f} {sp:8.2f} {gte:8.2f} {te - sp:8.2f} {(te - sp - de) / de:14.3f}")


if __name__ == "__main__":
    main()
