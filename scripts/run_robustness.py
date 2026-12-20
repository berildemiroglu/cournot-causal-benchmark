"""Post-hoc robustness runs (exploratory, not part of the pre-registered hypotheses H1--H5).

Three checks that use the same simulator, estimators and truths as scripts/run_pilot.py:

  --design bernoulli   each firm is treated independently with probability 1/2 (no selection, kappa = 0).
                       The number of treated firms then varies across markets (Binomial(N, 1/2)).
                       Prediction written down before the real run: with independent assignment a treated and
                       an untreated firm face the same distribution of treated rivals, so a comparison that
                       does not condition on the market (the naive contrast) should recover DE, with no gap.
                       Estimators with market fixed effects (within, DiD) compare firms inside the same market,
                       where a treated firm still has one treated rival less than an untreated one, so we expect
                       them to keep the 1/(N-1) gap and to recover TE-SP. For DML and the forest we have no firm
                       prediction. The exposure-aware estimators can identify GTE in this design.
  --subsidy S          per-unit subsidy (main run: 5).
  --alpha A            learning rate (main run: 0.05).

Examples (N_JOBS=4 on a laptop; never run two of these at the same time):
    python scripts/run_robustness.py --tag bernoulli --design bernoulli --reps 30 --markets 300 --Ns 4,6,8
    python scripts/run_robustness.py --tag s25 --design fixed --subsidy 2.5 --reps 20 --markets 300 --Ns 4,6,8
    python scripts/run_robustness.py --tag s10 --design fixed --subsidy 10 --reps 20 --markets 300 --Ns 4,6,8
    python scripts/run_robustness.py --tag a03 --design fixed --alpha 0.03 --reps 20 --markets 300 --Ns 4,6,8

Output: results/robust_<tag>_raw.csv (resumable; one row per cell, replication, estimator, quantity).
"""
import os, sys, csv, time, zlib, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from cournot_sim import simulate_worlds, truths
from estimators import make_data, run_all
from run_pilot import LEARNER, FIELDS, done_keys

EXTRA = ["subsidy", "alpha"]


def n_treat_for(design, N, M, rng):
    if design == "fixed":
        return N // 2
    if design == "bernoulli":
        return rng.binomial(N, 0.5, size=M)        # with kappa = 0 the treated set is uniform given the count
    raise ValueError(design)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--design", choices=["fixed", "bernoulli"], default="fixed")
    ap.add_argument("--subsidy", type=float, default=5.0)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--markets", type=int, default=300)
    ap.add_argument("--Ns", default="4,6,8")
    ap.add_argument("--seed-offset", type=int, default=11000000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    out = a.out or f"results/robust_{a.tag}_raw.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = done_keys(out)
    new = not os.path.exists(out)
    t0 = time.time()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS + EXTRA)
        if new:
            w.writeheader()
        for N in [int(x) for x in a.Ns.split(",")]:
            cid = f"N{N}_{a.design}_k0.0_{a.tag}_policy"
            for rep in range(a.reps):
                if (cid, rep) in done:
                    continue
                seed = (zlib.crc32(cid.encode()) + 1000003 * rep + a.seed_offset) % (2 ** 31 - 1)
                rng = np.random.default_rng(seed)
                nt = n_treat_for(a.design, N, a.markets, rng)
                sim = simulate_worlds(a.markets, N, 0.0, nt, a.alpha, seed=seed, s=a.subsidy,
                                      hetero=True, placebo=False, **LEARNER)
                tr = truths(sim)
                nash = (80.0 ** 2) / (N + 1) ** 2
                diag = dict(conv=sim['conv0'].mean(), profit_vs_nash=sim['Y0'].mean() / nash,
                            profit_sd=sim['Y0'].mean(axis=1).std() / nash)
                res = run_all(make_data(sim), seed=seed)
                for est, qs in res.items():
                    if 'error' in qs:
                        qs = {'ERROR': (np.nan, np.nan)}
                    for q, (e, s) in qs.items():
                        w.writerow(dict(cell=cid, N=N, design=a.design, kappa=0.0, speed=a.tag, placebo=0, rep=rep,
                                        M=a.markets, estimator=est, quantity=q, est=e, se=s,
                                        true_DE=tr['DE'][0], true_TE=tr['TE'][0], true_SP=tr['SP'][0],
                                        true_GTE=tr['GTE'][0], subsidy=a.subsidy, alpha=a.alpha, **diag))
                f.flush()
                print(f"[{time.time()-t0:6.0f}s] {cid} rep {rep+1}/{a.reps}", flush=True)


if __name__ == "__main__":
    main()
