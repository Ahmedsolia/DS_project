"""Metaheuristic hyper-parameter search for the RBF network and LVQ (Phase 2).

Uses the 80% training split only: 64k rows fit the encoder, 16k of them fit each
candidate network and the remaining 16k training rows score it. The test split is
never touched. Writes results/search_log.csv.
"""
import os
import sys
import time

if __name__ == "__main__":      # only as a script: importing this module must not change the caller's threads
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ.setdefault(v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

import phase2_lib as L

POP, GENS, SEEDS, N_FIT = 10, 8, 8, 16_000
OUT = os.path.join("results", "search_log.csv")


def search_data():
    df, _ = L.load_data()
    m, tr, _ = L.phase1_split(df)
    X, y = m[L.FEATURES].astype(float), m["Sales_Class"].values
    fit, val = train_test_split(tr, test_size=0.2, stratify=y[tr], random_state=L.RS)
    Af, Av = L.prepare(X.iloc[fit], y[fit], X.iloc[val], "encoded")
    rel = L.relevance(Af, y[fit])
    i = np.random.RandomState(L.RS).choice(len(fit), N_FIT, replace=False)
    return Af[i], y[fit][i], Av, y[val], rel


def main():
    data, t = search_data(), time.time()
    jobs = [(m, a, s) for s in range(SEEDS) for a in L.ALGOS for m in L.SPACES]
    logs = []
    runs = Parallel(n_jobs=4, return_as="generator_unordered")(
        delayed(L.run_search)(m, a, s, data, POP, GENS) for m, a, s in jobs)
    for k, r in enumerate(runs, 1):
        logs.append(r)
        if k % 8 == 0:
            print(f"{k}/{len(jobs)} runs, {(time.time() - t) / 60:.1f} min", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = pd.concat(logs).sort_values(["model", "algo", "seed", "eval"])
    out.to_csv(OUT, index=False)
    best = out.groupby(["model", "algo", "seed"])["fitness"].max()
    print(best.groupby(["model", "algo"]).agg(["mean", "std", "max"]).round(5))


if __name__ == "__main__":
    sys.exit(main())
