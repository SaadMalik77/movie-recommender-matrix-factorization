"""
Final-report experiments on MovieLens 100K: tuning on a validation split, then
one score on the test split.

  1. Data. u1.base is split once at random (seed 0) into a fitting set (90%) and a
     validation set (10%). u1.test is touched only in step 4.
  2. Baselines on validation: global mean, item mean, user-based k-NN (K and the
     shrinkage β tuned), bias baseline µ + b_u + c_i (λ_b tuned).
  3. Matrix factorization on validation, over a grid of k × λ:
       ALS, factors only:  r̂ = µ + u_uᵀv_i          (Method 2)
       ALS with biases:    r̂ = µ + b_u + c_i + u_uᵀv_i (Method 2b, λ_b = λ)
     with the training and validation RMSE of every cell.
  4. Every chosen setting is refit on all of u1.base and scored once on u1.test:
     test RMSE with a 95% interval, and a paired 95% interval (plus a p-value) for
     the difference in MSE between the chosen ALS-with-biases model and each other
     model on the same 20,000 test ratings.
  5. Convergence of the chosen model (J after every half-step), the decomposition
     of the RMSE improvement into biases and latent factors, and the popularity of
     the movies it recommends.

Run from the repository root:   python src/run_final.py [--jobs 2]
Writes results/final_results.json, results/convergence.csv and results/grid.csv.

Owners: Muhammad Saad Malik (ALS), Jagadeesh Aravind Kalyan Shetti (evaluation),
        Emmanuel Adjei Danso (baselines and intervals)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from methods import (my_centre, my_als, my_predict, my_fit_biases, my_predict_biases,
                     my_als_biased, my_predict_biased, my_normal_equations, my_gauss_solve,
                     my_user_similarity, my_knn_predict, my_fill, my_rmse_ci, my_mse_diff_ci)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ml-100k"
OUT_DIR = ROOT / "results"

SEED = 0
VAL_FRAC = 0.10
KS = [2, 5, 10, 20]
LAMS = [0.01, 0.1, 1, 5, 10, 20, 50]
LAMS_B = [0.1, 1, 5, 10, 25]
KNN_K = [10, 20, 40, 80]
KNN_BETA = [0, 10, 50]
MAX_SWEEPS, TOL = 50, 1e-5
CLIP = (1, 5)


def read_split(name):
    return pd.read_csv(DATA_DIR / name, sep="\t", names=["user", "movie", "rating", "timestamp"])


def to_matrix(df, m, n):
    R = np.zeros((m, n))
    mask = np.zeros((m, n), dtype=bool)
    R[df["user"].values - 1, df["movie"].values - 1] = df["rating"].values
    mask[df["user"].values - 1, df["movie"].values - 1] = True
    return R, mask


def rmse(P, R, mask):
    return float(np.sqrt(np.mean((P - R)[mask] ** 2)))


# Worker for one grid cell (module level, so that it also runs under "spawn").
_D = {}


def _init(R_fit, M_fit, R_val, M_val):
    _D.update(R_fit=R_fit, M_fit=M_fit, R_val=R_val, M_val=M_val)


def _fit_cell(task):
    model, k, lam = task
    R_fit, M_fit, R_val, M_val = _D["R_fit"], _D["M_fit"], _D["R_val"], _D["M_val"]
    t0 = time.time()
    if model == "als":
        mu, R_c = my_centre(R_fit, M_fit)
        U, V, J = my_als(R_c, M_fit, k, lam, iters=MAX_SWEEPS, seed=SEED, tol=TOL)
        P = my_predict(U, V, mu, clip=CLIP)
    else:
        mu, U, V, b, c, J = my_als_biased(R_fit, M_fit, k, lam, iters=MAX_SWEEPS, seed=SEED, tol=TOL)
        P = my_predict_biased(mu, U, V, b, c, clip=CLIP)
    return dict(model=model, k=k, lam=lam, sweeps=(len(J) - 1) // 2,
                train=rmse(P, R_fit, M_fit), val=rmse(P, R_val, M_val),
                increases=int(np.sum(np.diff(J) > 1e-9 * J[:-1])), seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    OUT_DIR.mkdir(exist_ok=True)
    res = {}

    # %% 1. Data and split
    base, test = read_split("u1.base"), read_split("u1.test")
    m, n = int(max(base.user.max(), test.user.max())), int(max(base.movie.max(), test.movie.max()))
    idx = np.random.default_rng(SEED).permutation(len(base))
    n_val = int(round(VAL_FRAC * len(base)))
    val_df, fit_df = base.iloc[idx[:n_val]], base.iloc[idx[n_val:]]
    R_fit, M_fit = to_matrix(fit_df, m, n)
    R_val, M_val = to_matrix(val_df, m, n)
    R_tr, M_tr = to_matrix(base, m, n)
    R_te, M_te = to_matrix(test, m, n)
    fit_u, fit_i = M_fit.sum(axis=1), M_fit.sum(axis=0)
    res["data"] = dict(fit=int(M_fit.sum()), val=int(M_val.sum()), train=int(M_tr.sum()), test=int(M_te.sum()),
                       fit_users_below_k={k: int((fit_u < k).sum()) for k in KS},
                       fit_movies_without_ratings=int((fit_i == 0).sum()),
                       fit_min_user=int(fit_u.min()))
    print("1. Data:", res["data"])

    # %% 2. Baselines on validation
    mu_fit = R_fit[M_fit].mean()
    val_global = rmse(np.full((m, n), mu_fit), R_val, M_val)
    val_item = rmse(my_fill(R_fit, M_fit, how="movie"), R_val, M_val)
    vu, vi = np.nonzero(M_val)
    knn_grid = []
    for beta in KNN_BETA:
        mu_u, C, S = my_user_similarity(R_fit, M_fit, beta)
        for K in KNN_K:
            p = my_knn_predict(vu, vi, mu_u, C, M_fit, S, K, clip=CLIP)
            knn_grid.append(dict(K=K, beta=beta, val=float(np.sqrt(np.mean((p - R_val[vu, vi]) ** 2)))))
    knn_best = min(knn_grid, key=lambda r: r["val"])
    bias_grid = []
    for lb in LAMS_B:
        mu_b, b, c, _ = my_fit_biases(R_fit, M_fit, lb)
        P = my_predict_biases(mu_b, b, c, clip=CLIP)
        bias_grid.append(dict(lam_b=lb, train=rmse(P, R_fit, M_fit), val=rmse(P, R_val, M_val)))
    bias_best = min(bias_grid, key=lambda r: r["val"])
    res["validation_baselines"] = dict(global_mean=val_global, item_mean=val_item, knn_grid=knn_grid,
                                       knn_best=knn_best, bias_grid=bias_grid, bias_best=bias_best)
    print(f"2. Validation: global {val_global:.4f}, item {val_item:.4f}, "
          f"k-NN best {knn_best}, bias best {bias_best}")

    # %% 3. Matrix-factorization grid on validation
    tasks = [(model, k, lam) for model in ("als_biased", "als") for lam in LAMS for k in KS]
    t0 = time.time()
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(R_fit, M_fit, R_val, M_val)) as ex:
            grid = list(ex.map(_fit_cell, tasks))
    else:
        _init(R_fit, M_fit, R_val, M_val)
        grid = [_fit_cell(t) for t in tasks]
    pd.DataFrame(grid).to_csv(OUT_DIR / "grid.csv", index=False)
    best = {model: min((g for g in grid if g["model"] == model), key=lambda g: g["val"])
            for model in ("als", "als_biased")}
    res["grid"] = grid
    res["grid_best"] = best
    print(f"3. Grid ({time.time() - t0:.0f} s): best {best}")
    print(f"   increases of J over all {len(grid)} runs: {sum(g['increases'] for g in grid)}")

    # %% 4. Refit on all of u1.base, score once on u1.test
    preds = {}
    preds["Global mean"] = np.full((m, n), R_tr[M_tr].mean())
    preds["Item mean"] = my_fill(R_tr, M_tr, how="movie")
    mu_u, C, S = my_user_similarity(R_tr, M_tr, knn_best["beta"])
    tu, ti = np.nonzero(M_te)
    P_knn = np.zeros((m, n))
    P_knn[tu, ti] = my_knn_predict(tu, ti, mu_u, C, M_tr, S, knn_best["K"], clip=CLIP)
    preds["User-based k-NN"] = P_knn
    mu_b, b0, c0, _ = my_fit_biases(R_tr, M_tr, bias_best["lam_b"])
    preds["Bias baseline"] = my_predict_biases(mu_b, b0, c0, clip=CLIP)
    ga = best["als"]
    mu_a, R_c = my_centre(R_tr, M_tr)
    Ua, Va, Ja = my_als(R_c, M_tr, ga["k"], ga["lam"], iters=MAX_SWEEPS, seed=SEED, tol=TOL)
    preds["ALS, factors only"] = my_predict(Ua, Va, mu_a, clip=CLIP)
    gb = best["als_biased"]
    mu_f, U, V, b, c, J = my_als_biased(R_tr, M_tr, gb["k"], gb["lam"], iters=MAX_SWEEPS, seed=SEED, tol=TOL)
    final_name = "ALS with biases"
    preds[final_name] = my_predict_biased(mu_f, U, V, b, c, clip=CLIP)

    test_rows = []
    P_final = preds[final_name]
    for name, P in preds.items():
        r, lo, hi = my_rmse_ci(P, R_te, M_te)
        # Training RMSE only where P holds real predictions on the training cells
        # (k-NN predicts test cells only; my_fill copies the known ratings).
        has_train = name not in ("User-based k-NN", "Item mean")
        row = dict(model=name, test=r, ci=[lo, hi], train=rmse(P, R_tr, M_tr) if has_train else None)
        if name != final_name:
            d, dlo, dhi = my_mse_diff_ci(P_final, P, R_te, M_te)
            e = (P_final - R_te)[M_te] ** 2 - (P - R_te)[M_te] ** 2
            z = e.mean() / (e.std(ddof=1) / np.sqrt(e.size))
            _, dlo99, dhi99 = my_mse_diff_ci(P_final, P, R_te, M_te, z=2.576)
            row.update(diff=d, diff_ci=[dlo, dhi], diff_ci99=[dlo99, dhi99], z=float(z),
                       p=float(2 * stats.norm.sf(abs(z))))
        test_rows.append(row)
        print(f"   {name:<20} test {r:.4f} [{lo:.4f}, {hi:.4f}]" +
              (f"  diff {row['diff']:+.4f} [{row['diff_ci'][0]:+.4f}, {row['diff_ci'][1]:+.4f}] p={row['p']:.1e}"
               if 'diff' in row else ""))
    res["test"] = test_rows

    # %% 5a. Convergence of the chosen model, and a library check of one update
    pd.DataFrame({"half_step": np.arange(len(J)), "sweep": np.arange(len(J)) / 2, "J": J}).to_csv(
        OUT_DIR / "convergence.csv", index=False)
    F = np.hstack([V, np.ones((n, 1))])
    I0 = M_tr[0]
    G, h = my_normal_equations(F[I0], R_tr[0, I0] - mu_f - c[I0], np.r_[np.full(gb["k"], gb["lam"]), gb["lam"]])
    res["final_model"] = dict(k=gb["k"], lam=gb["lam"], sweeps=(len(J) - 1) // 2, J_start=float(J[0]),
                              J_end=float(J[-1]), increases=int(np.sum(np.diff(J) > 1e-9 * J[:-1])),
                              library_diff=float(np.abs(my_gauss_solve(G, h) - np.linalg.solve(G, h)).max()),
                              als_factors_only=dict(k=ga["k"], lam=ga["lam"], sweeps=(len(Ja) - 1) // 2))
    print("5a. Final model:", res["final_model"])

    # %% 5b. Biases versus latent factors (test MSE and RMSE)
    t = {r["model"]: r["test"] for r in test_rows}
    g, bb, ff, fo = t["Global mean"], t["Bias baseline"], t[final_name], t["ALS, factors only"]
    res["decomposition"] = dict(
        rmse_total=g - ff, rmse_biases=g - bb, rmse_factors=bb - ff,
        share_biases_rmse=(g - bb) / (g - ff),
        share_biases_mse=(g ** 2 - bb ** 2) / (g ** 2 - ff ** 2),
        factors_only_reduction=g - fo)
    print("5b. Decomposition:", res["decomposition"])

    # %% 5c. Popularity of what the chosen model recommends (top 10 unseen movies)
    # "Popular" = every movie with at least as many training ratings as the 100th most-rated
    # one. Ties at that cut-off are all in, so the set does not depend on how a sort breaks
    # ties (which differs between machines).
    pop = M_tr.sum(axis=0)
    cut = int(np.sort(pop)[::-1][99])
    popular = pop >= cut
    def top10_stats(S):
        S = np.where(M_tr | (pop == 0)[None, :], -np.inf, S)
        top = np.argsort(-S, axis=1, kind="stable")[:, :10]
        return dict(coverage=int(len(np.unique(top))), share_popular=float(popular[top].mean()),
                    median_popularity=float(np.median(pop[top])))
    res["recommendations"] = dict(
        popular_cut=cut, n_popular=int(popular.sum()),
        catalog=int((pop > 0).sum()), median_popularity_catalog=float(np.median(pop[pop > 0])),
        final=top10_stats(my_predict_biased(mu_f, U, V, b, c)),
        bias=top10_stats(my_predict_biases(mu_b, b0, c0)),
        factors_only=top10_stats(my_predict(Ua, Va, mu_a)))
    print("5c. Recommendations:", res["recommendations"])

    json.dump(res, open(OUT_DIR / "final_results.json", "w"), indent=1, default=float)
    print("saved results/")


if __name__ == "__main__":
    main()
