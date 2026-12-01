"""
Movie recommendations from the fitted models: the demo for the presentation.

Fits ALS (Method 2, k = 5, λ = 10, the best setting on u1.test) and the bias
baseline (Method 1, λ_b = 1) on u1.base, then for two users prints
  - a few movies they rated 5 stars (their taste),
  - their top-N unseen movies by ALS, with the actual rating when that movie is
    in u1.test (the model never saw it),
  - their top-N unseen movies by the bias baseline.
The bias baseline predicts µ + b_u + c_i, so for every user the order of the
movies is the order of c_i alone: it recommends nearly the same list to everyone.
ALS ranks by u_uᵀv_i, which is different for every user. The script also counts
how many different movies appear across all 943 users' top-N lists.

Only movies with at least MIN_RATINGS training ratings are recommended, so that
a movie seen by one or two people cannot top the list.

Run from the repository root:
    python src/recommend.py                 # picks two users with contrasting taste
    python src/recommend.py --users 1 42    # or choose the users

Owner: Muhammad Saad Malik (ALS)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from methods import my_centre, my_als, my_fit_biases, my_predict, my_predict_biases

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
DATA_DIR = ROOT / "data" / "ml-100k"

K, LAM, LAM_B = 5, 10.0, 1.0   # best ALS setting and best bias setting on u1.test
TOP_N = 5
MIN_RATINGS = 20
SEED = 0


def read_split(name):
    return pd.read_csv(DATA_DIR / name, sep="\t", names=["user", "movie", "rating", "timestamp"])


def to_matrix(df, m, n):
    R = np.zeros((m, n))
    mask = np.zeros((m, n), dtype=bool)
    R[df["user"] - 1, df["movie"] - 1] = df["rating"]
    mask[df["user"] - 1, df["movie"] - 1] = True
    return R, mask


def top_unseen(scores, seen, eligible, n):
    """Indices of the n highest scores among movies the user has not rated in training."""
    s = np.where(~seen & eligible, scores, -np.inf)
    return np.argsort(-s)[:n]


# %% Data and models
train, test = read_split("u1.base"), read_split("u1.test")
titles = pd.read_csv(DATA_DIR / "u.item", sep="|", encoding="latin-1", header=None,
                     usecols=[0, 1], names=["movie", "title"]).set_index("movie")["title"]
both = pd.concat([train, test])
m, n = both["user"].max(), both["movie"].max()
R_tr, M_tr = to_matrix(train, m, n)
R_te, M_te = to_matrix(test, m, n)
eligible = M_tr.sum(axis=0) >= MIN_RATINGS

mu, R_c = my_centre(R_tr, M_tr)
U, V, _ = my_als(R_c, M_tr, K, LAM, iters=50, seed=SEED, tol=1e-5)
S_als = my_predict(U, V, mu)              # unclipped scores, used for ranking
mu_b, b, c, _ = my_fit_biases(R_tr, M_tr, LAM_B)
S_bias = my_predict_biases(mu_b, b, c)
P_als, P_bias = np.clip(S_als, 1, 5), np.clip(S_bias, 1, 5)   # predictions shown (Step 7)

# %% Choose the users
parser = argparse.ArgumentParser()
parser.add_argument("--users", type=int, nargs=2, help="two user ids (1–943)")
args = parser.parse_args()
if args.users:
    users = [u - 1 for u in args.users]
else:
    # Two active users whose taste vectors point in the most different directions
    active = np.where(M_tr.sum(axis=1) >= 100)[0]
    a = active[np.argmax(np.sum(U[active] ** 2, axis=1))]
    cos = U[active] @ U[a] / (np.sqrt(np.sum(U[active] ** 2, axis=1)) * np.sqrt(U[a] @ U[a]))
    users = [a, active[np.argmin(cos)]]


def name(i, width=46):
    t = titles.get(i + 1, f"movie {i + 1}")
    return t if len(t) <= width else t[: width - 1] + "…"


# %% Print the demo
print(f"Models fitted on u1.base: ALS k = {K}, λ = {LAM:g};  bias baseline λ_b = {LAM_B:g}")
print(f"Recommending only movies with at least {MIN_RATINGS} training ratings\n")
for u in users:
    fives = np.where(M_tr[u] & (R_tr[u] == 5))[0]
    fives = fives[np.argsort(-M_tr[:, fives].sum(axis=0))][:3]
    print(f"User {u + 1}  ({M_tr[u].sum()} training ratings).  Rated 5 stars, e.g.:")
    for i in fives:
        print(f"      {name(i)}")
    print(f"   ALS top {TOP_N} (predicted rating; actual rating if in u1.test):")
    for i in top_unseen(S_als[u], M_tr[u], eligible, TOP_N):
        actual = f"   actual {int(R_te[u, i])}" if M_te[u, i] else ""
        print(f"      {P_als[u, i]:.2f}  {name(i)}{actual}")
    print(f"   Bias baseline top {TOP_N}:")
    for i in top_unseen(S_bias[u], M_tr[u], eligible, TOP_N):
        print(f"      {P_bias[u, i]:.2f}  {name(i)}")
    print()

lists_als = {int(i) for u in range(m) for i in top_unseen(S_als[u], M_tr[u], eligible, TOP_N)}
lists_bias = {int(i) for u in range(m) for i in top_unseen(S_bias[u], M_tr[u], eligible, TOP_N)}
print(f"Different movies across all {m} users' top-{TOP_N} lists:  "
      f"ALS {len(lists_als)},  bias baseline {len(lists_bias)}")
