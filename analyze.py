"""Steps 2-4: audit the data, hide one rating per user in two different ways, and score four ways of recommending a movie.

    ./venv/bin/python analyze.py
        -> results/audit.csv  scores.csv  paired.csv  by_activity.csv  concentration.csv  most_recommended.csv  summary.csv

Every rating (1 to 5 stars) is treated as "this user watched this movie": the task is to predict which movie a user will rate next, not which they will like. One rating per user is hidden (6,040 test cases) in two ways:
"last item" hides the user's most recent rating (ties at the same second broken by the lower movie id), "random item" the rating with the smallest (user * 7919 + movie * 104729) mod 1000003 (ties by the lower movie id).
The recommenders see the other ratings only. Each ranks every movie the user has not rated in what it saw; a test case is a hit if the hidden movie is in the first 10 (hit rate, HR@10) and scores 1 / log2(rank + 1) if it is (NDCG@10).
Scores are rounded to 1e-9 (floor(score * 1e9 + 0.5)) before ranking, and ties go to the lower movie index, so the ranking does not depend on floating-point noise.
Recommenders: random (the exact expectation, no sampling); popularity (movies ordered by how many users rated them); item neighbours (cosine similarity of two movies' sets of raters, a movie scores the sum of its similarities to the movies the user
rated, using each movie's 50 most similar movies); PureSVD (the first 50 singular vectors of the user-by-movie matrix of ones and zeros). Nothing is tuned: 50 and 10 were fixed in advance.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.stats import binomtest

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
TOPN, NEIGHBOURS, RANK, SCALE = 10, 50, 50, 1e9
PROTOCOLS = [("last item", "last"), ("random item", "random")]
MODELS = ["popularity", "item neighbours", "PureSVD"]


def wilson(k, n, z=1.959963984540054):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h


def quantize(S):
    return np.floor(S * SCALE + 0.5)


def popularity_scores(X):
    return np.tile(np.asarray(X.sum(axis=0)).ravel(), (X.shape[0], 1))


def neighbour_scores(X):
    C = (X.T @ X).toarray(); d = np.diag(C).copy(); den = np.sqrt(np.outer(d, d)); sim = np.divide(C, den, out=np.zeros_like(C), where=den > 0); np.fill_diagonal(sim, 0.0); ni = sim.shape[0]; rows, cols, vals = [], [], []
    for i in range(ni):
        order = np.lexsort((np.arange(ni), -sim[i]))[:NEIGHBOURS]; rows += [i] * len(order); cols += order.tolist(); vals += sim[i, order].tolist()
    return np.asarray((X @ sparse.csr_matrix((vals, (rows, cols)), shape=(ni, ni))).todense())


def svd_scores(X):
    _, _, Vt = svds(X.astype(float), k=RANK, v0=np.ones(min(X.shape))); return (X @ Vt.T) @ Vt


def main():
    R.mkdir(exist_ok=True)
    Rt = pd.read_csv(D / "ratings.dat", sep="::", engine="python", names=["u", "m", "r", "t"]); Mv = pd.read_csv(D / "movies.dat", sep="::", engine="python", names=["m", "title", "genres"], encoding="latin-1")
    users, movies = sorted(Rt["u"].unique()), sorted(Rt["m"].unique()); Rt["ui"] = Rt["u"].map({u: i for i, u in enumerate(users)}); Rt["mi"] = Rt["m"].map({m: i for i, m in enumerate(movies)}); nu, ni = len(users), len(movies)
    title = dict(zip(Mv["m"], Mv["title"])); per_user = Rt.groupby("ui").size(); per_movie = Rt.groupby("mi").size(); ts = pd.to_datetime(Rt["t"], unit="s")
    audit = [("ratings", len(Rt)), ("users", nu), ("movies listed", len(Mv)), ("movies rated", ni), ("listed movies nobody rated", len(Mv) - ni), ("duplicate user-movie pairs", int(Rt.duplicated(["u", "m"]).sum())),
             ("rating values", int(Rt["r"].nunique())), ("fewest ratings by a user", int(per_user.min())), ("median ratings by a user", float(per_user.median())), ("most ratings by a user", int(per_user.max())),
             ("median ratings of a movie", float(per_movie.median())), ("most ratings of a movie", int(per_movie.max())), ("movies with fewer than 5 ratings", int((per_movie < 5).sum())), ("share of the user-movie matrix that is filled", len(Rt) / (nu * ni)),
             ("first rating", int(ts.min().strftime("%Y%m%d"))), ("last rating", int(ts.max().strftime("%Y%m%d"))), ("ratings made in 2000", int((ts.dt.year == 2000).sum())),
             ("users whose last second holds more than one rating", int(Rt.groupby("ui").apply(lambda g: (g["t"] == g["t"].max()).sum() > 1, include_groups=False).sum())), ("movie titles with a character outside ASCII", int(Mv["title"].map(lambda s: not s.isascii()).sum()))]
    scores, paired, byact, conc, most, hits = [], [], [], [], [], {}
    for pname, proto in PROTOCOLS:
        if proto == "last":
            ordered = Rt.sort_values(["ui", "t", "mi"]); test = ordered.groupby("ui").tail(1)
        else:
            Rt["h"] = (Rt["u"] * 7919 + Rt["m"] * 104729) % 1000003; test = Rt.sort_values(["ui", "h", "mi"]).groupby("ui").head(1)
        train = Rt.drop(test.index); X = sparse.csr_matrix((np.ones(len(train)), (train["ui"], train["mi"])), shape=(nu, ni)); tu, ti = test["ui"].to_numpy(), test["mi"].to_numpy(); pop = np.asarray(X.sum(axis=0)).ravel(); ntrain = np.asarray(X.sum(axis=1)).ravel()
        mask = np.zeros((nu, ni), bool); mask[X.nonzero()] = True; cand = ni - ntrain; idx = np.arange(ni)[None, :]
        audit += [(f"{pname}: training ratings", len(train)), (f"{pname}: test cases", len(test)), (f"{pname}: candidate movies per user, fewest", int(cand.min())), (f"{pname}: candidate movies per user, most", int(cand.max()))]
        # random: the exact expectation
        scores.append({"protocol": pname, "model": "random", "users": nu, "hr10": float(np.mean(np.minimum(1.0, TOPN / cand))), "hr10_low": np.nan, "hr10_high": np.nan, "ndcg10": float(np.mean(sum(1 / np.log2(r + 1) for r in range(1, TOPN + 1)) / cand)), "coverage10": np.nan, "mean_popularity_of_recommendations": np.nan})
        for model, fn in zip(MODELS, (popularity_scores, neighbour_scores, svd_scores)):
            Q = quantize(fn(X)); Q[mask] = -np.inf; target = Q[tu, ti]
            greater = (Q[tu] > target[:, None]).sum(axis=1); tie = ((Q[tu] == target[:, None]) & (idx < ti[:, None])).sum(axis=1); rank = 1 + greater + tie
            top = np.argsort(-Q, axis=1, kind="stable")[:, :TOPN]; hit = rank <= TOPN; hits[(proto, model)] = hit; lo, hi = wilson(int(hit.sum()), nu)
            scores.append({"protocol": pname, "model": model, "users": nu, "hr10": float(hit.mean()), "hr10_low": lo, "hr10_high": hi, "ndcg10": float(np.where(hit, 1 / np.log2(rank + 1), 0.0).mean()), "coverage10": len(np.unique(top)) / ni, "mean_popularity_of_recommendations": float(pop[top].mean())})
            if proto == "last":
                edges = np.quantile(ntrain, [0.2, 0.4, 0.6, 0.8]); band = np.searchsorted(edges, ntrain, side="left") + 1
                for b in range(1, 6):
                    mk = band == b; byact.append({"model": model, "fifth": b, "users": int(mk.sum()), "ratings_min": int(ntrain[mk].min()), "ratings_max": int(ntrain[mk].max()), "hr10": float(hit[mk].mean())})
                counts = np.bincount(top.ravel(), minlength=ni); order = np.lexsort((np.arange(ni), -counts))
                for k in (1, 5, 10, 50, 100, 500):
                    conc.append({"model": model, "top_k_movies": k, "share_of_recommendations": float(counts[order[:k]].sum() / counts.sum())})
                for r_, j in enumerate(order[:10], 1):
                    most.append({"model": model, "rank": r_, "movie_id": movies[j], "title": title[movies[j]], "users_recommended_to": int(counts[j]), "share_of_users": float(counts[j] / nu)})
        for a, b in (("item neighbours", "popularity"), ("PureSVD", "popularity"), ("PureSVD", "item neighbours")):
            ha, hb = hits[(proto, a)], hits[(proto, b)]; oa, ob = int((ha & ~hb).sum()), int((hb & ~ha).sum())
            paired.append({"protocol": pname, "model_a": a, "model_b": b, "only_a_hits": oa, "only_b_hits": ob, "p_value": float(binomtest(min(oa, ob), oa + ob, 0.5).pvalue) if oa + ob else 1.0})
    pd.DataFrame(audit, columns=["check", "value"]).to_csv(R / "audit.csv", index=False)
    sc = pd.DataFrame(scores); sc.to_csv(R / "scores.csv", index=False); pd.DataFrame(paired).to_csv(R / "paired.csv", index=False); pd.DataFrame(byact).to_csv(R / "by_activity.csv", index=False); pd.DataFrame(conc).to_csv(R / "concentration.csv", index=False); pd.DataFrame(most).to_csv(R / "most_recommended.csv", index=False)
    g = lambda p, m, c: float(sc[(sc["protocol"] == p) & (sc["model"] == m)][c].iloc[0])
    sm = {"users": nu, "movies": ni, "svd_over_popularity_last": g("last item", "PureSVD", "hr10") / g("last item", "popularity", "hr10"), "svd_over_popularity_random": g("random item", "PureSVD", "hr10") / g("random item", "popularity", "hr10"),
          "svd_random_over_last": g("random item", "PureSVD", "hr10") / g("last item", "PureSVD", "hr10"), "popularity_random_over_last": g("random item", "popularity", "hr10") / g("last item", "popularity", "hr10")}
    pd.DataFrame(list(sm.items()), columns=["key", "value"]).to_csv(R / "summary.csv", index=False)
    for f in ("audit", "scores", "paired", "by_activity", "concentration", "most_recommended", "summary"):
        print("==", f); print(pd.read_csv(R / f"{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
