"""Step 5: the project's check. Recompute with different code, in plain Python straight from the downloaded files (string splitting, math, heapq and loops: no pandas, no scipy): the audit, both ways of hiding a rating, popularity, the item-neighbour
recommender (the co-occurrence counts of 195 million movie pairs, the cosine similarities, each movie's 50 nearest, the scores), the rank of the hidden movie among all the movies each user has not rated, hit rate, NDCG, coverage, the popularity of
what is recommended, Wilson intervals, the paired exact tests, the activity fifths, the concentration of recommendations and the most recommended movies. The one library step is PureSVD's factorisation: check.py hands the matrix it built by hand
to numpy (numpy.linalg.svd, not the ARPACK routine analyze.py used) and ranks from the scores by hand.

    ./venv/bin/python check.py
"""
import csv
import heapq
import math
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
D, R = HERE / "data", HERE / "results"
TOPN, NEIGHBOURS, RANK, SCALE = 10, 50, 50, 1e9
n_ok = 0


def same(label, got, want, rel=1e-9):
    global n_ok
    n_ok += 1
    want = float(want) if want not in ("", "nan") else float("nan")
    if math.isnan(want):
        assert math.isnan(got), f"{label}: recount {got} != results nan"
    else:
        assert abs(got - want) <= rel * max(1.0, abs(want)), f"{label}: recount {got} != results {want}"


def same_rel(label, got, want, rel=1e-6):
    global n_ok
    n_ok += 1
    want = float(want)
    assert math.isclose(got, want, rel_tol=rel, abs_tol=0.0), f"{label}: recount {got} != results {want}"


def eq(label, got, want):
    global n_ok
    n_ok += 1
    assert got == want, f"{label}: recount {got!r} != results {want!r}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def quantile(v, q):
    v = sorted(v); pos = (len(v) - 1) * q; lo = math.floor(pos); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def wilson(k, n, z=1.959963984540054):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h


def exact_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ratings = []
    for line in open(D / "ratings.dat", encoding="latin-1"):
        u, m, r, t = line.split("::"); ratings.append((int(u), int(m), int(r), int(t)))
    movies_listed = {}
    for line in open(D / "movies.dat", encoding="latin-1"):
        m, title, genres = line.rstrip("\n").split("::"); movies_listed[int(m)] = title
    users = sorted({r[0] for r in ratings}); movies = sorted({r[1] for r in ratings}); uidx = {u: i for i, u in enumerate(users)}; midx = {m: i for i, m in enumerate(movies)}; nu, ni = len(users), len(movies)
    rows = [(uidx[u], midx[m], r, t) for u, m, r, t in ratings]; per_user = Counter(r[0] for r in rows); per_movie = Counter(r[1] for r in rows)
    aud = {r["check"]: float(r["value"]) for r in table("audit")}
    def A(name, got):
        same(name, got, aud[name])
    def date_int(ts):
        return int(datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y%m%d"))
    A("ratings", len(rows)); A("users", nu); A("movies listed", len(movies_listed)); A("movies rated", ni); A("listed movies nobody rated", len(movies_listed) - ni); A("duplicate user-movie pairs", len(rows) - len({(r[0], r[1]) for r in rows}))
    A("rating values", len({r[2] for r in rows})); A("fewest ratings by a user", min(per_user.values())); A("median ratings by a user", quantile(list(per_user.values()), 0.5)); A("most ratings by a user", max(per_user.values()))
    A("median ratings of a movie", quantile(list(per_movie.values()), 0.5)); A("most ratings of a movie", max(per_movie.values())); A("movies with fewer than 5 ratings", sum(v < 5 for v in per_movie.values())); A("share of the user-movie matrix that is filled", len(rows) / (nu * ni))
    A("first rating", date_int(min(r[3] for r in rows))); A("last rating", date_int(max(r[3] for r in rows))); A("ratings made in 2000", sum(datetime.fromtimestamp(r[3], tz=timezone.utc).year == 2000 for r in rows))
    byu = {}
    for r in rows:
        byu.setdefault(r[0], []).append(r)
    A("users whose last second holds more than one rating", sum(sum(1 for r in v if r[3] == max(x[3] for x in v)) > 1 for v in byu.values())); A("movie titles with a character outside ASCII", sum(not t.isascii() for t in movies_listed.values()))
    # the full co-occurrence counts, once; each protocol removes one rating per user
    items_of = {u: sorted(r[1] for r in v) for u, v in byu.items()}; C = [[0] * ni for _ in range(ni)]
    for u, its in items_of.items():
        for a, i in enumerate(its):
            Ci = C[i]
            for j in its[a + 1:]:
                Ci[j] += 1
    cdiag = [per_movie[i] for i in range(ni)]
    import numpy as np
    sc_rows, paired, byact, conc, most, hits = {}, [], [], [], [], {}
    for pname, proto in (("last item", "last"), ("random item", "random")):
        test = {}
        for u, v in byu.items():
            test[u] = max(v, key=lambda r: (r[3], r[1])) if proto == "last" else min(v, key=lambda r: ((users[u] * 7919 + movies[r[1]] * 104729) % 1000003, r[1]))
        train = {u: [i for i in items_of[u] if i != test[u][1]] for u in byu}; tset = {u: set(train[u]) for u in byu}; pop = [0] * ni
        for u in train:
            for i in train[u]:
                pop[i] += 1
        A(f"{pname}: training ratings", sum(len(v) for v in train.values())); A(f"{pname}: test cases", len(test)); cand = [ni - len(train[u]) for u in range(nu)]; A(f"{pname}: candidate movies per user, fewest", min(cand)); A(f"{pname}: candidate movies per user, most", max(cand))
        # item neighbours: adjust the counts for the hidden ratings, then cosine and the 50 nearest
        Cp = [row[:] for row in C]; cp = cdiag[:]
        for u in range(nu):
            t = test[u][1]; cp[t] -= 1
            for i in items_of[u]:
                if i != t:
                    a, b = (i, t) if i < t else (t, i); Cp[a][b] -= 1
        nbrs = []
        for i in range(ni):
            sims = []
            for j in range(ni):
                if j == i:
                    continue
                c = Cp[i][j] if i < j else Cp[j][i]
                sims.append((-(c / math.sqrt(cp[i] * cp[j]) if c and cp[i] > 0 and cp[j] > 0 else 0.0), j))
            nbrs.append([(j, -s) for s, j in heapq.nsmallest(NEIGHBOURS, sims)])
        def pop_row(u):
            return [p * SCALE for p in pop]
        def knn_row(u):
            s = [0.0] * ni
            for i in sorted(train[u]):
                for j, v in nbrs[i]:
                    s[j] += v
            return [math.floor(x * SCALE + 0.5) for x in s]
        Xd = np.zeros((nu, ni))
        for u in range(nu):
            Xd[u, train[u]] = 1.0
        _, _, Vt = np.linalg.svd(Xd, full_matrices=False); Vk = Vt[:RANK]; Ssvd = np.floor(((Xd @ Vk.T) @ Vk) * SCALE + 0.5)
        def svd_row(u):
            return Ssvd[u].tolist()
        sc_rows[(proto, "random")] = {"hr10": sum(min(1.0, TOPN / c) for c in cand) / nu, "ndcg10": sum(sum(1 / math.log2(r + 1) for r in range(1, TOPN + 1)) / c for c in cand) / nu}
        for model, rowfn in (("popularity", pop_row), ("item neighbours", knn_row), ("PureSVD", svd_row)):
            hit, rk, top_counts, popsum, topall = [], [], Counter(), 0, 0
            for u in range(nu):
                Q = rowfn(u); ts = tset[u]; t = test[u][1]; qt = Q[t]; greater = tie = 0
                for j in range(ni):
                    if j in ts:
                        continue
                    q = Q[j]
                    if q > qt:
                        greater += 1
                    elif q == qt and j < t:
                        tie += 1
                top = heapq.nsmallest(TOPN, ((-Q[j], j) for j in range(ni) if j not in ts)); rank = 1 + greater + tie
                rk.append(rank); hit.append(rank <= TOPN)
                for _, j in top:
                    top_counts[j] += 1; popsum += pop[j]; topall += 1
            hits[(proto, model)] = hit; k = sum(hit); lo, hi = wilson(k, nu)
            sc_rows[(proto, model)] = {"hr10": k / nu, "hr10_low": lo, "hr10_high": hi, "ndcg10": sum(1 / math.log2(r + 1) for r in rk if r <= TOPN) / nu, "coverage10": len(top_counts) / ni, "mean_pop": popsum / topall}
            if proto == "last":
                ntr = [len(train[u]) for u in range(nu)]; edges = [quantile(ntr, q) for q in (0.2, 0.4, 0.6, 0.8)]
                for b in range(1, 6):
                    idx = [u for u in range(nu) if bisect_left(edges, ntr[u]) + 1 == b]; byact.append((model, b, len(idx), min(ntr[u] for u in idx), max(ntr[u] for u in idx), sum(hit[u] for u in idx) / len(idx)))
                order = sorted(range(ni), key=lambda j: (-top_counts[j], j)); total = sum(top_counts.values())
                for kk in (1, 5, 10, 50, 100, 500):
                    conc.append((model, kk, sum(top_counts[j] for j in order[:kk]) / total))
                for r_, j in enumerate(order[:10], 1):
                    most.append((model, r_, movies[j], movies_listed[movies[j]], top_counts[j], top_counts[j] / nu))
        for a, b in (("item neighbours", "popularity"), ("PureSVD", "popularity"), ("PureSVD", "item neighbours")):
            ha, hb = hits[(proto, a)], hits[(proto, b)]; oa, ob = sum(x and not y for x, y in zip(ha, hb)), sum(y and not x for x, y in zip(ha, hb)); paired.append((pname, a, b, oa, ob, exact_p(oa, ob)))
        print(f"  {pname} done", flush=True)
    for r in table("scores"):
        proto = "last" if r["protocol"] == "last item" else "random"; got = sc_rows[(proto, r["model"])]; same("users", nu, r["users"])
        for key, col in (("hr10", "hr10"), ("hr10_low", "hr10_low"), ("hr10_high", "hr10_high"), ("ndcg10", "ndcg10"), ("coverage10", "coverage10"), ("mean_pop", "mean_popularity_of_recommendations")):
            if key in got and r[col] != "":
                same(f"{r['protocol']} {r['model']} {key}", got[key], r[col], 1e-9)
    pr = table("paired"); exp = {(r["protocol"], r["model_a"], r["model_b"]): r for r in pr}
    for pn, a, b, oa, ob, p in paired:
        r = exp[(pn, a, b)]; same(f"{pn} {a} vs {b} only a", oa, r["only_a_hits"]); same("only b", ob, r["only_b_hits"]); same_rel("p", p, r["p_value"])
    for r, g in zip(table("by_activity"), byact):
        eq("activity model", r["model"], g[0]); eq("fifth", int(r["fifth"]), g[1]); same("activity users", g[2], r["users"]); same("ratings min", g[3], r["ratings_min"]); same("ratings max", g[4], r["ratings_max"]); same("activity hr10", g[5], r["hr10"], 1e-9)
    for r, g in zip(table("concentration"), conc):
        eq("conc model", r["model"], g[0]); eq("top k", int(r["top_k_movies"]), g[1]); same("share", g[2], r["share_of_recommendations"], 1e-9)
    for r, g in zip(table("most_recommended"), most):
        eq("most model", r["model"], g[0]); eq("rank", int(r["rank"]), g[1]); eq("movie id", int(r["movie_id"]), g[2]); eq("title", r["title"], g[3]); same("users recommended to", g[4], r["users_recommended_to"]); same("share of users", g[5], r["share_of_users"], 1e-9)
    sm = {r["key"]: float(r["value"]) for r in table("summary")}
    same("summary users", nu, sm["users"]); same("summary movies", ni, sm["movies"]); same("svd over popularity last", sc_rows[("last", "PureSVD")]["hr10"] / sc_rows[("last", "popularity")]["hr10"], sm["svd_over_popularity_last"], 1e-9)
    same("svd over popularity random", sc_rows[("random", "PureSVD")]["hr10"] / sc_rows[("random", "popularity")]["hr10"], sm["svd_over_popularity_random"], 1e-9); same("svd random over last", sc_rows[("random", "PureSVD")]["hr10"] / sc_rows[("last", "PureSVD")]["hr10"], sm["svd_random_over_last"], 1e-9)
    same("popularity random over last", sc_rows[("random", "popularity")]["hr10"] / sc_rows[("last", "popularity")]["hr10"], sm["popularity_random_over_last"], 1e-9)
    print(f"check.py: {n_ok} recomputed numbers agree with results/ (every rank, score and count written out in plain Python; numpy only for PureSVD's factorisation)")


if __name__ == "__main__":
    main()
