# Does any recommender beat "most popular"?

The MovieLens 1M data: 1,000,209 ratings of 3,706 movies by 6,040 users who joined MovieLens in 2000. Four questions:
- how much better than recommending the most popular movies can a recommender do, measured honestly: one rating per user hidden, and the hidden movie ranked among every movie the user has not rated;
- does the way the rating is hidden (the user's last rating, or a random one) change the answer;
- who is helped, the users with few ratings or the users with many;
- what they recommend: how few movies fill the recommendation slots, and how much of the catalogue ever gets shown.

The questions follow GeeksforGeeks' "Product Recommendation Analysis" (build recommenders and evaluate them), with an evaluation that can fail. The data is real, not a course file.

Build log: https://mrrishit909.github.io/projects/movie-recommender/

## Data

GroupLens Research, University of Minnesota, MovieLens 1M (https://grouplens.org/datasets/movielens/1m/). Its README allows use for research purposes if the University of Minnesota and GroupLens are not said to endorse the work and the data set is acknowledged: F. Maxwell Harper and Joseph A. Konstan, "The MovieLens Datasets: History and Context", ACM Transactions on Interactive Intelligent Systems 5(4), Article 19, 2015 (doi 10.1145/2827872); it may not be redistributed without separate permission, and may not be used for commercial or revenue-bearing purposes without permission. So none of it is committed, this is a non-commercial portfolio project, and only counts and rankings are published; no endorsement by GroupLens is implied.
`ratings.dat` (user, movie, rating 1 to 5, timestamp), `movies.dat` (movie, title, genres; latin-1 text) and `users.dat` (not used here). About 6 MB zipped; `results/pull.json` has the URL and checksums.

```
./venv/bin/pip install pandas numpy scipy matplotlib certifi      # in a venv
./venv/bin/python download.py    # data/*
./venv/bin/python analyze.py     # results/*
./venv/bin/python check.py
./venv/bin/python charts.py
```

## Steps

1. **Download** the data set, with its checksum.
2. **Audit.** Counts, duplicates, how filled the user-by-movie matrix is, the dates, the ties in each user's last second.
3. **Hide one rating per user**, in two ways: the user's most recent rating ("last item"; ties at the same second go to the lower movie id), and a pseudo-random one ("random item": the rating with the smallest (user x 7919 + movie x 104729) mod 1000003). Every rating counts as "watched", so the task is to predict which movie a user will rate next, not which they will like. 6,040 test cases each.
4. **Recommend and score.** Four recommenders see the other ratings only: random picks (scored by their exact expectation); most popular (movies in order of how many users rated them); item neighbours (cosine similarity of two movies' sets of raters; a movie scores the sum of its similarities to the movies the user rated, using each movie's 50 most similar); PureSVD (the first 50 singular vectors of the matrix of ones and zeros). Each ranks every movie the user has not rated; a test case is a hit if the hidden movie is in the first 10 (hit rate at 10), and scores 1 / log2(rank + 1) if it is (NDCG at 10). Scores are rounded to 1e-9 before ranking and ties go to the lower movie, so floating-point noise cannot change a rank. Nothing is tuned: 50 and 10 were fixed in advance. Intervals are Wilson 95%; recommenders are compared with exact paired tests on the users where exactly one of two hits.
5. **Check.** `check.py` recomputes everything in plain Python (string splitting, math, heapq and loops: no pandas, no scipy): both ways of hiding a rating, the co-occurrence counts of 195 million movie pairs, the similarities and nearest neighbours, popularity, the rank of the hidden movie for every user, every metric, the tests, the fifths of users, the concentration and the most recommended movies: 423 numbers. numpy is used for one step, PureSVD's factorisation (numpy.linalg.svd, where analyze.py used scipy's ARPACK routine). Changing a hiding rule, the neighbour count, the rank, a tie rule, the Wilson formula or the exact test makes it fail.
6. **Charts.**

## Results

- **The data.** 1,000,209 ratings of 3,706 movies (177 of the 3,883 listed movies have none) by 6,040 users, each with at least 20 ratings (median 96, most 2,314); 4.5% of the user-by-movie matrix is filled; no user rated a movie twice; 290 movies have fewer than 5 ratings. The ratings run from 25 April 2000 to 28 February 2003, 90% of them in 2000. 2,544 users made more than one rating in their last second, so "last" is partly a tie broken by movie id.
- **A fair test.** Each recommender ranks 1,393 to 3,687 candidate movies per user; picking 10 at random would hit 0.3% of the time.
- **Popularity is a real baseline, and the others beat it.** With the last rating hidden, most popular hits 3.5% (95% interval 3.1% to 4.0%), item neighbours 6.6% (6.0% to 7.3%) and PureSVD 8.9% (8.2% to 9.7%): 1.9 and 2.5 times the popularity baseline. NDCG at 10: 0.017, 0.035 and 0.045. On the users where exactly one of two recommenders hits, item neighbours win 283 to 96 against popularity (p = 1.6 × 10^-22), PureSVD wins 464 to 138 against popularity (p = 3.7 × 10^-42) and 296 to 157 against item neighbours (p = 6.4 × 10^-11).
- **How the rating is hidden matters.** Hiding a random rating instead of the last raises every score: most popular 6.8% (1.9 times), item neighbours 15.4% and PureSVD 23.4% (2.6 times). The ordering of the recommenders is the same, but the claim is not: PureSVD would be 3.4 times the popularity baseline instead of 2.5. The likely reason is that a random rating has the same user's neighbouring ratings in training and the last rating is the future; that was not tested separately.
- **Who is helped.** Users with the fewest earlier ratings (19 to 37, a fifth of users) are hit 16.6% of the time by PureSVD and 11.2% by item neighbours, against 4.2% for most popular. For the fifth with the most (253 to 2,313) the three are 5.2%, 3.7% and 3.6%: the edge almost disappears.
- **What they recommend.** The ten most recommended movies fill 54.6% of the slots of the popularity recommender, 28.6% of item neighbours' and 8.6% of PureSVD's; fifty movies fill 97.1%, 71.7% and 30.9%. They show 5.3%, 15.7% and 31.4% of the 3,706 movies to anyone, and the average movie they recommend has 2,527, 1,951 and 1,398 ratings. The most recommended movie is Silence of the Lambs, The (1991) for popularity (57.5% of users) and Shakespeare in Love (1998) for PureSVD (9.8%).

## Not done, and caveats

- This predicts what a user will rate next, not what they will like: every rating counts as a watch, and a hidden one-star rating is a hit like a five-star one.
- It is an offline test on one hidden rating per user (6,040 cases): nobody saw these recommendations, so it says nothing about whether they would be clicked, enjoyed or useful. The intervals are for sampling the users; the exact tests are not corrected for making several comparisons.
- The data is old (ratings from 2000 to 2003, by users who joined in 2000), and the ratings were made in MovieLens, itself a movie recommender, so what users chose to rate may have been shaped by its recommendations.
- The recommenders and the popularity counts use every other user's ratings, including ones made after the hidden rating, because there is no global time split; the last-item test is a per-user future, not a global one.
- Settings were fixed in advance, not tuned (50 neighbours, rank 50, top 10). PureSVD and item neighbours are simple baselines; implicit ALS, BPR and neural recommenders were not tried and may do better.
- Genres, titles, demographics and the rating values were not used by the recommenders: all that counts is who rated what.
- The random recommender is scored by its exact expectation and has no interval; it shows what chance is.
- Free for research use under GroupLens' terms; it may not be redistributed or used commercially without permission. This is a portfolio project.
