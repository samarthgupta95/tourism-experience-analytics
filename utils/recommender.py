"""Attraction recommender: three simple, explainable methods and the evaluation code for them.

1. Popularity               what most visitors visit and like (the baseline everything is compared with)
2. Item-based collaborative "people who visited and liked A also visited B"
3. Content-based            "B is the same kind of place as the attractions you liked" (type and area)

A fourth helper, segment popularity, covers brand-new visitors who have no history: it ranks attractions by what
visitors from the same continent and travelling in the same mode tend to visit and rate highly.

Everything works on a small catalogue (30 attractions), so the maths is done with plain numpy.
"""
import numpy as np
import pandas as pd

LIKED = 4  # a rating of 4 or 5 counts as "liked"


class AttractionRecommender:
    def __init__(self, attractions, similarity="visits", shrink=10.0, prior_weight=50):
        """attractions: the attractions_clean table. similarity: 'visits' (who visited what together)
        or 'ratings' (how similarly the attractions were rated). prior_weight: how strongly an attraction's
        average rating is pulled towards the overall average when it has few visits."""
        self.attractions = attractions.sort_values("AttractionId").reset_index(drop=True)
        self.ids = self.attractions["AttractionId"].tolist()
        self.names = self.attractions["Attraction"].tolist()
        self.pos = {a: i for i, a in enumerate(self.ids)}
        self.n = len(self.ids)
        self.similarity, self.shrink, self.prior_weight = similarity, shrink, prior_weight

    # ------------------------------------------------------------------ fitting
    def fit(self, visits):
        """visits: one row per visit with UserId, AttractionId, Rating, Continent, VisitMode."""
        self.global_mean = visits["Rating"].mean()

        # one rating per user and attraction (average if the user went more than once)
        ui = visits.groupby(["UserId", "AttractionId"], as_index=False)["Rating"].mean()
        users = ui["UserId"].unique()
        row = {u: i for i, u in enumerate(users)}
        R = np.zeros((len(users), self.n))
        R[ui["UserId"].map(row).values, ui["AttractionId"].map(self.pos).values] = ui["Rating"].values
        self.R = R

        # item statistics from all visits
        g = visits.groupby("AttractionId")["Rating"].agg(["size", "mean"]).reindex(self.ids)
        self.item_visits = g["size"].fillna(0).values
        self.item_users = (R > 0).sum(axis=0)
        self.item_mean = g["mean"].fillna(self.global_mean).values
        w = self.item_visits
        self.item_quality = (w * self.item_mean + self.prior_weight * self.global_mean) / (w + self.prior_weight)

        # item to item similarity (cosine), diagonal set to zero
        M = (R > 0).astype(float) if self.similarity == "visits" else R
        norms = np.linalg.norm(M, axis=0)
        norms[norms == 0] = 1
        S = (M.T @ M) / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        self.S = S

        # content similarity from attraction type and area
        F = pd.concat([pd.get_dummies(self.attractions["AttractionTypeId"], dtype=float),
                       pd.get_dummies(self.attractions["AttractionArea"], dtype=float)], axis=1).values
        fn = np.linalg.norm(F, axis=1, keepdims=True)
        self.C = (F / fn) @ (F / fn).T
        np.fill_diagonal(self.C, 0)

        # segment popularity tables (visit counts by continent and visit mode)
        a_idx = visits["AttractionId"].map(self.pos).values
        self.seg_continent = {c: np.bincount(a_idx[(visits["Continent"] == c).values], minlength=self.n).astype(float)
                              for c in visits["Continent"].unique()}
        self.seg_cm = {(c, m): np.bincount(a_idx[((visits["Continent"] == c) & (visits["VisitMode"] == m)).values],
                                           minlength=self.n).astype(float)
                       for c, m in visits[["Continent", "VisitMode"]].drop_duplicates().itertuples(index=False)}
        self.seg_overall = np.bincount(a_idx, minlength=self.n).astype(float)
        return self

    # ------------------------------------------------------------------ scoring one or many users
    def history_vector(self, history):
        """history: {attraction_id: rating}. Returns a length-30 vector (0 = not visited)."""
        h = np.zeros(self.n)
        for a, r in history.items():
            if a in self.pos:
                h[self.pos[a]] = r
        return h

    def score_popularity(self, n_users):
        """Same ranking for everyone: how many different visitors each attraction has."""
        return np.tile(self.item_users.astype(float), (n_users, 1))

    def score_cf(self, H):
        """H: users x 30 matrix of ratings (0 = unseen). Score of B = rating-weighted similarity to the visited places."""
        W = H.copy()
        den = W.sum(axis=1, keepdims=True)
        den[den == 0] = 1
        return (W @ self.S) / den

    def score_content(self, H):
        """Content score: similarity of B to the attractions the user liked."""
        L = (H >= LIKED).astype(float) * H
        den = L.sum(axis=1, keepdims=True)
        den[den == 0] = 1
        return (L @ self.C) / den

    def predict_ratings(self, H):
        """Predicted rating for every attraction: its average, nudged by how the user rated similar places.
        Falls back to the attraction average when the user has no history."""
        mask = (H > 0).astype(float)
        dev = (H - self.item_mean) * mask
        num = dev @ self.S
        den = mask @ np.abs(self.S) + self.shrink
        return np.clip(self.item_mean + num / den, 1, 5)

    def score_segment(self, continent=None, mode=None, alpha=30.0):
        """Cold start. Smooth the segment's visit share towards the overall share, then favour well-rated places."""
        if continent is not None and mode is not None and (continent, mode) in self.seg_cm:
            counts = self.seg_cm[(continent, mode)]
        elif continent is not None and continent in self.seg_continent:
            counts = self.seg_continent[continent]
        else:
            counts = self.seg_overall
        overall = self.seg_overall / self.seg_overall.sum()
        share = (counts + alpha * overall) / (counts.sum() + alpha)
        return share * (self.item_quality / self.global_mean) ** 4

    # ------------------------------------------------------------------ one user, as used by the app
    def recommend(self, history=None, continent=None, mode=None, method="auto", top_n=5, allowed=None):
        """Return a ranked table of attractions. history is {attraction_id: rating}.
        method: 'auto' (collaborative if there is history, otherwise segment popularity), 'collaborative',
        'content', 'popularity' or 'segment'. allowed: optional list of attraction ids to choose from."""
        history = history or {}
        H = self.history_vector(history)[None, :]
        if method == "auto":
            method = "collaborative" if history else "segment"
        if method == "collaborative":
            s = self.score_cf(H)[0]
        elif method == "content":
            s = self.score_content(H)[0]
        elif method == "popularity":
            s = self.item_users.astype(float)
        else:
            s = self.score_segment(continent, mode)
        pred = self.predict_ratings(H)[0]
        out = self.attractions[["AttractionId", "Attraction", "AttractionType", "AttractionArea"]].copy()
        out["score"] = s
        out["expected_rating"] = pred
        out["visitors"] = self.item_users
        out["seen"] = H[0] > 0
        out = out[~out["seen"]]
        if allowed is not None:
            out = out[out["AttractionId"].isin(allowed)]
        out = out.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
        out["rank"] = out.index + 1
        out["method"] = method
        return out.drop(columns="seen")


# ---------------------------------------------------------------------- evaluation
def user_item_matrix(model, visits):
    """Users x 30 matrix of ratings for a set of visits, plus each user's continent."""
    ui = visits.groupby(["UserId", "AttractionId"], as_index=False)["Rating"].mean()
    users = ui["UserId"].unique()
    row = {u: i for i, u in enumerate(users)}
    R = np.zeros((len(users), model.n))
    R[ui["UserId"].map(row).values, ui["AttractionId"].map(model.pos).values] = ui["Rating"].values
    return R, users


def leave_one_out_pairs(R):
    """For every user with at least two attractions, hide each liked attraction in turn.
    Returns the history matrix (hidden item removed) and the index of the hidden item."""
    rows, hidden = np.where((R >= LIKED) & ((R > 0).sum(axis=1)[:, None] >= 2))
    H = R[rows].copy()
    H[np.arange(len(rows)), hidden] = 0
    return H, hidden


def ranking_metrics(scores, H, hidden, ks=(5, 10)):
    """scores: pairs x 30. Already-visited attractions are removed from the ranking. One hidden item per pair,
    so precision@K = hit rate / K and MAP@K is the average of 1 / rank for hits within K."""
    s = scores.copy()
    s[H > 0] = -np.inf
    # rank of the hidden item among the unseen ones (1 = best); ties are broken at random-free average
    target = s[np.arange(len(s)), hidden][:, None]
    rank = 1 + (s > target).sum(axis=1) + 0.5 * ((s == target).sum(axis=1) - 1)
    out = {}
    for k in ks:
        hit = rank <= k
        out[f"hit_rate@{k}"] = hit.mean()
        out[f"precision@{k}"] = hit.mean() / k
        out[f"map@{k}"] = np.where(hit, 1 / rank, 0).mean()
        out[f"ndcg@{k}"] = np.where(hit, 1 / np.log2(rank + 1), 0).mean()
    out["mean_rank"] = rank.mean()
    return out


def rating_rmse(model, R, method="cf"):
    """Leave-one-out rating prediction on users with at least two attractions."""
    rows, cols = np.where((R > 0) & ((R > 0).sum(axis=1)[:, None] >= 2))
    H = R[rows].copy()
    truth = H[np.arange(len(rows)), cols].copy()
    H[np.arange(len(rows)), cols] = 0
    preds = {"Overall average": np.full(len(truth), model.global_mean),
             "Attraction average": model.item_mean[cols],
             "Item-based CF": model.predict_ratings(H)[np.arange(len(rows)), cols]}
    return {k: float(np.sqrt(np.mean((v - truth) ** 2))) for k, v in preds.items()}, len(truth)
