"""Numbers behind the Findings and Recommendations page. Everything is computed from the full dataset."""
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from utils import data as D


@st.cache_data(show_spinner=False)
def compute():
    df, at, us = D.load_visits(), D.load_attractions(), D.load_users()
    m = D.load_metrics()
    r = {}
    n = len(df)
    r.update(n_visits=n, n_users=df["UserId"].nunique(), n_countries=df.loc[df["Country"] != "Unspecified", "Country"].nunique(),
             n_attractions=df["AttractionId"].nunique(), avg_rating=df["Rating"].mean(), share45=(df["Rating"] >= 4).mean(),
             share5=(df["Rating"] == 5).mean(), share12=(df["Rating"] <= 2).mean())

    # concentration and areas
    area = df.groupby("AttractionArea", observed=True).agg(visits=("Rating", "size"), rating=("Rating", "mean"))
    r["area"] = area
    r["bali_share"] = area.loc["Bali", "visits"] / n
    a = at.sort_values("n_visits", ascending=False).reset_index(drop=True)
    r["top_attr"], r["top_attr_share"] = a.loc[0, "Attraction"], a.loc[0, "n_visits"] / n
    r["top3_share"] = a["n_visits"].head(3).sum() / n
    r["n_small"] = int((a["n_visits"] < 100).sum())
    r["min_visits"] = int(a["n_visits"].min())
    r["pop_rating_corr"] = stats.spearmanr(a["n_visits"], a["avg_rating"])[0]

    big = a[a["n_visits"] >= 500].sort_values("avg_rating")
    r["big_low"] = [(x["Attraction"], x["avg_rating"], int(x["n_visits"])) for _, x in big.head(4).iterrows()]
    hi = a[(a["n_visits"] >= 80) & (a["n_visits"] < 600) & (a["avg_rating"] >= 4.4)].sort_values("avg_rating", ascending=False)
    r["small_high"] = [(x["Attraction"], x["avg_rating"], int(x["n_visits"])) for _, x in hi.iterrows()]
    t = df.groupby("AttractionType", observed=True).agg(visits=("Rating", "size"), rating=("Rating", "mean"))
    t = t[t["visits"] >= 400].sort_values("rating")
    r["type_low"], r["type_high"] = (t.index[0], t.iloc[0]["rating"]), (t.index[-1], t.iloc[-1]["rating"])
    r["beach"] = t.loc["Beaches"]["rating"]

    # visitors
    u = df.drop_duplicates("UserId")
    cs = u["Country"].value_counts()
    cs = cs[cs.index != "Unspecified"]
    r["top_country"], r["top_country_share"] = cs.index[0], cs.iloc[0] / len(u)
    r["top5_share"] = cs.head(5).sum() / len(u)
    r["top5_names"] = list(cs.head(5).index)
    cont = u["Continent"].value_counts(normalize=True)
    r["africa_share"] = cont.get("Africa", 0)
    r["cont_share"] = cont

    # visit mode
    ms = df["VisitMode"].value_counts(normalize=True)
    r["mode_share"] = ms
    ct = pd.crosstab(df["Continent"], df["VisitMode"], normalize="index")
    r["eu_couples"], r["oc_family"] = ct.loc["Europe", "Couples"], ct.loc["Australia & Oceania", "Family"]
    uk = df[df["Country"] == "United Kingdom"]["VisitMode"].value_counts(normalize=True)
    r["uk_couples"] = uk.get("Couples", np.nan)
    wp = df[df["AttractionType"] == "Water Parks"]["VisitMode"].value_counts(normalize=True)
    r["waterpark_family"] = wp.get("Family", np.nan)
    ful = df[df["VisitYear"].between(2013, 2019)]
    fam = pd.crosstab(ful["VisitMonth"], ful["VisitMode"], normalize="index")["Family"]
    r["fam_peak_months"] = [(D.MONTHS[i - 1], fam[i]) for i in fam.sort_values(ascending=False).index[:2]]
    r["fam_avg"] = (ful["VisitMode"] == "Family").mean()

    # time
    yr = df.groupby("VisitYear").size()
    r["peak_year"], r["peak_year_visits"] = int(yr.idxmax()), int(yr.max())
    r["visits_2019"] = int(yr.loc[2019])
    r["post_2019"] = int(yr[yr.index >= 2020].sum())
    r["post_2019_share"] = r["post_2019"] / n

    # users
    seg = us["segment"].value_counts(normalize=True)
    r["one_time_users"] = seg.get("One-time", 0)
    vis_by_seg = df.merge(us[["UserId", "segment"]], on="UserId").groupby("segment").size()
    r["one_time_visits"] = vis_by_seg.get("One-time", 0) / n
    r["frequent_users"] = int((us["segment"] == "Frequent").sum())

    # models
    reg, cls, rc = m["regression"], m["classification"], m["recommender"]
    reg_t = {x["index"]: x for x in reg["test"]}
    r["reg_r2"], r["reg_rmse"], r["reg_mae"] = reg_t["Linear Regression"]["r2"], reg_t["Linear Regression"]["rmse"], reg_t["Linear Regression"]["mae"]
    r["reg_base_r2"] = reg_t["Attraction average (baseline)"]["r2"]
    r["reg_within1"] = reg["residual_within_1"]
    t_cls = {x["index"]: x for x in cls["test"]}
    best = cls["best_model"]
    r["cls_best"] = best
    r["cls_acc"], r["cls_f1"], r["cls_auc"] = t_cls[best]["accuracy"], t_cls[best]["f1_macro"], t_cls[best]["roc_auc_ovr"]
    r["cls_base_acc"], r["cls_base_f1"] = t_cls["Baseline: always Couples"]["accuracy"], t_cls["Baseline: always Couples"]["f1_macro"]
    pc = cls["per_class"][best]
    r["recall"] = {x["index"]: x["recall"] for x in pc}
    r["f1_class"] = {x["index"]: x["f1-score"] for x in pc}
    rk = {x["index"]: x for x in rc["ranking"]}
    r["rec_cf_hit"], r["rec_pop_hit"], r["rec_rand_hit"] = rk["Item-based CF"]["hit_rate@5"], rk["Popularity"]["hit_rate@5"], rk["Random"]["hit_rate@5"]
    r["rec_cf_map"], r["rec_pop_map"] = rk["Item-based CF"]["map@5"], rk["Popularity"]["map@5"]
    r["rec_density"], r["rec_single"] = rc["matrix_density"], rc["share_single"]
    return r
