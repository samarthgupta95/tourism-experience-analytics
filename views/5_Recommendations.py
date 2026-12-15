"""Recommendations: attractions to suggest for a new or returning visitor."""
import numpy as np
import pandas as pd
import streamlit as st

from utils import data as D
from utils import maps as M
from utils import models as MD
from utils import theme as T

rec = MD.load_models()["rec"]
geo = D.geography()
att = D.load_attractions().sort_values("Attraction")

T.hero("Recommendations", "Suggested attractions for a visitor. A brand-new visitor gets suggestions based on where they are from and how they travel. "
       "If they tell us a few places they have been and how they rated them, the suggestions become personal.", chips=["Item-based collaborative filtering", "Content-based", "Segment popularity"])

F1, F2, F3 = st.columns([1, 1, 1.4], gap="large")
cont = F1.selectbox("Visitor continent", ["Not specified"] + sorted(geo["Continent"].unique()), index=sorted(geo["Continent"].unique()).index("Europe") + 1, key="r_cont")
mode = F2.selectbox("Travelling as", D.MODE_ORDER, key="r_mode")
n_show = F3.selectbox("Number of suggestions", [3, 5, 8, 10], index=1, key="r_n")

G1, G2 = st.columns(2, gap="large")
areas = G1.multiselect("Areas to consider", sorted(att["AttractionArea"].unique()), default=sorted(att["AttractionArea"].unique()), key="r_areas")
types = G2.multiselect("Attraction types (leave empty for all)", sorted(att["AttractionType"].unique()), key="r_types")

visited = st.multiselect("Places the visitor has already been to (optional)", att["Attraction"].tolist(), key="r_visited",
                         help="Add places and rate them. Suggestions then use what similar visitors did next.")
history = {}
if visited:
    cols = st.columns(min(len(visited), 4))
    for i, name in enumerate(visited):
        aid = int(att.loc[att["Attraction"] == name, "AttractionId"].iloc[0])
        history[aid] = cols[i % len(cols)].slider(name.split(" - ")[0], 1, 5, 5, key=f"r_rate_{aid}")

allowed = att[att["AttractionArea"].isin(areas)]
if types:
    allowed = allowed[allowed["AttractionType"].isin(types)]
allowed_ids = allowed["AttractionId"].tolist()
if not allowed_ids:
    T.note("No attractions match those area and type choices. Widen the selection.")
    st.stop()

c_arg = None if cont == "Not specified" else cont
pos = rec.pos
names = rec.names


def reason_segment(r):
    counts = rec.seg_cm.get((c_arg, mode)) if c_arg else None
    who = {"Couples": "couples", "Family": "families", "Friends": "groups of friends", "Solo": "solo travellers", "Business": "business travellers"}[mode]
    scope = f"{who} from {c_arg}" if counts is not None else "all visitors"
    if counts is None:
        counts = rec.seg_overall
    sh = counts[pos[r["AttractionId"]]] / counts.sum()
    return f"<b>{sh:.0%}</b> of visits by {scope} go here, and it averages {rec.item_mean[pos[r['AttractionId']]]:.2f} stars."


def reason_cf(r):
    i = pos[r["AttractionId"]]
    j = max(history, key=lambda a: rec.S[i, pos[a]] * history[a])
    return f"Visitors who went to <b>{names[pos[j]].split(' - ')[0]}</b> often go here too (similarity {rec.S[i, pos[j]]:.2f})."


def reason_content(r):
    i = pos[r["AttractionId"]]
    liked = [a for a, v in history.items() if v >= 4] or list(history)
    j = max(liked, key=lambda a: rec.C[i, pos[a]])
    return f"Same kind of place as <b>{names[pos[j]].split(' - ')[0]}</b>: {r['AttractionType'].lower()} in {r['AttractionArea']}."


def reason_pop(r):
    return f"<b>{int(r['visitors']):,}</b> different visitors, one of the most visited attractions."


def show(df, reason, key):
    if df.empty:
        T.note("Nothing left to suggest with these choices.")
        return
    html = "".join(T.rec_row(int(r["rank"]), r["Attraction"], f"{r['AttractionType']}  ·  {r['AttractionArea']}  ·  {int(r['visitors']):,} visitors",
                             reason(r), r["expected_rating"]) for _, r in df.iterrows())
    l, rgt = st.columns([1.15, 1], gap="large")
    with l:
        st.markdown(html, unsafe_allow_html=True)
    with rgt:
        m = att.merge(df[["AttractionId", "rank"]], on="AttractionId")
        m["visits"] = m["n_visits"]
        m["avg_rating"] = m["avg_rating"]
        T.plot(M.attractions_map(m, "Area", height=380), key=key)


if history:
    tab_cf, tab_ct, tab_seg = st.tabs(["People like them also visited", "More places like these", "Popular with similar visitors"])
    with tab_cf:
        st.caption("Collaborative filtering: what visitors with similar histories went on to visit.")
        show(rec.recommend(history=history, method="collaborative", top_n=n_show, allowed=allowed_ids), reason_cf, "r_map_cf")
    with tab_ct:
        st.caption("Content-based: attractions of the same type and in the same area as the places they liked.")
        show(rec.recommend(history=history, method="content", top_n=n_show, allowed=allowed_ids), reason_content, "r_map_ct")
    with tab_seg:
        st.caption("Segment popularity: what visitors from the same continent travelling in the same mode tend to visit.")
        s = rec.recommend(continent=c_arg, mode=mode, method="segment", top_n=n_show + len(history), allowed=allowed_ids)
        s = s[~s["AttractionId"].isin(history)].head(n_show).reset_index(drop=True)
        s["rank"] = s.index + 1
        show(s, reason_segment, "r_map_seg")
else:
    st.markdown("##### Suggested for this visitor")
    st.caption("No history given, so these come from segment popularity: what similar visitors visit and rate highly.")
    show(rec.recommend(continent=c_arg, mode=mode, method="segment", top_n=n_show, allowed=allowed_ids), reason_segment, "r_map_seg")
    st.markdown("##### Overall most popular, for comparison")
    show(rec.recommend(method="popularity", top_n=n_show, allowed=allowed_ids), reason_pop, "r_map_pop")

m = D.load_metrics()["recommender"]
rk = {x["index"]: x for x in m["ranking"]}
T.takeaway(f"<b>How good is this?</b> When one attraction a visitor liked was hidden, collaborative filtering put it in its top 5 in "
           f"<b>{rk['Item-based CF']['hit_rate@5']:.0%}</b> of cases, against {rk['Popularity']['hit_rate@5']:.0%} for plain popularity and {rk['Random']['hit_rate@5']:.0%} for a random list. "
           "The gain over popularity is small because three attractions hold half of all visits. Suggestions are tendencies from past visitors, not guarantees of enjoyment.")
