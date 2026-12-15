"""Predict Visit Mode: how is this visitor likely to travel?"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import data as D
from utils import models as MD
from utils import theme as T

st.session_state.setdefault("p_continent", "Europe")
geo = D.geography()
cont_list = sorted(geo["Continent"].unique())

T.hero("Predict visit mode", "Tell us where a visitor comes from, which attraction they are interested in and when. The model estimates how likely each "
       "kind of trip is. It is a guide for planning and marketing, not a verdict on any one person.", chips=["Classifier: XGBoost", "Trained on 2013 to 2022 visits"])

# ------------------------------------------------------------------ inputs
c1, c2, c3, c4 = st.columns([1, 1.2, 1.5, 0.8], gap="medium")
continent = c1.selectbox("Visitor continent", cont_list, key="p_continent")
countries = geo[geo["Continent"] == continent]["Country"].tolist()
if st.session_state.get("p_country") not in countries:
    st.session_state["p_country"] = "United Kingdom" if "United Kingdom" in countries else countries[0]
country = c2.selectbox("Visitor country", countries, key="p_country")
att = D.load_attractions().sort_values(["AttractionArea", "Attraction"])
a_names = att["Attraction"].tolist()
attraction = c3.selectbox("Attraction", a_names, index=a_names.index("Uluwatu Temple"), key="p_att")
month_name = c4.selectbox("Month", D.MONTHS, index=8, key="p_month")
month = D.MONTHS.index(month_name) + 1

meta = att[att["Attraction"] == attraction].iloc[0]
st.caption(f"{attraction}: {meta['AttractionType'].lower()}, {meta['AttractionArea']}. "
           f"It has {int(meta['n_visits']):,} recorded visits and an average rating of {meta['avg_rating']:.2f}.")

# ------------------------------------------------------------------ prediction
proba = MD.predict_visit_mode(country, attraction, month)
metrics = D.load_metrics()["classification"]
best = metrics["best_model"]
prec = {x["index"]: x["precision"] for x in metrics["per_class"][best]}
rec_ = {x["index"]: x["recall"] for x in metrics["per_class"][best]}
base = D.load_visits()["VisitMode"].value_counts(normalize=True)
top = proba.idxmax()
srt = proba.sort_values(ascending=False)
margin = srt.iloc[0] - srt.iloc[1]

left, right = st.columns([1, 1.5], gap="large")
with left:
    conf = "a clear lead" if margin > 0.20 else ("a modest lead" if margin > 0.08 else "a close call")
    st.markdown(f'<div class="tx-result"><div class="lab">Most likely visit mode</div><div class="big">{top}</div>'
                f'<div class="lab" style="margin-top:.4rem">{proba[top]:.0%} probability, {conf} over {srt.index[1]} ({srt.iloc[1]:.0%})</div></div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="tx-panel" style="margin-top:.8rem"><div class="lab tx-caption">How much to trust this label</div>'
                f'<div>When the model says <b>{top}</b> on past visits it was right <b style="color:{T.AMBER}">{prec[top]:.0%}</b> of the time, and it found '
                f'<b style="color:{T.AMBER}">{rec_[top]:.0%}</b> of all real {top} visits.</div></div>', unsafe_allow_html=True)
    rating = MD.predict_rating(country, attraction, top, month)
    st.markdown(f'<div class="tx-panel" style="margin-top:.8rem"><div class="lab tx-caption">Expected rating (Linear Regression)</div>'
                f'<div><b style="font-family:Fraunces,serif;font-size:1.8rem;color:{T.AMBER}">{rating:.1f}</b> '
                f'<span class="tx-caption">against {meta["avg_rating"]:.2f} for this attraction on average</span></div>'
                f'<div class="tx-caption" style="margin-top:.3rem">Assumes the predicted mode and a 2019 visit. Ratings depend mostly on the attraction, so this stays close to its average.</div></div>',
                unsafe_allow_html=True)
with right:
    order = D.MODE_ORDER
    fig = go.Figure()
    fig.add_bar(y=order, x=[proba[m] * 100 for m in order], orientation="h", name="Model estimate",
                marker_color=[T.MODE_COLORS[m] for m in order], text=[f"{proba[m]:.0%}" for m in order], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:.1f}%<extra>Model estimate</extra>")
    fig.add_scatter(y=order, x=[base[m] * 100 for m in order], mode="markers", name="All visits (average)",
                    marker=dict(symbol="line-ns", color=T.TEXT, size=22, line=dict(width=3, color=T.TEXT)),
                    hovertemplate="%{y}: %{x:.1f}%<extra>All visits</extra>")
    fig.update_layout(xaxis_title="Probability (%)", yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, max(60, proba.max() * 100 + 12)]),
                      title=dict(text="Chance of each visit mode (white tick = share across all visits)", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=360), key="p_bars")

# ------------------------------------------------------------------ reality check
T.section("Reality check: what happened for similar visits?", "The same questions answered straight from the data, with no model.")
vis = D.load_visits()
sim = vis[(vis["Country"] == country) & (vis["AttractionType"] == meta["AttractionType"])]
label = f"visitors from {country} to {meta['AttractionType'].lower()} attractions"
if len(sim) < 30:
    sim = vis[(vis["Continent"] == continent) & (vis["AttractionType"] == meta["AttractionType"])]
    label = f"visitors from {continent} to {meta['AttractionType'].lower()} attractions"
if len(sim) < 30:
    sim = vis[vis["Country"] == country]
    label = f"visitors from {country} to any attraction"
if len(sim) < 30:
    sim = vis[vis["Continent"] == continent]
    label = f"visitors from {continent} to any attraction"
hist = sim["VisitMode"].value_counts(normalize=True).reindex(D.MODE_ORDER).fillna(0)
st.markdown(f"Among the **{len(sim):,}** recorded visits by {label}: " + ", ".join(f"**{m}** {hist[m]:.0%}" for m in D.MODE_ORDER) + ".")
T.takeaway("The model and the raw history usually agree on the leading mode. The model is better at blending several signals at once (country, attraction type, area, month), "
           "but it cannot tell Solo or Business visitors from the rest reliably. Treat the probabilities as tendencies.")
with st.expander("What the model uses and what it leaves out"):
    st.markdown("""
- **Used:** visitor continent, region and country, the attraction, its type and area, and the month of the year.
- **Left out on purpose:** the rating (it does not exist before a trip), the calendar year, and a visitor's past visits (72% of visitors have only one visit).
- **Training:** XGBoost, tuned on a validation set and scored once on a separate test set. Class weights give the smaller modes a gentle boost.
- **Accuracy on the test set:** see the Model Performance page. It beats always guessing Couples, but only by a few points.
""")
