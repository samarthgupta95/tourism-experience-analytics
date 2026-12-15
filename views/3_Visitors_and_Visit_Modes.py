"""Visitors and Visit Modes: who travels with whom, when, and what kind of visitor they are."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import data as D
from utils import filters as F
from utils import theme as T

year, continent, mode = F.get_global()
df = D.filtered(year, continent, mode)

F.page_filters_header("Visitor options")
group_by = st.sidebar.selectbox("Compare visit mode by", ["Continent", "Region", "Country", "Attraction type", "Attraction area", "Attraction"], key="v_group")
n_groups = st.sidebar.selectbox("Groups shown", [6, 10, 15], index=1, key="v_n")
modes_show = st.sidebar.multiselect("Modes in the seasonality chart", D.MODE_ORDER, default=["Couples", "Family", "Friends"], key="v_modes")

T.hero("Visitors and visit modes", "Whether people come as couples, families, friends, alone or on business, and how that changes with where they are from, "
       "what they visit and the time of year.", chips=F.scope_chips())
if df.empty:
    T.note("No visits match these filters. Use Clear all filters in the sidebar.")
    st.stop()

share = df["VisitMode"].value_counts(normalize=True).reindex(D.MODE_ORDER).fillna(0)
items = [dict(icon="users", label=m, value=float(share[m] * 100), decimals=1, suffix="%", accent=T.MODE_COLORS[m], hint=f"{int((df['VisitMode'] == m).sum()):,} visits")
         for m in D.MODE_ORDER]
T.kpi_row(items)

# ------------------------------------------------------------------ mode mix by group
col_map = {"Continent": "Continent", "Region": "Region", "Country": "Country", "Attraction type": "AttractionType",
           "Attraction area": "AttractionArea", "Attraction": "Attraction"}
gcol = col_map[group_by]
T.section(f"Visit mode mix by {group_by.lower()}", "Each bar adds up to 100%. Groups are the largest by number of visits; those with under 30 visits are left out.")
d = df[df[gcol] != "Unspecified"]
top = d[gcol].value_counts()
top = top[top >= 30].head(n_groups).index
ct = pd.crosstab(d[d[gcol].isin(top)][gcol], d[d[gcol].isin(top)]["VisitMode"], normalize="index").reindex(columns=D.MODE_ORDER).fillna(0)
ct = ct.loc[ct["Couples"].sort_values().index]
fig = go.Figure()
for m in D.MODE_ORDER:
    fig.add_bar(y=ct.index.astype(str), x=ct[m] * 100, name=m, orientation="h", marker_color=T.MODE_COLORS[m],
                hovertemplate="%{y}<br>" + m + ": %{x:.1f}%<extra></extra>")
fig.update_layout(barmode="stack", xaxis_title="Share of visits (%)", xaxis=dict(range=[0, 100]))
T.plot(T.style_fig(fig, height=max(340, 34 * len(ct) + 110)), key="v_mix")
if len(ct):
    couples_lead, family_lead = ct["Couples"].idxmax(), ct["Family"].idxmax()
    T.takeaway(f"Highest couples share: <b>{couples_lead}</b> ({ct.loc[couples_lead, 'Couples']:.0%}). "
               f"Highest family share: <b>{family_lead}</b> ({ct.loc[family_lead, 'Family']:.0%}). "
               f"Overall in this view couples are {share['Couples']:.0%} and families {share['Family']:.0%}.")

# ------------------------------------------------------------------ seasonality
T.section("Seasonality", "Share of each month's visits by mode (left) and visits per month (right). Uses 2013 to 2019 only when no year is picked, because 2020 to 2022 have too few visits.")
sd = df if year != D.ALL_YEARS else df[df["VisitYear"].between(2013, 2019)]
l, r = st.columns([1.4, 1], gap="large")
with l:
    mm = pd.crosstab(sd["VisitMonth"], sd["VisitMode"], normalize="index").reindex(range(1, 13)).reindex(columns=D.MODE_ORDER)
    fig = go.Figure()
    for m in modes_show:
        fig.add_scatter(x=D.MONTHS, y=(mm[m] * 100).values, mode="lines+markers", name=m, line=dict(color=T.MODE_COLORS[m], width=3),
                        hovertemplate="%{x}: %{y:.1f}%<extra>" + m + "</extra>")
    fig.update_layout(yaxis_title="Share of the month's visits (%)")
    T.plot(T.style_fig(fig, height=340), key="v_season")
with r:
    mv = sd.groupby("VisitMonth").size().reindex(range(1, 13)).fillna(0)
    fig = go.Figure(go.Bar(x=D.MONTHS, y=mv.values, marker_color=T.TEAL, hovertemplate="%{x}: %{y:,} visits<extra></extra>"))
    T.plot(T.style_fig(fig, height=340, legend=False), key="v_month_vol")
if "Family" in mm and mm["Family"].notna().any():
    fam_pk = mm["Family"].idxmax()
    T.takeaway(f"Family travel peaks in <b>{D.MONTHS[fam_pk - 1]}</b> ({mm['Family'].max():.0%} of that month's visits). Across the data the main peaks "
               "are July and December, which fits school holidays in the biggest source markets. That explanation is a reading of the pattern, not something the data tests.")

# ------------------------------------------------------------------ attraction type heatmap
T.section("Which attractions suit which kind of visitor", "Share of each attraction type's visits by mode. Types with under 100 visits are left out.")
tt = df.groupby("AttractionType", observed=True).size()
tt = tt[tt >= 100].index
h = pd.crosstab(df[df["AttractionType"].isin(tt)]["AttractionType"], df[df["AttractionType"].isin(tt)]["VisitMode"], normalize="index").reindex(columns=D.MODE_ORDER).fillna(0)
h = h.sort_values("Family", ascending=False)
fig = px.imshow((h * 100).round(0), x=h.columns, y=h.index.astype(str), color_continuous_scale=T.COLOR_SCALES["Lagoon"], aspect="auto", text_auto=".0f", zmin=0, zmax=70)
fig.update_coloraxes(showscale=False)
fig.update_traces(hovertemplate="%{y}<br>%{x}: %{z:.0f}%<extra></extra>")
T.plot(T.style_fig(fig, height=max(340, 30 * len(h) + 60), legend=False), key="v_heat")

# ------------------------------------------------------------------ segments
T.section("Visitor segments", "Segments are rules, not machine learning: one-time visitors (1 visit), repeat (2 or 3) and frequent (4 or more). They use all years.")
us = D.load_users()
if continent != D.ALL_CONT:
    us = us[us["Continent"] == continent]
seg = us["segment"].value_counts().reindex(["One-time", "Repeat", "Frequent"])
vis = D.load_visits().merge(us[["UserId", "segment"]], on="UserId")
vseg = vis.groupby("segment").size().reindex(["One-time", "Repeat", "Frequent"])
c1, c2 = st.columns(2, gap="large")
with c1:
    fig = go.Figure()
    fig.add_bar(x=seg.index, y=seg / seg.sum() * 100, name="Share of visitors", marker_color=T.TEAL)
    fig.add_bar(x=vseg.index, y=vseg / vseg.sum() * 100, name="Share of visits", marker_color=T.AMBER)
    fig.update_layout(barmode="group", yaxis_title="%")
    T.plot(T.style_fig(fig, height=320), key="v_seg")
with c2:
    pm = pd.crosstab(us["segment"], us["primary_mode"], normalize="index").reindex(["One-time", "Repeat", "Frequent"]).reindex(columns=D.MODE_ORDER).fillna(0)
    fig = px.imshow((pm * 100).round(0), x=pm.columns, y=pm.index, color_continuous_scale=T.COLOR_SCALES["Lagoon"], text_auto=".0f", aspect="auto", zmin=0, zmax=70)
    fig.update_coloraxes(showscale=False)
    fig.update_layout(title=dict(text="Main visit mode by segment (%)", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=320, legend=False), key="v_seg_mode")
T.takeaway(f"<b>{seg['One-time'] / seg.sum():.0%}</b> of visitors came once, and they account for {vseg['One-time'] / vseg.sum():.0%} of visits. "
           "Most visitors have no history to learn from, which is why the prediction and recommendation pages work from the visitor's origin and the attraction, not their past visits.")
