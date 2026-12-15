"""Attractions: popularity against satisfaction, type and area, and a profile for each attraction."""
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
att = D.attraction_table(year, continent, mode)

F.page_filters_header("Attraction options")
min_visits = st.sidebar.selectbox("Minimum visits for rankings", [0, 30, 100, 300], index=0, key="a_min",
                                  help="Average ratings from a handful of visits are unreliable, so small attractions can be hidden.")
area_pick = st.sidebar.selectbox("Area", ["All areas"] + sorted(att["AttractionArea"].unique()), key="a_area")
names = sorted(att["Attraction"].tolist())
focus = st.sidebar.selectbox("Attraction profile", names, index=names.index("Kuta Beach - Bali"), key="a_focus")

T.hero("Attractions", "Which attractions are visited most, which are liked most, and where the two disagree.", chips=F.scope_chips())
if df.empty:
    T.note("No visits match these filters. Use Clear all filters in the sidebar.")
    st.stop()

view = att[(att["visits"] >= max(min_visits, 1))]
if area_pick != "All areas":
    view = view[view["AttractionArea"] == area_pick]

# ------------------------------------------------------------------ KPIs
ranked = view[view["visits"] >= max(min_visits, D.RATING_BAR)].sort_values("avg_rating")
items = [dict(icon="pin", label="Attractions in view", value=len(view), accent=T.TEAL, hint=f"{int(view['visits'].sum()):,} visits"),
         dict(icon="trophy", label="Most visited", prefix="", value=float(view["visits"].max()), accent=T.TEAL,
              hint=view.sort_values("visits").iloc[-1]["Attraction"]),
         dict(icon="star", label="Highest rated", value=float(ranked["avg_rating"].iloc[-1]) if len(ranked) else float("nan"), decimals=2, accent=T.AMBER,
              hint=ranked["Attraction"].iloc[-1] if len(ranked) else ""),
         dict(icon="target", label="Lowest rated", value=float(ranked["avg_rating"].iloc[0]) if len(ranked) else float("nan"), decimals=2, accent=T.CORAL,
              hint=ranked["Attraction"].iloc[0] if len(ranked) else "")]
T.kpi_row(items)

# ------------------------------------------------------------------ popularity vs rating
T.section("Popular is not the same as liked", "Each bubble is an attraction. The dashed lines mark the overall average rating and the typical (median) number of visits.")
sc = view[view["visits"] >= D.RATING_BAR].copy()
if len(sc) >= 2:
    fig = px.scatter(sc, x="visits", y="avg_rating", size="visitors", color="AttractionArea", color_discrete_map=T.AREA_COLORS,
                     hover_name="Attraction", custom_data=["AttractionType", "visitors"], log_x=True, size_max=44,
                     labels={"visits": "Visits (log scale)", "avg_rating": "Average rating"})
    fig.update_traces(hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}<br>Visits: %{x:,}<br>Average rating: %{y:.2f}<br>Visitors: %{customdata[1]:,}<extra></extra>")
    fig.add_hline(y=df["Rating"].mean(), line_dash="dash", line_color=T.MUTED, annotation_text="overall average", annotation_font_color=T.MUTED)
    fig.add_vline(x=sc["visits"].median(), line_dash="dash", line_color=T.MUTED)
    lab = pd.concat([sc.nlargest(4, "visits"), sc.nsmallest(3, "avg_rating"), sc.nlargest(3, "avg_rating")]).drop_duplicates("Attraction")
    for _, r in lab.iterrows():
        fig.add_annotation(x=np.log10(r["visits"]), y=r["avg_rating"], text=(lambda n: n if len(n) <= 24 else n[:22] + "...")(r["Attraction"].split(" - ")[0]), showarrow=False, yshift=16,
                           font=dict(size=10, color="#D6E6E2"))
    fig.update_layout(legend_title_text="Area")
    T.plot(T.style_fig(fig, height=480, legend=True), key="a_scatter")
    T.takeaway("The bottom-right is where attention belongs: <b>well-visited attractions with below-average ratings</b>. "
               "The top-left holds well-rated places few people visit.")
else:
    T.note("Not enough attractions meet the minimum visits to draw this chart.")

# ------------------------------------------------------------------ ranking bars
T.section("Ranking by visits and by rating")
l, r = st.columns(2, gap="large")
with l:
    d = view.sort_values("visits").tail(15)
    fig = go.Figure(go.Bar(x=d["visits"], y=d["Attraction"], orientation="h", marker_color=[T.AREA_COLORS[a] for a in d["AttractionArea"]],
                           hovertemplate="%{y}: %{x:,} visits<extra></extra>"))
    fig.update_layout(title=dict(text="Most visited", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=max(320, 26 * len(d) + 60), legend=False), key="a_visits")
with r:
    d = ranked.tail(15)
    if len(d):
        fig = go.Figure(go.Bar(x=d["avg_rating"], y=d["Attraction"], orientation="h", marker_color=[T.AREA_COLORS[a] for a in d["AttractionArea"]],
                               hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
        fig.update_xaxes(range=[3, 5])
        fig.update_layout(title=dict(text="Highest rated (axis starts at 3)", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=max(320, 26 * len(d) + 60), legend=False), key="a_rating")

# ------------------------------------------------------------------ type and area
T.section("By attraction type and area")
l, r = st.columns([1.4, 1], gap="large")
with l:
    tt = df.groupby("AttractionType", observed=True).agg(visits=("Rating", "size"), rating=("Rating", "mean")).sort_values("visits")
    tt = tt[tt["visits"] >= D.RATING_BAR]
    fig = go.Figure()
    fig.add_bar(x=tt["visits"], y=tt.index.astype(str), orientation="h", marker_color=T.TEAL, name="Visits",
                hovertemplate="%{y}: %{x:,} visits<extra></extra>")
    fig.add_scatter(x=tt["rating"], y=tt.index.astype(str), mode="markers", marker=dict(color=T.AMBER, size=10), name="Average rating", xaxis="x2",
                    hovertemplate="%{y}: %{x:.2f}<extra></extra>")
    fig.update_layout(xaxis2=dict(overlaying="x", side="top", range=[3.2, 4.9], showgrid=False, title="Average rating"),
                      xaxis=dict(title="Visits"), title=dict(text="Visits (bars) and average rating (dots)", x=0, y=0.99, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=max(380, 26 * len(tt) + 100), legend=True, margin=dict(l=10, r=10, t=70, b=10)), key="a_type")
with r:
    ar = df.groupby("AttractionArea", observed=True).agg(visits=("Rating", "size"), rating=("Rating", "mean"), attractions=("AttractionId", "nunique")).reset_index()
    ar["share"] = ar["visits"] / ar["visits"].sum()
    fig = go.Figure(go.Bar(x=ar["AttractionArea"], y=ar["share"] * 100, marker_color=[T.AREA_COLORS[a] for a in ar["AttractionArea"]],
                           customdata=np.stack([ar["visits"], ar["rating"]], axis=1), text=[f"{s:.1%}" for s in ar["share"]], textposition="outside",
                           hovertemplate="%{x}<br>%{customdata[0]:,} visits<br>Average rating %{customdata[1]:.2f}<extra></extra>"))
    fig.update_layout(yaxis_title="Share of visits (%)", title=dict(text="Share of visits by area", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=380, legend=False), key="a_area_bar")
    st.dataframe(ar.rename(columns={"AttractionArea": "Area", "visits": "Visits", "rating": "Avg rating", "attractions": "Attractions", "share": "Share"})
                 .style.format({"Visits": "{:,}", "Avg rating": "{:.2f}", "Share": "{:.1%}"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ attraction profile
T.section(f"Attraction profile: {focus}", "Rating spread, who goes there and when, using the current filters.")
fa = df[df["Attraction"] == focus]
if fa.empty:
    T.note("This attraction has no visits in the current view.")
else:
    c1, c2, c3 = st.columns([1, 1.1, 1.3], gap="large")
    meta = D.load_attractions().set_index("Attraction").loc[focus]
    with c1:
        st.markdown(f'<div class="tx-panel"><div class="tx-caption">{meta["AttractionType"]} in {meta["AttractionArea"]}</div>'
                    f'<div class="tx-title" style="font-size:1.8rem">{len(fa):,} visits</div>'
                    f'<div class="tx-caption">Average rating <b style="color:{T.AMBER}">{fa["Rating"].mean():.2f}</b> (overall {df["Rating"].mean():.2f})</div>'
                    f'<div class="tx-caption">{fa["UserId"].nunique():,} distinct visitors</div>'
                    f'<div class="tx-caption">Main visit mode: {fa["VisitMode"].value_counts().idxmax()}</div></div>', unsafe_allow_html=True)
        if len(fa) < 100:
            T.note("Fewer than 100 visits, so treat the averages as rough.")
    with c2:
        rd = (fa["Rating"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5]).fillna(0) * 100)
        ro = (df["Rating"].value_counts(normalize=True).reindex([1, 2, 3, 4, 5]).fillna(0) * 100)
        fig = go.Figure()
        fig.add_bar(x=rd.index, y=rd.values, name=focus.split(" - ")[0], marker_color=T.TEAL)
        fig.add_bar(x=ro.index, y=ro.values, name="All attractions", marker_color=T.MUTED)
        fig.update_layout(barmode="group", xaxis_title="Rating", yaxis_title="Share of visits (%)", title=dict(text="Rating distribution", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=300), key="a_p_rating")
    with c3:
        mon = fa.groupby("VisitMonth").size().reindex(range(1, 13)).fillna(0)
        fig = go.Figure(go.Bar(x=D.MONTHS, y=mon.values, marker_color=T.AMBER, hovertemplate="%{x}: %{y:,} visits<extra></extra>"))
        fig.update_layout(title=dict(text="Visits by month", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=300, legend=False), key="a_p_month")
    mm = fa["VisitMode"].value_counts(normalize=True).reindex(D.MODE_ORDER).fillna(0)
    T.takeaway("Visit mode mix here: " + ", ".join(f"<b>{m}</b> {v:.0%}" for m, v in mm.items()) + ".")
