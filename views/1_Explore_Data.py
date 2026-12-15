"""Explore Data: where visitors come from, where they go, and drill-down by country."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import data as D
from utils import filters as F
from utils import maps as M
from utils import metrics as X
from utils import theme as T

year, continent, mode = F.get_global()
df = D.filtered(year, continent, mode)

# ------------------------------------------------------------------ page filters
F.page_filters_header("Map options")
measure = st.sidebar.selectbox("Origin map measure", list(M.MEASURES), key="e_measure",
                               help="Average rating is only shown for countries with at least 30 visits.")
scale = st.sidebar.selectbox("Map colours", list(T.COLOR_SCALES), key="e_scale", disabled=(measure == "Average rating"))
play = st.sidebar.toggle("Play timeline", key="e_play", help="Animates the origin map year by year (ignores the Year filter).")
att_colour = st.sidebar.selectbox("Attractions map colour", ["Average rating", "Area"], key="e_attcol")
top_n = st.sidebar.selectbox("Top list size", [5, 10, 15, 20], index=1, key="e_topn")
countries = ["No country selected"] + sorted(df.loc[df["Country"] != "Unspecified", "Country"].unique().tolist())
if st.session_state.get("e_country") not in countries:
    st.session_state["e_country"] = "No country selected"
st.sidebar.selectbox("Focus country", countries, key="e_country", help="You can also click a country on the map.")


def on_map_select():
    ev = st.session_state.get("map_main")
    try:
        p = ev["selection"]["points"][0]
        name = (p.get("customdata") or [None])[0]
        if name:
            st.session_state["e_country"] = name
    except Exception:
        pass


# ------------------------------------------------------------------ header and KPIs
T.hero("Explore tourism patterns", "Where visitors to Bali, Malang and Bromo, and Yogyakarta come from, which attractions they choose, "
       "and how they rate them. Click a country on the map to see its profile.", chips=F.scope_chips())
if df.empty:
    T.note("No visits match these filters. Use Clear all filters in the sidebar.")
    st.stop()
T.kpi_row(X.kpi_items(year, continent, mode))

# ------------------------------------------------------------------ origin map
T.section(f"Where visitors come from: {measure.lower()}",
          "Colours use a log scale for counts, so smaller countries stay visible. Scroll to zoom, drag to pan.")
if play:
    T.plot(M.world_animation(D.load_visits(), measure, scale), key="map_anim")
else:
    st.plotly_chart(M.world_map(df, measure, scale, selected=st.session_state["e_country"] != "No country selected"),
                    key="map_main", theme=None, config={"displayModeBar": False}, on_select=on_map_select,
                    selection_mode="points")
ct = M.country_table(df)
if not ct.empty:
    lead = ct.sort_values("visitors", ascending=False).iloc[0]
    T.takeaway(f"<b>{lead['Country']}</b> sends the most visitors ({int(lead['visitors']):,}). "
               f"The top five origin countries make up {ct.nlargest(5, 'visitors')['visitors'].sum() / ct['visitors'].sum():.0%} of visitors in this view.")

# ------------------------------------------------------------------ country profile
focus = st.session_state["e_country"]
if focus != "No country selected":
    T.section(f"Country profile: {focus}", "This country compared with all visitors, using the current year and mode filters.")
    cd = df[df["Country"] == focus]
    c1, c2, c3 = st.columns([1, 1.2, 1.2], gap="large")
    with c1:
        st.markdown(f'<div class="tx-panel"><div class="tx-caption">Visits</div><div class="tx-title" style="font-size:1.8rem">{len(cd):,}</div>'
                    f'<div class="tx-caption">{cd["UserId"].nunique():,} distinct visitors</div>'
                    f'<div class="tx-caption">Average rating <b style="color:{T.AMBER}">{cd["Rating"].mean():.2f}</b> '
                    f'(all visitors {df["Rating"].mean():.2f})</div></div>', unsafe_allow_html=True)
        st.button("Clear country", on_click=lambda: st.session_state.update(e_country="No country selected"), key="e_clear")
    with c2:
        mix = pd.DataFrame({focus: cd["VisitMode"].value_counts(normalize=True), "All visitors": df["VisitMode"].value_counts(normalize=True)}).reindex(D.MODE_ORDER).fillna(0)
        fig = go.Figure()
        for col, colr in ((focus, T.TEAL), ("All visitors", T.MUTED)):
            fig.add_bar(name=col, x=mix.index, y=mix[col] * 100, marker_color=colr, hovertemplate="%{x}: %{y:.1f}%<extra>" + col + "</extra>")
        fig.update_layout(barmode="group", yaxis_title="Share of visits (%)", title=dict(text="Visit mode mix", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=300), key="e_c_mix")
    with c3:
        top = cd["Attraction"].value_counts().head(6).iloc[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=top.index.astype(str), orientation="h", marker_color=T.AMBER,
                               hovertemplate="%{y}: %{x:,} visits<extra></extra>"))
        fig.update_layout(title=dict(text="Favourite attractions", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=300, legend=False), key="e_c_att")

# ------------------------------------------------------------------ attractions map
T.section("The 30 attractions", "Bubble size is the number of visits. Positions are approximate and used for mapping only.")
att = D.attraction_table(year, continent, mode)
T.plot(M.attractions_map(att, att_colour), key="att_map")
st.caption("Three areas: Bali (south-west), Malang and Bromo (East Java), Yogyakarta (central Java).")

# ------------------------------------------------------------------ top lists
T.section(f"Top {top_n} countries and attractions", "By number of visits in the current view.")
left, right = st.columns(2, gap="large")
with left:
    tc = df[df["Country"] != "Unspecified"].groupby("Country", observed=True).agg(visits=("Rating", "size"), rating=("Rating", "mean")).nlargest(top_n, "visits").iloc[::-1]
    fig = go.Figure(go.Bar(x=tc["visits"], y=tc.index.astype(str), orientation="h", marker_color=T.TEAL, customdata=tc["rating"],
                           text=[f"{v:,}" for v in tc["visits"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,} visits<br>Average rating %{customdata:.2f}<extra></extra>"))
    fig.update_layout(title=dict(text="Origin countries", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=max(300, 28 * top_n + 60), legend=False), key="top_countries")
with right:
    ta = att.nlargest(top_n, "visits").iloc[::-1]
    fig = go.Figure(go.Bar(x=ta["visits"], y=ta["Attraction"], orientation="h", marker_color=[T.AREA_COLORS[a] for a in ta["AttractionArea"]],
                           customdata=ta["avg_rating"], text=[f"{v:,}" for v in ta["visits"]], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}<br>%{x:,} visits<br>Average rating %{customdata:.2f}<extra></extra>"))
    fig.update_layout(title=dict(text="Attractions (colour = area)", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=max(300, 28 * top_n + 60), legend=False), key="top_att")

# ------------------------------------------------------------------ trend and mix
T.section("Trend and mix", "Visits per year follow the current continent and visit mode filters. The Year filter does not shrink this chart.")
trend = D.filtered(D.ALL_YEARS, continent, mode).groupby("VisitYear").size()
l2, r2 = st.columns([1.5, 1], gap="large")
with l2:
    fig = go.Figure(go.Scatter(x=trend.index, y=trend.values, mode="lines+markers", line=dict(color=T.TEAL, width=3), fill="tozeroy",
                               fillcolor="rgba(44,195,176,0.12)", hovertemplate="%{x}: %{y:,} visits<extra></extra>"))
    if year != D.ALL_YEARS:
        fig.add_vline(x=year, line_color=T.AMBER, line_dash="dot")
    fig.update_xaxes(dtick=1)
    fig.add_annotation(x=2022, y=trend.get(2022, 0), text="2022: Jan to Oct", showarrow=True, ay=-40, font=dict(size=11, color=T.MUTED), arrowcolor=T.MUTED)
    T.plot(T.style_fig(fig, height=320, legend=False), key="trend")
with r2:
    mix = df["VisitMode"].value_counts().reindex(D.MODE_ORDER).dropna()
    fig = go.Figure(go.Pie(labels=mix.index.astype(str), values=mix.values, hole=0.55, sort=False,
                           marker=dict(colors=[T.MODE_COLORS[m] for m in mix.index]), textinfo="percent",
                           hovertemplate="%{label}: %{value:,} visits (%{percent})<extra></extra>"))
    T.plot(T.style_fig(fig, height=320, legend=True), key="mix_pie")
T.takeaway("Visits peaked in <b>2016</b> and fall to almost nothing from 2020. The data cannot say why the rise and fall happened before 2020, "
           "so read the shape as a pattern in this dataset, not in Indonesian tourism.")
