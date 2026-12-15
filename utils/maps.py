"""World map of visitor origin and the map of the 30 attractions."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils import data as D
from utils import theme as T

MEASURES = {"Distinct visitors": "visitors", "Visits": "visits", "Average rating": "avg_rating"}


def country_table(df, min_visits=D.RATING_BAR):
    g = df[df["Country"] != "Unspecified"].groupby("Country", observed=True).agg(
        visits=("Rating", "size"), visitors=("UserId", "nunique"), avg_rating=("Rating", "mean")).reset_index()
    g = g.merge(D.load_countries()[["Country", "iso3"]], on="Country", how="left").dropna(subset=["iso3"])
    g.loc[g["visits"] < min_visits, "avg_rating"] = np.nan
    return g


def _geo_layout(fig, height):
    fig.update_geos(showframe=False, showcoastlines=False, bgcolor="rgba(0,0,0,0)", landcolor="#0E2F34",
                    showocean=True, oceancolor="#06191C", showcountries=True, countrycolor="rgba(94,205,190,0.18)",
                    projection_type="natural earth", lakecolor="#06191C")
    T.style_fig(fig, height=height, legend=False, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def world_map(df, measure, scale, selected=None, height=470):
    g = country_table(df)
    col = MEASURES[measure]
    z = np.log10(g[col].clip(lower=1)) if col != "avg_rating" else g[col]
    fig = go.Figure(go.Choropleth(
        locations=g["iso3"], z=z, customdata=np.stack([g["Country"], g["visitors"], g["visits"], g["avg_rating"].round(2)], axis=1),
        colorscale=T.RATING_SCALE if col == "avg_rating" else T.COLOR_SCALES[scale],
        zmin=3.6 if col == "avg_rating" else None, zmax=4.6 if col == "avg_rating" else None,
        marker_line_color="rgba(94,205,190,0.25)", marker_line_width=0.5,
        hovertemplate="<b>%{customdata[0]}</b><br>Visitors: %{customdata[1]:,}<br>Visits: %{customdata[2]:,}"
                      "<br>Average rating: %{customdata[3]}<extra></extra>",
        colorbar=dict(title=dict(text=measure + (" (log)" if col != "avg_rating" else "")), thickness=10, len=0.6,
                      tickfont=dict(color=T.MUTED), tickvals=None),
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=0.55 if selected else 1))))
    if col != "avg_rating":
        ticks = [v for v in (1, 10, 100, 1000, 10000) if v <= g[col].max() * 1.5]
        fig.data[0].colorbar.tickvals = [np.log10(t) for t in ticks]
        fig.data[0].colorbar.ticktext = [f"{t:,}" for t in ticks]
    return _geo_layout(fig, height)


def world_animation(df_all, measure, scale, height=500):
    """One frame per year. Colour range is fixed so the frames can be compared."""
    col = MEASURES[measure]
    frames = []
    for y in D.years():
        g = country_table(df_all[df_all["VisitYear"] == y], min_visits=10)
        g["year"] = y
        frames.append(g)
    g = pd.concat(frames)
    g["z"] = np.log10(g[col].clip(lower=1)) if col != "avg_rating" else g[col]
    fig = px.choropleth(g, locations="iso3", color="z", animation_frame="year", hover_name="Country",
                        hover_data={"iso3": False, "z": False, "visitors": True, "visits": True, "avg_rating": ":.2f"},
                        color_continuous_scale=T.RATING_SCALE if col == "avg_rating" else T.COLOR_SCALES[scale],
                        range_color=(3.6, 4.6) if col == "avg_rating" else (0, float(g["z"].max())))
    fig.update_coloraxes(colorbar=dict(title=measure + (" (log)" if col != "avg_rating" else ""), thickness=10, len=0.6))
    fig.update_layout(sliders=[dict(currentvalue=dict(prefix="Year: ", font=dict(color=T.TEXT)), font=dict(color=T.MUTED))],
                      updatemenus=[dict(bgcolor=T.SURFACE_2, font=dict(color=T.TEXT))])
    return _geo_layout(fig, height)


def attractions_map(att, colour_by="Average rating", height=520):
    a = att.copy()
    a["size"] = np.sqrt(a["visits"].clip(lower=1))
    a["rating_txt"] = a["avg_rating"].round(2).astype(str).replace("nan", "no visits")
    if colour_by == "Average rating":
        fig = px.scatter_map(a, lat="Latitude", lon="Longitude", size="size", size_max=38, color="avg_rating",
                             color_continuous_scale=T.RATING_SCALE, range_color=(3.4, 4.7), hover_name="Attraction",
                             custom_data=["AttractionType", "visits", "rating_txt"], zoom=6.2,
                             center=dict(lat=-8.05, lon=112.6))
    else:
        fig = px.scatter_map(a, lat="Latitude", lon="Longitude", size="size", size_max=38, color="AttractionArea",
                             color_discrete_map=T.AREA_COLORS, hover_name="Attraction",
                             custom_data=["AttractionType", "visits", "rating_txt"], zoom=6.2,
                             center=dict(lat=-8.05, lon=112.6))
    fig.update_traces(hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}<br>Visits: %{customdata[1]:,}"
                                    "<br>Average rating: %{customdata[2]}<extra></extra>")
    fig.update_layout(map_style="carto-darkmatter", legend_title_text="Area")
    T.style_fig(fig, height=height, legend=colour_by != "Average rating", margin=dict(l=0, r=0, t=0, b=0))
    return fig
