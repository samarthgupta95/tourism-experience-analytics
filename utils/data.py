"""Data loading and small helpers shared by every page."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

ALL_YEARS, ALL_CONT, ALL_MODES = "All years", "All continents", "All modes"
MODE_ORDER = ["Couples", "Family", "Friends", "Solo", "Business"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RATING_BAR = 30  # minimum visits before an average rating is shown as a ranking


@st.cache_data(show_spinner=False)
def load_visits():
    df = pd.read_csv(DATA / "tourism_clean.csv", parse_dates=["VisitDate"])
    for c in ["VisitMode", "Continent", "Region", "Country", "Attraction", "AttractionType", "AttractionArea", "City"]:
        df[c] = df[c].astype("category")
    return df


@st.cache_data(show_spinner=False)
def load_attractions():
    return pd.read_csv(DATA / "attractions_clean.csv")


@st.cache_data(show_spinner=False)
def load_users():
    return pd.read_csv(DATA / "users_clean.csv")


@st.cache_data(show_spinner=False)
def load_countries():
    return pd.read_csv(DATA / "country_lookup.csv")


@st.cache_data(show_spinner=False)
def load_metrics():
    with open(MODELS / "metrics.json") as f:
        return json.load(f)


def years():
    return sorted(load_visits()["VisitYear"].unique().tolist())


def continents():
    return sorted(c for c in load_visits()["Continent"].unique() if c != "Unspecified")


def filtered(year=ALL_YEARS, continent=ALL_CONT, mode=ALL_MODES):
    df = load_visits()
    if year != ALL_YEARS:
        df = df[df["VisitYear"] == year]
    if continent != ALL_CONT:
        df = df[df["Continent"] == continent]
    if mode != ALL_MODES:
        df = df[df["VisitMode"] == mode]
    return df


def period_label(year):
    return "2013 to 2022" if year == ALL_YEARS else str(year)


@st.cache_data(show_spinner=False)
def geography():
    """Country -> (continent, region), plus the lists the dropdowns need."""
    u = load_users()
    u = u[u["Country"] != "Unspecified"]
    g = u.drop_duplicates("Country")[["Continent", "Region", "Country"]].sort_values(["Continent", "Region", "Country"])
    return g.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def attraction_table(year=ALL_YEARS, continent=ALL_CONT, mode=ALL_MODES):
    df = filtered(year, continent, mode)
    a = load_attractions()[["AttractionId", "Attraction", "AttractionType", "AttractionArea", "Latitude", "Longitude"]]
    g = df.groupby("AttractionId", observed=True).agg(visits=("Rating", "size"), avg_rating=("Rating", "mean"),
                                                      visitors=("UserId", "nunique")).reset_index()
    out = a.merge(g, on="AttractionId", how="left")
    out["visits"] = out["visits"].fillna(0).astype(int)
    out["visitors"] = out["visitors"].fillna(0).astype(int)
    return out


def fmt_int(v):
    return f"{int(round(v)):,}"


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"
