"""Load the saved models and turn form inputs into predictions."""
import joblib
import pandas as pd
import streamlit as st

from utils import data as D
from utils import ml


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    return dict(mode=joblib.load(D.MODELS / "visit_mode_model.joblib"),
                rating=joblib.load(D.MODELS / "rating_model.joblib"),
                rec=joblib.load(D.MODELS / "recommender.joblib"))


def _geo_row(country):
    g = D.geography()
    r = g[g["Country"] == country].iloc[0]
    return r["Continent"], r["Region"]


def _attr_row(attraction):
    a = D.load_attractions()
    return a[a["Attraction"] == attraction].iloc[0]


def predict_visit_mode(country, attraction, month):
    """Probability of each visit mode for a visitor from `country` going to `attraction` in `month` (1 to 12)."""
    continent, region = _geo_row(country)
    a = _attr_row(attraction)
    X = pd.DataFrame([dict(Continent=continent, Region=region, Country=country, Attraction=attraction,
                           AttractionType=a["AttractionType"], AttractionArea=a["AttractionArea"], VisitMonth=month)])
    X = ml.add_month_cycle(X)[ml.CLASS_FEATURES]
    p = load_models()["mode"].predict_proba(X)[0]
    return pd.Series(p, index=ml.MODE_ORDER)


def predict_rating(country, attraction, mode, month, year=2019):
    """Expected rating from the Linear Regression. Year defaults to 2019, the last full year in the data."""
    X = pd.DataFrame([dict(Attraction=attraction, VisitMode=mode, Country=country, VisitYear=year, VisitMonth=month)])
    X = ml.add_month_cycle(X)[ml.REG_FEATURES]
    return float(min(5, max(1, load_models()["rating"].predict(X)[0])))
