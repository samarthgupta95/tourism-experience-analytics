"""Shared modelling helpers.

The notebook (02_modeling.ipynb) and the Streamlit app both import from here, so the model inputs are
built the same way during training and during prediction.
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "models" / "cache"

MODE_ORDER = ["Business", "Couples", "Family", "Friends", "Solo"]
MODE_TO_ID = {m: i for i, m in enumerate(MODE_ORDER)}

# --- feature lists ----------------------------------------------------------------------------
# Visit mode: only things we can know before a trip happens (who the visitor is, where they come from,
# which attraction, which month). Rating and calendar year are deliberately left out.
CLASS_GEO = ["Continent", "Region", "Country"]
CLASS_ATT = ["Attraction", "AttractionType", "AttractionArea"]
CLASS_NUM = ["month_sin", "month_cos"]
CLASS_FEATURES = CLASS_GEO + CLASS_ATT + CLASS_NUM

# Rating: the visit details and attraction (the attraction's dummies carry its average rating)
REG_ATT = ["Attraction", "VisitMode"]
REG_GEO = ["Country"]  # continent and region sit inside country; adding them too makes the coefficients unstable
REG_NUM = ["VisitYear", "month_sin", "month_cos"]
REG_FEATURES = REG_ATT + REG_GEO + REG_NUM


def add_month_cycle(df, col="VisitMonth"):
    """Months are circular (December is next to January), so encode them as a sine and cosine pair."""
    df = df.copy()
    df["month_sin"] = np.sin(2 * np.pi * df[col] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df[col] / 12)
    return df


# --- splitting --------------------------------------------------------------------------------
def three_way_split(df, target="VisitMode", group="UserId", seed=42):
    """64% train, 16% validation, 20% test. No user appears in more than one part, and the visit mode
    mix is kept similar in each part. Returns three arrays of row positions."""
    pos = np.arange(len(df))
    y, g = df[target].values, df[group].values
    rest, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(pos, y, g))
    tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(rest, y[rest], g[rest]))
    return rest[tr], rest[va], test


# --- preprocessing ----------------------------------------------------------------------------
def class_preprocessor():
    """One-hot encode categories and scale the month pair. Countries seen fewer than 150 times are pooled."""
    return ColumnTransformer([
        ("geo", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=150, sparse_output=False), CLASS_GEO),
        ("att", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CLASS_ATT),
        ("time", StandardScaler(), CLASS_NUM),
    ])


def reg_preprocessor(att=REG_ATT, geo=REG_GEO, num=REG_NUM):
    """Same idea for the rating model. The first category of each variable is dropped so the dummies are not
    perfectly collinear (this keeps the linear regression coefficients readable)."""
    steps = []
    if att:
        steps.append(("att", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), list(att)))
    if geo:
        steps.append(("geo", OneHotEncoder(drop="first", handle_unknown="infrequent_if_exist", min_frequency=150,
                                           sparse_output=False), list(geo)))
    if num:
        steps.append(("num", StandardScaler(), list(num)))
    return ColumnTransformer(steps)


def original_feature(name):
    """Map an encoded column name such as 'geo__Country_Australia' back to its source column."""
    body = name.split("__", 1)[1]
    for col in CLASS_GEO + CLASS_ATT + CLASS_NUM + REG_FEATURES:
        if body == col or body.startswith(col + "_"):
            return col
    return body


# --- metrics ----------------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, proba=None):
    m = dict(accuracy=accuracy_score(y_true, y_pred),
             balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
             precision_macro=precision_score(y_true, y_pred, average="macro", zero_division=0),
             recall_macro=recall_score(y_true, y_pred, average="macro", zero_division=0),
             f1_macro=f1_score(y_true, y_pred, average="macro", zero_division=0),
             f1_weighted=f1_score(y_true, y_pred, average="weighted", zero_division=0),
             mcc=matthews_corrcoef(y_true, y_pred))
    if proba is not None:
        m["roc_auc_ovr"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        m["log_loss"] = log_loss(y_true, proba, labels=list(range(len(MODE_ORDER))))
    return m


def regression_metrics(y_true, y_pred, n_features=None):
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    m = dict(r2=r2, mse=mean_squared_error(y_true, y_pred), rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
             mae=mean_absolute_error(y_true, y_pred))
    if n_features is not None and n > n_features + 1:
        m["adj_r2"] = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return m


# --- caching long searches --------------------------------------------------------------------
def fit_or_load(name, search, X, y, groups=None, **fit_params):
    """Run a hyper-parameter search, or load the saved result if it was already run.
    Delete models/cache/ to retrain everything from scratch."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.joblib"
    if path.exists():
        return joblib.load(path)
    t0 = time.time()
    search.fit(X, y, groups=groups, **fit_params)
    out = dict(best_estimator=search.best_estimator_, best_params=search.best_params_,
               best_cv_score=search.best_score_, cv_results=pd.DataFrame(search.cv_results_),
               seconds=time.time() - t0)
    joblib.dump(out, path)
    return out
