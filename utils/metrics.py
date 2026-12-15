"""KPI helpers shared by the pages."""
import numpy as np

from utils import data as D
from utils import theme as T


def totals(df):
    n = len(df)
    return dict(visits=n, visitors=df["UserId"].nunique(),
                countries=df.loc[df["Country"] != "Unspecified", "Country"].nunique(),
                avg_rating=df["Rating"].mean() if n else np.nan,
                top_share=(df["Rating"] >= 4).mean() if n else np.nan)


def kpi_items(year, continent, mode):
    cur = totals(D.filtered(year, continent, mode))
    prev = None
    if year != D.ALL_YEARS and (year - 1) in D.years():
        prev = totals(D.filtered(year - 1, continent, mode))
    hint = D.period_label(year)
    spec = [("visits", "Visits", "pin", T.TEAL, 0, "", 1), ("visitors", "Distinct visitors", "users", T.TEAL, 0, "", 1),
            ("countries", "Origin countries", "globe", T.TEAL, 0, "", 1),
            ("avg_rating", "Average rating", "star", T.AMBER, 2, "", 1),
            ("top_share", "4 and 5 star ratings", "target", T.AMBER, 1, "%", 100)]
    items = []
    for key, label, icon, accent, dec, suf, mult in spec:
        v = cur[key]
        item = dict(icon=icon, label=label, prefix="", value=float(v * mult) if not np.isnan(v) else float("nan"),
                    decimals=dec, suffix=suf, accent=accent, hint=hint)
        if prev is not None and key in ("visits", "avg_rating") and prev[key] and not np.isnan(prev[key]):
            ch = cur[key] / prev[key] - 1
            item["delta"] = f"{'▲' if ch >= 0 else '▼'} {abs(ch) * 100:,.1f}% vs {year - 1}"
            item["delta_good"] = ch >= 0
        items.append(item)
    return items
