"""Build reports/Tourism_Experience_Analytics_Insights_Report.pdf from the clean data and models/metrics.json.

Run from the repository root:  python scripts/make_report.py
Needs matplotlib, seaborn and reportlab (see requirements-dev.txt). Every number in the report is calculated here,
so the report always matches the data and the notebooks.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

TITLE = "Tourism Experience Analytics: Insights Report"
TEAL, AMBER, CORAL, NAVY, PLUM, GREEN, GREY = "#0E7C86", "#F2A93B", "#E4572E", "#17324D", "#7B4B94", "#5BA87A", "#9AA5B1"
HEAD = colors.HexColor("#0B5F66")
INK = colors.HexColor("#1B2B33")
SOFT = colors.HexColor("#EAF5F3")
MODES = ["Couples", "Family", "Friends", "Solo", "Business"]
MODE_COL = {"Couples": TEAL, "Family": AMBER, "Friends": "#4F8FD9", "Solo": PLUM, "Business": CORAL}
AREA_COL = {"Bali": TEAL, "Malang and Bromo": AMBER, "Yogyakarta": CORAL}

# ------------------------------------------------------------------ fonts
FONT, FONT_B, FONT_I = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for base in ("/usr/share/fonts/truetype/liberation", "C:/Windows/Fonts"):
    reg, bold, ita = Path(base) / "LiberationSans-Regular.ttf", Path(base) / "LiberationSans-Bold.ttf", Path(base) / "LiberationSans-Italic.ttf"
    if reg.exists() and bold.exists() and ita.exists():
        pdfmetrics.registerFont(TTFont("Body", str(reg)))
        pdfmetrics.registerFont(TTFont("Body-B", str(bold)))
        pdfmetrics.registerFont(TTFont("Body-I", str(ita)))
        FONT, FONT_B, FONT_I = "Body", "Body-B", "Body-I"
        break

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 9.5, "axes.edgecolor": "#8A99A0", "axes.labelcolor": "#33444C",
                     "xtick.color": "#33444C", "ytick.color": "#33444C", "axes.grid": True, "grid.color": "#E4ECEC", "grid.linewidth": 0.7,
                     "axes.axisbelow": True})

# ------------------------------------------------------------------ data
df = pd.read_csv(ROOT / "data/processed/tourism_clean.csv")
at = pd.read_csv(ROOT / "data/processed/attractions_clean.csv")
us = pd.read_csv(ROOT / "data/processed/users_clean.csv")
M = json.load(open(ROOT / "models/metrics.json"))
REG, CLS, REC = M["regression"], M["classification"], M["recommender"]
N = len(df)
pc = lambda x, d=0: f"{x * 100:.{d}f}%"
tbl_ = lambda rows: {x["index"]: x for x in rows}

u = df.drop_duplicates("UserId")
cs = u[u["Country"] != "Unspecified"]["Country"].value_counts()
area = df.groupby("AttractionArea").agg(v=("Rating", "size"), r=("Rating", "mean"))
a_sorted = at.sort_values("n_visits", ascending=False).reset_index(drop=True)
yr = df.groupby("VisitYear").size()
seg = us["segment"].value_counts(normalize=True)
vis_seg = df.merge(us[["UserId", "segment"]], on="UserId").groupby("segment").size() / N
ct_cont = pd.crosstab(df[df["Continent"] != "Unspecified"]["Continent"], df[df["Continent"] != "Unspecified"]["VisitMode"], normalize="index")[MODES]
mode_share = df["VisitMode"].value_counts(normalize=True)
full = df[df["VisitYear"].between(2013, 2019)]
fam_m = pd.crosstab(full["VisitMonth"], full["VisitMode"], normalize="index")["Family"]
cpl_m = pd.crosstab(full["VisitMonth"], full["VisitMode"], normalize="index")["Couples"]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
corr_pop = stats.spearmanr(a_sorted["n_visits"], a_sorted["avg_rating"])[0]
test_cls = tbl_(CLS["test"])
best = CLS["best_model"]
reg_t = tbl_(REG["test"])
rank_t = tbl_(REC["ranking"])
per = {x["index"]: x for x in CLS["per_class"][best]}
type_tbl = df.groupby("AttractionType").agg(v=("Rating", "size"), r=("Rating", "mean"))
type_tbl = type_tbl[type_tbl["v"] >= 400].sort_values("r")
big_low = a_sorted[a_sorted["n_visits"] >= 500].sort_values("avg_rating").head(4)


def short(n, k=28):
    n = n.split(" - ")[0]
    return n if len(n) <= k else n[:k - 1] + "…"


# ------------------------------------------------------------------ figures
def savefig(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(FIG / name)


def fig_overview():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1, 1.15]})
    top = cs.head(10).iloc[::-1] / len(u) * 100
    ax[0].barh(top.index, top.values, color=TEAL)
    for i, v in enumerate(top.values):
        ax[0].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=7.5)
    ax[0].set_title("Top 10 origin countries (% of visitors)")
    ax[0].set_xlim(0, top.max() * 1.18)
    ax[0].grid(axis="y", visible=False)

    t = a_sorted.head(10)
    cum = t["n_visits"].cumsum() / N * 100
    ax[1].bar(range(10), t["n_visits"] / N * 100, color=[AREA_COL[a] for a in t["AttractionArea"]])
    ax[1].set_xticks(range(10))
    ax[1].set_xticklabels([short(n, 14) for n in t["Attraction"]], rotation=40, ha="right", fontsize=7)
    ax[1].set_ylabel("Share of all visits (%)")
    ax2 = ax[1].twinx()
    ax2.plot(range(10), cum, color=NAVY, marker="o", ms=3.5)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Cumulative share (%)", color=NAVY)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax[1].set_title("Top 10 attractions by share of visits")
    fig.tight_layout()
    return savefig(fig, "fig1_overview.png")


def fig_satisfaction():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.25, 1]})
    s = at[at["n_visits"] >= 30]
    for a, c in AREA_COL.items():
        d = s[s["AttractionArea"] == a]
        ax[0].scatter(d["n_visits"], d["avg_rating"], s=np.sqrt(d["n_visits"]) * 3.2, color=c, alpha=0.8, label=a, edgecolor="white", lw=0.6)
    ax[0].set_xscale("log")
    ax[0].axhline(df["Rating"].mean(), color=GREY, ls="--", lw=1)
    ax[0].text(ax[0].get_xlim()[0] * 1.1, df["Rating"].mean() + 0.02, "overall average", fontsize=7, color="#5C6B72")
    for _, r in pd.concat([s.nlargest(3, "n_visits"), s.nsmallest(3, "avg_rating"), s.nlargest(3, "avg_rating")]).drop_duplicates("Attraction").iterrows():
        ax[0].annotate(short(r["Attraction"], 20), (r["n_visits"], r["avg_rating"]), xytext=(4, 5), textcoords="offset points", fontsize=6.8)
    ax[0].set_xlabel("Visits (log scale)")
    ax[0].set_ylabel("Average rating")
    ax[0].set_title("Popularity and rating are unrelated")
    ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, handletextpad=0.2)
    tt = type_tbl
    ax[1].barh(tt.index, tt["r"], color=[CORAL if v < df["Rating"].mean() else TEAL for v in tt["r"]])
    ax[1].set_xlim(3.2, 4.8)
    ax[1].axvline(df["Rating"].mean(), color=GREY, ls="--", lw=1)
    for i, (v, n) in enumerate(zip(tt["r"], tt["v"])):
        ax[1].text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=7)
    ax[1].set_title("Average rating by attraction type (400+ visits)")
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    return savefig(fig, "fig2_satisfaction.png")


def fig_modes():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.1, 1]})
    c = ct_cont.loc[ct_cont["Couples"].sort_values().index]
    left = np.zeros(len(c))
    for m in MODES:
        ax[0].barh(c.index, c[m] * 100, left=left, color=MODE_COL[m], label=m)
        for i, (v, l) in enumerate(zip(c[m] * 100, left)):
            if v >= 9:
                ax[0].text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color="white" if m in ("Couples", "Solo", "Business") else "#1B2B33")
        left += c[m].values * 100
    ax[0].set_xlim(0, 100)
    ax[0].set_title("Visit mode mix by visitor continent")
    ax[0].legend(ncol=5, frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.1), handlelength=1)
    ax[0].grid(axis="y", visible=False)
    ax[1].plot(range(1, 13), fam_m * 100, color=AMBER, marker="o", ms=4, lw=2, label="Family")
    ax[1].plot(range(1, 13), cpl_m * 100, color=TEAL, marker="o", ms=4, lw=2, label="Couples")
    ax[1].set_xticks(range(1, 13))
    ax[1].set_xticklabels(MON, fontsize=7)
    ax[1].set_ylabel("Share of the month's visits (%)")
    ax[1].set_title("Seasonality of family and couples trips (2013 to 2019)")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    return savefig(fig, "fig3_modes.png")


def fig_models():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"width_ratios": [1.15, 1]})
    names = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
    cols = [TEAL, AMBER, CORAL, NAVY]
    w = 0.2
    for k, n in enumerate(names):
        pcl = {x["index"]: x["f1-score"] for x in CLS["per_class"][n]}
        ax[0].bar(np.arange(5) + (k - 1.5) * w, [pcl[m] for m in ["Business", "Couples", "Family", "Friends", "Solo"]], w, color=cols[k], label=n)
    ax[0].set_xticks(range(5))
    ax[0].set_xticklabels(["Business", "Couples", "Family", "Friends", "Solo"])
    ax[0].set_ylabel("F1 score")
    ax[0].set_title("F1 by visit mode, test set")
    ax[0].legend(frameon=False, fontsize=6.8)
    cm = np.array(CLS["confusion"][best], dtype=float)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    labs = CLS["labels"]
    im = ax[1].imshow(cmn, cmap="GnBu", vmin=0, vmax=0.8)
    ax[1].set_xticks(range(5))
    ax[1].set_xticklabels(labs, rotation=35, ha="right", fontsize=7.5)
    ax[1].set_yticks(range(5))
    ax[1].set_yticklabels(labs, fontsize=7.5)
    for i in range(5):
        for j in range(5):
            ax[1].text(j, i, f"{cmn[i, j]:.0%}", ha="center", va="center", fontsize=7.5, color="white" if cmn[i, j] > 0.45 else "#1B2B33")
    ax[1].set_xlabel("Predicted")
    ax[1].set_ylabel("Actual")
    ax[1].grid(False)
    ax[1].set_title(f"{best} (row %)")
    fig.tight_layout()
    return savefig(fig, "fig4_models.png")


def fig_reg_rec():
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1, 1, 1]})
    lad = pd.DataFrame(REG["ladder"])
    ax[0].barh(lad["features"][::-1], lad["r2"][::-1], color=TEAL)
    for i, v in enumerate(lad["r2"][::-1]):
        ax[0].text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax[0].set_xlim(0, lad["r2"].max() * 1.35)
    ax[0].set_title("Rating model: validation R²")
    ax[0].grid(axis="y", visible=False)
    order = ["Random", "Popularity", "Content-based", "Item-based CF"]
    ax[1].barh(order, [rank_t[o]["hit_rate@5"] * 100 for o in order], color=[GREY, AMBER, PLUM, TEAL])
    for i, o in enumerate(order):
        ax[1].text(rank_t[o]["hit_rate@5"] * 100 + 1, i, f"{rank_t[o]['hit_rate@5']:.1%}", va="center", fontsize=7.5)
    ax[1].set_xlim(0, 100)
    ax[1].set_title("Recommender: hit rate@5 (%)")
    ax[1].grid(axis="y", visible=False)
    pa = pd.DataFrame(REG["predicted_by_attraction"])
    pa = pa[pa["visits"] >= 30]
    ax[2].scatter(pa["predicted"], pa["actual"], s=np.sqrt(pa["visits"]) * 6, color=AMBER, edgecolor="white", alpha=0.9)
    lo, hi = min(pa["predicted"].min(), pa["actual"].min()) - 0.05, max(pa["predicted"].max(), pa["actual"].max()) + 0.05
    ax[2].plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=1)
    ax[2].set_xlabel("Predicted (average)")
    ax[2].set_ylabel("Actual (average)")
    ax[2].set_title("Test set, by attraction")
    fig.tight_layout()
    return savefig(fig, "fig5_reg_rec.png")


figs = [fig_overview(), fig_satisfaction(), fig_modes(), fig_models(), fig_reg_rec()]

# ------------------------------------------------------------------ styles and helpers
S = lambda name, **kw: ParagraphStyle(name, fontName=kw.pop("fontName", FONT), **kw)
body = S("body", fontSize=9.4, leading=13.0, textColor=INK, spaceAfter=5, alignment=TA_LEFT)
h1 = S("h1", fontName=FONT_B, fontSize=19, leading=23, textColor=HEAD, spaceAfter=4)
sub = S("sub", fontSize=8.6, leading=12, textColor=colors.HexColor("#5C6B72"), spaceAfter=10)
h2 = S("h2", fontName=FONT_B, fontSize=12.5, leading=16, textColor=HEAD, spaceBefore=10, spaceAfter=4)
h3 = S("h3", fontName=FONT_B, fontSize=10.2, leading=13, textColor=INK, spaceBefore=5, spaceAfter=2)
cap = S("cap", fontName=FONT_I, fontSize=8, leading=10.5, textColor=colors.HexColor("#5C6B72"), spaceAfter=7)
bul = S("bul", fontSize=9.6, leading=13.4, textColor=INK, leftIndent=14, bulletIndent=3, spaceAfter=2.5)
num = S("num", fontSize=9.6, leading=13.6, textColor=INK, leftIndent=16, bulletIndent=0, spaceAfter=4)
tcell = S("tc", fontSize=8.3, leading=10.4, textColor=INK)
tcellb = S("tcb", fontName=FONT_B, fontSize=8.3, leading=10.4, textColor=colors.white)
tbl_title = S("tt", fontName=FONT_B, fontSize=8.6, leading=11, textColor=INK, spaceBefore=4, spaceAfter=3)
small = S("small", fontSize=8.2, leading=11, textColor=colors.HexColor("#5C6B72"))


def P(t, st=body):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, bul, bulletText="•") for t in items]


def numbered(items):
    return [Paragraph(t, num, bulletText=f"{i}.") for i, t in enumerate(items, 1)]


def table(data, widths, title=None, align_right_from=1):
    rows = [[Paragraph(str(c), tcellb) for c in data[0]]] + [[Paragraph(str(c), tcell) for c in r] for r in data[1:]]
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0C2A2F")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 5),
          ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5E3E1"))]
    for i in range(1, len(rows)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), SOFT))
    t.setStyle(TableStyle(st))
    return ([Paragraph(title, tbl_title)] if title else []) + [t, Spacer(1, 7)]


def figure(path, caption, width=6.6 * inch):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return [Image(path, width=width, height=width * h / w), Paragraph(caption, cap)]


class Numbered(canvas.Canvas):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            w, h = A4
            self.setFillColor(HEAD)
            self.rect(0, h - 0.16 * inch, w, 0.16 * inch, stroke=0, fill=1)
            self.setStrokeColor(colors.HexColor("#CFE0DE"))
            self.setLineWidth(0.6)
            self.line(0.75 * inch, 0.62 * inch, w - 0.75 * inch, 0.62 * inch)
            self.setFont(FONT, 7.8)
            self.setFillColor(colors.HexColor("#5C6B72"))
            self.drawString(0.75 * inch, 0.42 * inch, TITLE)
            self.drawRightString(w - 0.75 * inch, 0.42 * inch, f"Page {self._pageNumber} of {total}")
            super().showPage()
        super().save()


# ------------------------------------------------------------------ numbers used in the text
cls_t = test_cls[best]
base_t = test_cls["Baseline: always Couples"]
r_lr = reg_t["Linear Regression"]
r_att = reg_t["Attraction average (baseline)"]
r_glob = reg_t["Overall average (baseline)"]
top3 = a_sorted["n_visits"].head(3).sum() / N
fam_peak = fam_m.sort_values(ascending=False).head(2)
n_small = int((at["n_visits"] < 100).sum())
eu_c = ct_cont.loc["Europe", "Couples"]
oc_f = ct_cont.loc["Australia & Oceania", "Family"]
as_f = ct_cont.loc["Asia", "Family"]
uk_c = df[df["Country"] == "United Kingdom"]["VisitMode"].value_counts(normalize=True)["Couples"]
wp_f = df[df["AttractionType"] == "Water Parks"]["VisitMode"].value_counts(normalize=True)["Family"]
bl = big_low.iloc[0]
cv_att = None
ct_a = pd.crosstab(df["Attraction"], df["VisitMode"])
cv_att = np.sqrt(stats.chi2_contingency(ct_a)[0] / (ct_a.values.sum() * (min(ct_a.shape) - 1)))
g_ = df.groupby("AttractionId")["Rating"]
eta2 = (g_.size() * (g_.mean() - df["Rating"].mean()) ** 2).sum() / ((df["Rating"] - df["Rating"].mean()) ** 2).sum()

# ------------------------------------------------------------------ document
doc = SimpleDocTemplate(str(OUT / "Tourism_Experience_Analytics_Insights_Report.pdf"), pagesize=A4, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.62 * inch, bottomMargin=0.85 * inch, title=TITLE, author="Samarth Gupta")
E = []
E += [P("Tourism Experience Analytics: Insights Report", h1),
      P(f"Samarth Gupta | Tourism dataset, 2013 to 2022, {N:,} visits to 30 attractions in Indonesia | Python, scikit-learn, XGBoost and Streamlit", sub)]

E += [P("The report in four lines", h2)]
E += numbered([
    f"<b>The data is about Bali, and a few places carry it.</b> Bali takes {pc(area.loc['Bali', 'v'] / N, 1)} of visits, and the top three attractions take {pc(top3)}. "
    f"Popularity and rating are unrelated ({corr_pop:+.2f}), and the busy attraction {short(bl['Attraction'])} has the lowest rating ({bl['avg_rating']:.2f}).",
    f"<b>How people travel depends on where they are from and what they visit.</b> Europeans come as couples ({pc(eu_c)}), visitors from Australia and Oceania as families ({pc(oc_f)}). "
    f"Family trips peak in {MON[fam_peak.index[0] - 1]} and {MON[fam_peak.index[1] - 1]}. The links are weak.",
    f"<b>The models beat guessing, but not by a lot.</b> The visit mode model reaches {pc(cls_t['accuracy'], 1)} accuracy against {pc(base_t['accuracy'], 1)} for always guessing Couples. "
    f"Ratings can barely be predicted (R² {r_lr['r2']:.2f}). Collaborative filtering puts a liked attraction in the top 5 for {pc(rank_t['Item-based CF']['hit_rate@5'])} of visitors, popularity for {pc(rank_t['Popularity']['hit_rate@5'])}.",
    "<b>Treat the results with care.</b> There are 30 attractions in three areas, most visitors came once, ratings are skewed high, Solo and Business trips cannot be predicted, "
    "and the source tables needed repair. The limits section says what each means.",
])

E += [P("Objective", h2),
      P("The goal of this project is to understand how visitors experience attractions in Indonesia, using a tourism dataset of visits, ratings and visitor origins. "
        "Python prepares the data and trains three kinds of model, and a seven-page Streamlit app presents the results. The work moves in three steps:"),
      *bullets(["<b>Clean and explore:</b> repair the source tables, then study who visits, what they visit, how they rate it and how they travel.",
                "<b>Predict and recommend:</b> predict the rating of a visit (Linear Regression), the visit mode (Logistic Regression, Decision Tree, Random Forest, XGBoost) and suggest attractions to visitors.",
                "<b>Question the result:</b> compare every model with a simple baseline, and say plainly what the data cannot support."]),
      P("The third step mattered most. A model that scores 47% looks weak until you know that always guessing the most common answer scores 41%.")]

E += [P("Problem statement", h2),
      P("Tourism boards and operators want to know which attractions disappoint, who their visitors are and how to match visitors with the right places. This project asks two questions:"),
      *numbered(["How are visits, ratings and visit modes distributed, and where does satisfaction fall short?",
                 "How much of a visit's rating, visit mode or next attraction can be predicted from what we know about the visitor and the attraction?"]),
      P("I fixed the definitions up front. A visit is one rated record of a visitor at an attraction. Visit mode is Business, Couples, Family, Friends or Solo. "
        "A rating of 4 or 5 counts as liked. Models are scored on visitors they have never seen: the data is split 64% train, 16% validation and 20% test by visitor, "
        "so nobody appears in two parts.")]

E += [P("Methodology", h2),
      P(f"<b>Data.</b> Nine tables: {N + 3722:,} raw visits, {len(us):,} visitors, 30 attractions, and lookups for mode, type, continent, region, country and city. "
        "<b>Cleaning.</b> I removed 3,722 exact duplicate visits (7.0%), replaced the attraction locations (see Challenges), standardised country names, labelled placeholder values "
        "and built one consolidated table with a proper date column. <b>Features.</b> Visit mode uses visitor continent, region and country, the attraction, its type and area, and the month as a sine and cosine pair. "
        "Rating uses the attraction, visit mode, visitor country, year and month. Categories are one-hot encoded inside each model pipeline and rare countries are pooled."),
      P("<b>Models and evaluation.</b> Each task is compared with a baseline: the average rating, the most common visit mode, and plain popularity. Classifiers are tuned with a random search "
        "and 3-fold cross-validation inside the training set, scored on macro F1, then refit on train plus validation and scored once on the test set. Class weights (square-root balancing) stop the model from "
        "ignoring small classes without wrecking accuracy. For recommendation I hide one liked attraction per visitor and check whether each method brings it back in its top 5."),
      P("<b>App.</b> A seven-page Streamlit app covers exploration, attractions, visit modes, a visit mode predictor, a recommender, model performance and the findings. "
        "The findings page recalculates every figure from the full data each time it loads.")]

E += [P("Challenges", h2),
      *numbered([
          "<b>The attractions were placed on the wrong continent.</b> The item table links all 30 attractions to cities in Cameroon and Chad, but they are in Bali, East Java and Yogyakarta. "
          "I replaced the location with the real area, and added approximate map positions for display only.",
          "<b>The city table contradicts the visitor table.</b> For 18% of visitors the city's country differs from the visitor's own country. I trusted the visitor's country, region and continent, "
          "kept city as a display label, and never used it as a feature.",
          f"<b>Duplicates and placeholders.</b> 7.0% of visits were exact duplicates. Some countries were really continents, some regions were missing, and spellings varied.",
          f"<b>Most visitors came once.</b> {pc(seg['One-time'])} of visitors have a single visit, so a visitor's own history cannot be a feature for most people and collaborative filtering has little to learn from.",
          "<b>Imbalanced visit modes.</b> Business is 1% of visits and Solo 8%. Without weights the models predict Couples and Family almost every time. Full balancing fixes that but pushes accuracy below the baseline, "
          "so I used a middle setting."]),
      ]

E += [P("Insights", h2), P("Who visits, and where they go", h3),
      P(f"The dataset holds {N:,} visits by {len(u):,} visitors from {cs.size} countries. Asia and Australia and Oceania each send about 29% of visitors, Europe 25% and America 15%. "
        f"<b>{cs.index[0]}</b> alone sends {pc(cs.iloc[0] / len(u))}, and the top five countries ({', '.join(cs.index[:5])}) send {pc(cs.head(5).sum() / len(u))}. "
        f"Visits are even more concentrated than visitors: {a_sorted.loc[0, 'Attraction']} takes {pc(a_sorted.loc[0, 'n_visits'] / N)} of visits and {n_small} of the 30 attractions have under 100 visits (Figure 1)."),
      *figure(figures_path := figs[0], "Figure 1. Left: top origin countries as a share of visitors. Right: the ten most visited attractions, coloured by area (teal Bali, amber Malang and Bromo, coral Yogyakarta), with the cumulative share of visits."),
      P("Popular is not the same as liked", h3),
      P(f"Across the 30 attractions the rank correlation between visits and average rating is {corr_pop:+.2f}, which is no relationship at all. "
        f"The attractions with the most visits and the lowest ratings are " + ", ".join(f"<b>{short(r['Attraction'])}</b> ({r['avg_rating']:.2f}, {int(r['n_visits']):,} visits)" for _, r in big_low.head(3).iterrows()) + ". "
        f"By type, {type_tbl.index[-1].lower()} score highest ({type_tbl['r'].iloc[-1]:.2f}) and {type_tbl.index[0].lower()} lowest ({type_tbl['r'].iloc[0]:.2f}). Beaches average {type_tbl.loc['Beaches', 'r']:.2f}, below the overall {df['Rating'].mean():.2f} (Figure 2)."),
      *figure(figs[1], "Figure 2. Left: visits against average rating for attractions with 30+ visits, bubble size is visits. Right: average rating by attraction type, coral bars are below the overall average."),
      ]

top_tbl = [["Attraction", "Area", "Visits", "Avg rating", "Main mode"]]
for _, r in a_sorted.head(6).iterrows():
    top_tbl.append([short(r["Attraction"], 34), r["AttractionArea"], f"{int(r['n_visits']):,}", f"{r['avg_rating']:.2f}", r["top_mode"]])
for _, r in at[~at["AttractionId"].isin(a_sorted.head(6)["AttractionId"])].sort_values("avg_rating", ascending=False).query("n_visits >= 80").head(3).iterrows():
    top_tbl.append([short(r["Attraction"], 34) + " *", r["AttractionArea"], f"{int(r['n_visits']):,}", f"{r['avg_rating']:.2f}", r["top_mode"]])
E += table(top_tbl, [2.35 * inch, 1.3 * inch, 0.75 * inch, 0.85 * inch, 0.9 * inch], "Table 1. The six most visited attractions, and three of the best rated with 80+ visits (marked *)")
E += [P("Two readings follow. The most visited places are mostly in Bali and rated close to or below average, while the best rated places are in East Java and Yogyakarta and have few visits. "
        "Visitors who find the lesser known places tend to love them, but the volumes are small, so those averages could move.")]

E += [P("How people travel", h3),
      P(f"Couples are {pc(mode_share['Couples'])} of visits, Family {pc(mode_share['Family'])}, Friends {pc(mode_share['Friends'])}, Solo {pc(mode_share['Solo'])} and Business only {pc(mode_share['Business'], 1)}. "
        f"Europeans lean to couples ({pc(eu_c)}, {pc(uk_c)} for the United Kingdom), visitors from Australia and Oceania to families ({pc(oc_f)}) and Asian visitors travel as families more than most ({pc(as_f)}). "
        f"Water parks are {pc(wp_f)} family. Family trips peak in {MON[fam_peak.index[0] - 1]} ({pc(fam_peak.iloc[0])}) and {MON[fam_peak.index[1] - 1]} ({pc(fam_peak.iloc[1])}), which fits school holidays in the largest source markets (Figure 3)."),
      *figure(figs[2], "Figure 3. Left: share of each visit mode by visitor continent. Right: share of family and couples trips by month, 2013 to 2019 (later years have too few visits)."),
      P(f"These links are real but weak. The strongest association with visit mode, the attraction itself, has a Cramer's V of only {cv_att:.2f} (0 is no link, 1 is perfect). "
        "That caps what any model can do.")]

E += [P("What the models can and cannot do", h3), P("Rating (Linear Regression)", h3)]
reg_rows = [["Model", "R²", "RMSE", "MAE"],
            ["Overall average (baseline)", f"{r_glob['r2']:.3f}", f"{r_glob['rmse']:.3f}", f"{r_glob['mae']:.3f}"],
            ["Attraction average (baseline)", f"{r_att['r2']:.3f}", f"{r_att['rmse']:.3f}", f"{r_att['mae']:.3f}"],
            ["Linear Regression", f"{r_lr['r2']:.3f}", f"{r_lr['rmse']:.3f}", f"{r_lr['mae']:.3f}"]]
E += table(reg_rows, [2.9 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch], "Table 2. Rating prediction, test set")
E += [P(f"The model explains {pc(r_lr['r2'], 1)} of rating variation. Knowing only the attraction gets {pc(r_att['r2'], 1)}, and the attraction explains {pc(eta2, 1)} of the variance in total, so there is almost nothing left to find. "
        f"Visit mode adds nothing, visitor country adds a little and month and year add almost nothing. {pc(REG['residual_within_1'])} of predictions are within a star, but mostly because {pc((df['Rating'] >= 4).mean())} of ratings are 4 or 5. "
        "Predictions never fall below about 3, so the model cannot spot an unhappy visitor. What decides a rating is the place, not the person."),
      P("Visit mode (classification)", h3)]
cls_rows = [["Model", "Accuracy", "Macro F1", "ROC-AUC", "MCC"]]
for n in ["Baseline: always Couples", "Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]:
    x = test_cls[n]
    cls_rows.append([n + (" (best)" if n == best else ""), f"{x['accuracy']:.3f}", f"{x['f1_macro']:.3f}", "n/a" if n.startswith("Baseline") else f"{x['roc_auc_ovr']:.3f}", f"{x['mcc']:.3f}"])
E += table(cls_rows, [2.5 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 0.9 * inch], "Table 3. Visit mode prediction, test set (tuned models, refit on train plus validation)")
E += [P(f"All four models beat the baseline by a similar margin: accuracy {pc(min(test_cls[n]['accuracy'] for n in ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']), 1)} to {pc(max(test_cls[n]['accuracy'] for n in ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost']), 1)} against {pc(base_t['accuracy'], 1)}, and macro F1 around 0.28 to 0.29 against {base_t['f1_macro']:.2f}. "
        f"{best} was chosen on validation macro F1, but a plain Logistic Regression is nearly as good, so the limit is the information in the data, not the algorithm. "
        f"Tuning mostly cured overfitting: the default Decision Tree and Random Forest fell below the baseline on accuracy. By mode, Couples are found well ({pc(per['Couples']['recall'])} recall) and Family reasonably (F1 {per['Family']['f1-score']:.2f}), "
        f"Friends and Solo poorly ({pc(per['Friends']['recall'])} and {pc(per['Solo']['recall'])} recall), and Business essentially not at all ({pc(per['Business']['recall'])} recall, {pc(per['Business']['precision'])} precision). Most Solo, Friends and many Family visits are predicted as Couples (Figure 4)."),
      *figure(figs[3], "Figure 4. Left: F1 score by visit mode for each model on the test set. Right: the best model's confusion matrix, each row showing how the visits of one actual mode were predicted."),
      P("Recommendation", h3)]
rec_rows = [["Method", "Hit rate@5", "MAP@5", "NDCG@5", "Hit rate@10"]]
for n in ["Random", "Popularity", "Content-based", "Item-based CF"]:
    x = rank_t[n]
    rec_rows.append([n, pc(x["hit_rate@5"], 1), f"{x['map@5']:.3f}", f"{x['ndcg@5']:.3f}", pc(x["hit_rate@10"], 1)])
E += table(rec_rows, [2.2 * inch, 1.1 * inch, 1.0 * inch, 1.0 * inch, 1.1 * inch], f"Table 4. Recommendation methods on {REC['n_cases']:,} hidden-attraction cases, test set")
rm = REC["rmse"]
E += [P(f"Item-based collaborative filtering is the best method, but it only edges out plain popularity ({pc(rank_t['Item-based CF']['hit_rate@5'], 1)} against {pc(rank_t['Popularity']['hit_rate@5'], 1)}, with {pc(rank_t['Random']['hit_rate@5'], 1)} for a random list). "
        f"Popularity is hard to beat because three attractions hold {pc(top3)} of visits. Content-based suggestions (same type and area) hit {pc(rank_t['Content-based']['hit_rate@5'], 1)}, so they suit a 'more like this' list, not top picks. "
        f"Predicting a visitor's rating from their other ratings gives an RMSE of {rm['Item-based CF']:.3f} against {rm['Attraction average']:.3f} for the attraction's average. For brand-new visitors, using their continent and travel mode lifts the top 5 hit rate from "
        f"{pc(REC['cold_start']['Same top 5 for everyone (popularity)'], 1)} to {pc(REC['cold_start']['Top 5 for continent and visit mode'], 1)}. Only {pc(REC['matrix_density'], 1)} of the visitor and attraction matrix is filled (Figure 5)."),
      *figure(figs[4], "Figure 5. Left: validation R² as feature groups are added to the rating model. Middle: how often each method brings back a hidden liked attraction in its top 5. Right: predicted against actual average rating by attraction.")]

E += [P("What this means", h2),
      P("Visitors to these attractions are concentrated in a few places and a few source markets. Where they go matters far more for their rating than who they are, and who they are only loosely signals how they travel. "
        "The structure is real. What is not proven is why Kuta Beach is rated low, why family travel peaks when it does, or whether any of this holds outside Indonesia and after 2019.")]

E += [P("Recommendations", h2)]
sm = at[(at["n_visits"] >= 80) & (at["n_visits"] < 600) & (at["avg_rating"] >= 4.4)].sort_values("avg_rating", ascending=False)
E += numbered([
    f"<b>Fix expectations at busy, low-rated attractions first.</b> {short(bl['Attraction'])} has {int(bl['n_visits']):,} visits and a {bl['avg_rating']:.2f} average, against {df['Rating'].mean():.2f} overall. "
    f"The same holds for {', '.join(short(r['Attraction']) for _, r in big_low.iloc[1:3].iterrows())}. Success measure: their average rating moves toward the overall average. [Data-backed]",
    f"<b>Market family packages around {MON[fam_peak.index[0] - 1]} and {MON[fam_peak.index[1] - 1]}.</b> Family share peaks at {pc(fam_peak.iloc[0])} and {pc(fam_peak.iloc[1])}, against {pc((df['VisitMode'] == 'Family').mean())} on average, and water parks are {pc(wp_f)} family. [Data-backed]",
    f"<b>Target couples from Europe and families from Australia.</b> {pc(eu_c)} of European visits are couples and {pc(oc_f)} of visits from Australia and Oceania are families. [Data-backed]",
    "<b>Give the well-rated, little-visited attractions more exposure.</b> " + ", ".join(f"{short(r['Attraction'])} ({r['avg_rating']:.2f}, {int(r['n_visits'])} visits)" for _, r in sm.head(3).iterrows()) +
    " are rated high but rarely visited. Awareness may be the bottleneck. Volumes are small, so test with a pilot. [Reasoned, not measured]",
    "<b>Start with simple recommendations.</b> A 'popular with visitors like you' list gets nearly all of the value today. Add personalisation when there is a wider catalogue and more repeat visitors. [Reasoned, not measured]",
    "<b>Collect reasons and demographics.</b> Review text or a short exit survey would explain low ratings, and age, party size and trip length would make visit mode far easier to predict. [Data gap]",
    f"<b>Refresh the data and widen the catalogue.</b> Only {pc(yr[yr.index >= 2020].sum() / N, 1)} of visits are from 2020 onward and there are just 30 attractions. [Data gap]"])
E += [Paragraph("Each recommendation is tagged by how far the data supports it. Data-backed means the analysis measures the thing the advice rests on. Reasoned means it follows logically but nothing here tests it. "
                "Data gap means the answer needs fields this dataset does not contain.", cap)]

E += [P("Limitations and biases", h2),
      *bullets([
          f"<b>This is Indonesia, not world tourism.</b> There are 30 attractions in three areas and {pc(area.loc['Bali', 'v'] / N, 1)} of visits are in Bali.",
          "<b>Visits are reviews, not tourists.</b> There is no spend, party size, trip length or revenue, and people who leave ratings may not be typical.",
          f"<b>Small attractions have unreliable averages.</b> {n_small} attractions have under 100 visits, the smallest {int(at['n_visits'].min())}.",
          f"<b>The time coverage is lopsided.</b> Visits peak in {int(yr.idxmax())} and 2020 to 2022 hold {pc(yr[yr.index >= 2020].sum() / N, 1)} of the data (2022 ends in October). Nothing here describes travel after the pandemic.",
          f"<b>Ratings are skewed high.</b> {pc((df['Rating'] >= 4).mean())} are 4 or 5 stars, which leaves little to predict.",
          "<b>Visit mode is a self-reported label</b> and only loosely predictable. Business is 1% of visits and Solo is hard to separate, so those predictions should not be used.",
          "<b>The recommender mostly reflects popularity.</b> The test measures what people visited, not what they would have enjoyed.",
          "<b>Source tables needed repair.</b> Duplicates were removed, attraction areas were corrected by me, map positions are approximate and the city table was not used.",
          "<b>No demographics.</b> Segments are rules based on visit count, not on who people are.",
          "<b>One split.</b> All scores come from a single 64/16/20 split by visitor. Another split would move them slightly.",
          "<b>Patterns, not causes.</b> Every explanation here is a reading of the numbers. Nothing was tested with an experiment."])]

E += [P("Conclusion", h2),
      P(f"Visitors to Bali, East Java and Yogyakarta rate their experiences highly on average ({df['Rating'].mean():.2f}), but a few attractions carry most of the traffic and some of the busiest ones, Kuta Beach above all, "
        "disappoint. The models show how much is knowable from the data. Visit mode can be told apart a little better than chance for couples and families, ratings depend almost entirely on the place, "
        "and personalised recommendations add a small edge over popularity.")
      , P("The habit this project supports is to put every model next to its baseline and every result next to its limits. What the data does support is narrower and more useful: "
          "fix the busy attractions that underdeliver, match family offers to the school holiday months, and collect the demographic and review data that would let the next version answer what this one could not.")]

doc.build(E, canvasmaker=Numbered)
print("Report written:", OUT / "Tourism_Experience_Analytics_Insights_Report.pdf")
