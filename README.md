# Tourism Experience Analytics

An end-to-end analytics project on 49,208 rated visits to 30 attractions in Indonesia (Bali, Malang and Bromo, Yogyakarta), 2013 to 2022. It cleans nine raw tables, explores who visits and how they rate it, builds a rating model, a visit mode classifier and an attraction recommender, and presents everything in a seven-page Streamlit app. It answers one question: **what can this data honestly tell a tourism business about its visitors, and what can it not?**

**Live dashboard:** [_click here to access the live dashboard!_](https://tourism-experience-analytics-pro.streamlit.app/)

---

## Project overview

The dataset records one row per visit: who the visitor is and where they come from, which attraction they visited, in what month, how they travelled (Business, Couples, Family, Friends or Solo) and the rating they gave from 1 to 5. This project repairs the source tables, builds one clean dataset and uses it three ways:

- **Regression:** predict the rating of a visit with Linear Regression.
- **Classification:** predict the visit mode with Logistic Regression, Decision Tree, Random Forest and XGBoost.
- **Recommendation:** suggest attractions with popularity, item-based collaborative filtering, content-based filtering and a segment-based method for brand-new visitors.

A deliberate part of the project is honesty about the data. Every model is scored against a simple baseline on visitors it has never seen. The models beat their baselines, but not by much, and the Findings page says so next to the results. One attraction table placed Bali in Cameroon, so the cleaning notebook documents how that and the other source problems were fixed.

## Repository structure

```
tourism-experience-analytics/
├── README.md
├── app.py                          Entry point: navigation, theme, sidebar filters for every page
├── requirements.txt
├── requirements-dev.txt            Only needed to re-run the notebooks or rebuild the report
├── .streamlit/
│   └── config.toml                 Dark lagoon theme
├── assets/
│   ├── favicon.png                 Favicon
│   └── logo_pill.png               Logo used in the sidebar
├── data/
│   ├── raw/                        The nine original Excel tables
│   └── processed/
│       ├── tourism_clean.csv       One row per visit, fully joined and cleaned
│       ├── users_clean.csv         One row per visitor, with visit counts and segment
│       ├── attractions_clean.csv   One row per attraction, with corrected area and stats
│       └── country_lookup.csv      Country names with map codes
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb  Audit, cleaning, feature building, exploratory analysis
│   └── 02_modeling.ipynb           Regression, classification, recommender, evaluation
├── models/
│   ├── visit_mode_model.joblib     Tuned XGBoost classifier
│   ├── rating_model.joblib         Linear Regression
│   ├── recommender.joblib          Recommender (similarities, segment tables)
│   └── metrics.json                Every score shown in the app and the report
├── views/                          One file per dashboard page
│   ├── 1_Explore_Data.py
│   ├── 2_Attractions.py
│   ├── 3_Visitors_and_Visit_Modes.py
│   ├── 4_Predict_Visit_Mode.py
│   ├── 5_Recommendations.py
│   ├── 6_Model_Performance.py
│   └── 7_Findings_and_Recommendations.py
├── utils/
│   ├── data.py                     Loading, filtering, shared helpers
│   ├── ml.py                       Feature lists, preprocessing, the 64/16/20 split, metrics
│   ├── recommender.py              The recommender and its evaluation code
│   ├── models.py                   Loads the saved models and runs predictions
│   ├── maps.py                     World map of visitor origin, attractions map
│   ├── theme.py                    Colours, CSS, animated KPI cards, chart styling
│   ├── filters.py                  Global filters and the clear button
│   ├── metrics.py                  KPI calculations
│   └── insights.py                 Numbers behind the Findings page
├── scripts/
│   └── make_report.py              Builds the PDF report from the data and metrics.json
└── reports/
    ├── Tourism_Experience_Analytics_Insights_Report.pdf
    └── figures/                    Charts used in the report
```

## Business questions

1. Where do visitors come from, which attractions do they choose, and how concentrated is the traffic?
2. Which attractions are well liked, and which busy ones disappoint?
3. How do people travel (couples, family, friends, solo, business), and how does that change with origin, attraction and season?
4. How much of a visit's rating or visit mode can be predicted, and how much better is that than guessing?
5. Which attractions should be suggested to a new visitor, and to a returning one?
6. What can this data not tell us?

## Dataset

| Item | Detail |
|---|---|
| Source | Tourism dataset of nine Excel tables, kept unchanged in `data/raw/` |
| Period | January 2013 to October 2022 |
| Visitors | 33,530 visitors from 151 countries (plus a few with an unspecified origin) |
| Attractions | 30, in Bali (10), Malang and Bromo (10) and Yogyakarta (10) |
| Visit modes | Couples, Family, Friends, Solo, Business |

| File | Grain | Rows |
|---|---|---|
| `Transaction.xlsx` | one visit | 52,930 (49,208 after removing duplicates) |
| `User.xlsx` | one visitor | 33,530 |
| `Item.xlsx` | one attraction | 30 |
| `City.xlsx`, `Country.xlsx`, `Region.xlsx`, `Continent.xlsx` | location lookups | 9,143, 165, 22, 6 |
| `Type.xlsx`, `Mode.xlsx` | attraction type and visit mode lookups | 17, 6 |

**What the cleaning does** (see `notebooks/01_preprocessing_eda.ipynb`):

- Removes 3,722 exact duplicate visits (7.0%).
- Replaces the attraction locations. The raw item table links all 30 attractions to cities in Cameroon and Chad, but they are in Indonesia, so each is assigned its real area. Map positions are approximate and used only for display.
- Uses the visitor table's own continent, region and country, because the city table's country contradicts it for 18% of visitors. City is kept as a label and is never a model feature.
- Standardises country names, labels placeholder values ("Asia" and "Europe" listed as countries, missing regions, dash cities) as Unspecified or Unknown, and builds a proper visit date.
- Builds visitor profiles (visit count, average rating, main mode, a one-time, repeat or frequent segment) and attraction profiles.

## Deliverables and workflow

| # | Deliverable | Tool | Location |
|---|---|---|---|
| 1 | Cleaned dataset and EDA | Python (pandas, seaborn) | `notebooks/01_preprocessing_eda.ipynb`, `data/processed/` |
| 2 | Rating, visit mode and recommendation models | scikit-learn, XGBoost | `notebooks/02_modeling.ipynb`, `models/`, `utils/ml.py`, `utils/recommender.py` |
| 3 | Seven-page interactive app | Streamlit, Plotly | `app.py`, `views/` |
| 4 | Executive summary report (PDF) | reportlab, matplotlib | `reports/`, `scripts/make_report.py` |

```
Nine raw tables -> notebook 1 (audit, clean, engineer, explore) -> four clean CSVs
                                                                      |
                                    notebook 2 (split 64/16/20 by visitor, baselines, tuning, evaluation)
                                                                      |
                                              models/*.joblib + metrics.json
                                                                      |
                                    Streamlit app (pages 1 to 3 explore, 4 to 5 use the models, 6 to 7 explain them)
```

**How the models are built and scored**

- One split for everything: 64% train, 16% validation, 20% test, made by visitor so nobody appears in two parts, with the visit mode mix kept equal in each.
- Every model is compared with a baseline: the average rating, always guessing Couples, plain popularity.
- Classifiers are tuned with a random search and 3-fold cross-validation inside the training set (macro F1), chosen on validation, refit on train plus validation and scored once on the test set.
- Class weights (square-root balancing) stop the classifiers from ignoring Solo and Business without pushing accuracy below the baseline.
- The recommender is scored by hiding one liked attraction per visitor and checking whether each method brings it back in its top 5.

## Key findings snapshot

These figures come from the full dataset and the saved test-set scores. The Findings page recalculates them each time it loads.

| Area | Finding |
|---|---|
| Concentration | Bali takes 87.5% of visits. One attraction (Sacred Monkey Forest Sanctuary) holds 25% and the top three hold 49%. Nine of the 30 attractions have under 100 visits. |
| Satisfaction | Popularity and rating are unrelated (correlation -0.01). Kuta Beach has 2,641 visits and the lowest average rating, 3.41, against 4.16 overall. Water parks (4.65) score high, beaches (3.84) and historic sites (3.50) low. |
| Source markets | Australia sends 26% of visitors. Australia, the United Kingdom, the United States, Indonesia and Singapore together send 64%. Africa is under 2%. |
| Visit mode | Couples 41%, Family 29%, Friends 21%, Solo 8%, Business 1%. Europeans travel as couples (52%), visitors from Australia and Oceania as families (39%). Water parks are 61% family. Family trips peak in July (41%) and December (39%). |
| Time | Visits peak in 2016 (11,772). 2020 to 2022 hold only 1.6% of the data. |
| Visitors | 72% of visitors came once and account for 49% of visits. |
| Rating model | Linear Regression: R-squared 0.091, RMSE 0.918, MAE 0.722. The attraction's own average already gets 0.084, and the attraction explains about 9% of rating variance in total. |
| Visit mode model | XGBoost: accuracy 47.3% against 41.3% for always guessing Couples, macro F1 0.293 against 0.117, ROC-AUC 0.675. Couples recall is 72%, Solo 5%, Business 9%. The four models are within 0.011 macro F1 of each other. |
| Recommender | Item-based collaborative filtering puts a hidden liked attraction in the top 5 for 80.0% of visitors, plain popularity for 78.9%, a random list for 17.7%. Only 4.5% of the visitor and attraction matrix is filled. |

## Recommendations snapshot

| Recommendation | Strength of support |
|---|---|
| Fix expectations at busy, low-rated attractions first (Kuta Beach, Yogyakarta Palace, Seminyak Beach) | Data-backed |
| Market family packages around July and December | Data-backed |
| Target couples from Europe and families from Australia and Oceania | Data-backed |
| Give well-rated, little-visited attractions (Mount Semeru, Bromo, Jomblang Cave) more exposure | Reasoned, not measured |
| Spread visits beyond Bali with combined itineraries | Reasoned, not measured |
| Start with simple popularity-based recommendations, add personalisation later | Reasoned, not measured |
| Collect review reasons and visitor demographics | Data gap |
| Refresh the data after 2022 and widen the catalogue | Data gap |

## Limitations and biases

- **This is Indonesia, not world tourism.** There are 30 attractions in three areas and 87.5% of visits are in Bali.
- **Visits are reviews, not tourists.** There is no spend, party size, trip length or revenue, and people who rate may not be typical.
- **Small attractions have unreliable averages.** Nine attractions have under 100 visits, the smallest 28.
- **The time coverage is lopsided.** 2020 to 2022 hold 1.6% of the data and 2022 ends in October. Nothing here describes travel after the pandemic.
- **Ratings are skewed high.** 79% are 4 or 5 stars, which leaves little to predict.
- **Visit mode is only loosely predictable.** It is a self-reported label, Business is about 1% of visits and Solo is hard to separate. Those predictions should not be used.
- **The recommender mostly reflects popularity.** Three attractions hold half of all visits, 72% of visitors came once, and the test measures what people visited, not what they would have enjoyed.
- **Source tables needed repair.** Duplicates were removed, attraction areas were corrected, map positions are approximate and the city table was not used.
- **No demographics.** There is no age, gender, income or interests, so segments are rules based on visit count.
- **One split.** All scores come from a single 64/16/20 split by visitor.
- **Patterns, not causes.** Every explanation in the app and the report is a reading of the numbers. Nothing was tested with an experiment.

## Streamlit dashboard

Seven pages in the sidebar. Year, visitor continent and visit mode are global filters on the first three pages, and every page has a **Clear all filters** button.

| Page | What it shows |
|---|---|
| Explore Data | Animated KPI cards, a world map of visitor origin (click a country for a profile, or play it year by year), a map of the 30 attractions, top lists, trend and mode mix. |
| Attractions | Popularity against rating, rankings, type and area comparison, and a profile for any attraction. |
| Visitors and Visit Modes | Visit mode mix by continent, region, country, type or attraction, seasonality, type heatmap and visitor segments. |
| Predict Visit Mode | Pick country, attraction and month to get the probability of each visit mode, how far to trust it, an expected rating and a reality check from the raw data. |
| Recommendations | Suggestions for a new visitor (by continent and travel mode) or a returning one (tell it places visited and how they were rated), with a reason for each. |
| Model Performance | Every score for the three tasks: tables, confusion matrices, per-class results, feature importance and the class weighting experiment. |
| Findings and Recommendations | Key findings with evidence strength, a limitations box, and tagged business recommendations, calculated live. |

**Dropdowns and controls**

- **Everywhere:** Year, Visitor continent, Visit mode
- **Explore Data:** Origin map measure, Map colours, Play timeline, Attractions map colour, Top list size, Focus country
- **Attractions:** Minimum visits for rankings, Area, Attraction profile
- **Visitors and Visit Modes:** Compare visit mode by, Groups shown, Modes in the seasonality chart
- **Predict Visit Mode:** Visitor continent, Visitor country, Attraction, Month
- **Recommendations:** Visitor continent, Travelling as, Number of suggestions, Areas, Attraction types, Places already visited (with ratings)
- **Model Performance:** Model, Show as share of each actual class

The maps use online map data, so they need an internet connection.

## How to run

```bash
git clone https://github.com/samarthgupta95/tourism-experience-analytics.git
cd tourism-experience-analytics
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 or higher is needed. The saved models were made with the exact scikit-learn and XGBoost versions pinned in `requirements.txt`, so keep them.

To re-run the analysis:

```bash
pip install -r requirements-dev.txt
cd notebooks
jupyter lab                        # run 01_preprocessing_eda.ipynb, then 02_modeling.ipynb
cd ..
python scripts/make_report.py      # rebuilds the PDF report
```

Notebook 2 saves its hyper-parameter searches in `models/cache/`, so re-running is quick. Delete that folder to retrain from scratch, which takes a few minutes.

To deploy, push the repo to GitHub, choose **Create app** on [share.streamlit.io](https://share.streamlit.io) and set the main file path to `app.py`.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, Plotly, Streamlit, matplotlib, seaborn, reportlab.

## Author

**Samarth Gupta**
GitHub: [github.com/samarthgupta95](https://github.com/samarthgupta95)
