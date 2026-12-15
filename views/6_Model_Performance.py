"""Model Performance: every score for the three tasks, with a plain-language reading of each."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import data as D
from utils import insights as I
from utils import theme as T

m = D.load_metrics()
r = I.compute()
reg, cls, rc = m["regression"], m["classification"], m["recommender"]
split = {x["part"]: x for x in m["split"]}


def tbl(rows, index="index"):
    out = pd.DataFrame(rows).set_index(index)
    out.index.name = None
    return out.apply(pd.to_numeric, errors="coerce")


T.hero("Model performance", "How well the three models do on data they have never seen. Every model is compared with a simple baseline, "
       "because on noisy data like this the baseline is the honest yardstick.", chips=["64% train, 16% validation, 20% test", "Split by visitor"], show_mark=False)
st.caption(f"Train {split['Train']['visits']:,} visits, validation {split['Validation']['visits']:,}, test {split['Test']['visits']:,}. "
           "No visitor appears in more than one part. Final models are refit on train plus validation and scored once on the test set.")

T.kpi_row([
    dict(icon="trend", label="Rating model R-squared", value=r["reg_r2"], decimals=3, accent=T.AMBER, hint=f"attraction average alone: {r['reg_base_r2']:.3f}"),
    dict(icon="target", label=f"Visit mode accuracy ({r['cls_best']})", value=r["cls_acc"] * 100, decimals=1, suffix="%", accent=T.TEAL, hint=f"always Couples: {r['cls_base_acc']:.1%}"),
    dict(icon="layers", label="Visit mode macro F1", value=r["cls_f1"], decimals=3, accent=T.TEAL, hint=f"always Couples: {r['cls_base_f1']:.3f}"),
    dict(icon="pin", label="Recommender hit rate@5", value=r["rec_cf_hit"] * 100, decimals=1, suffix="%", accent=T.SKY, hint=f"popularity: {r['rec_pop_hit']:.1%}"),
    dict(icon="star", label="Recommender MAP@5", value=r["rec_cf_map"], decimals=3, accent=T.SKY, hint=f"popularity: {r['rec_pop_map']:.3f}"),
])

tab_r, tab_c, tab_rec = st.tabs(["Rating (regression)", "Visit mode (classification)", "Recommendations"])

# =============================================================== regression
with tab_r:
    T.section("Linear Regression: predicting the rating", "R-squared is the share of rating variation the model explains. RMSE and MAE are typical errors in stars (lower is better).")
    t = tbl(reg["test"])[["r2", "adj_r2", "rmse", "mae", "mse"]].astype(float).rename(columns={"r2": "R-squared", "adj_r2": "Adj. R-squared", "rmse": "RMSE", "mae": "MAE", "mse": "MSE"})
    st.dataframe(t.style.format("{:.3f}", na_rep="n/a"), width="stretch")
    T.takeaway(f"The model explains about <b>{r['reg_r2']:.1%}</b> of rating variation, barely more than the attraction's own average ({r['reg_base_r2']:.1%}). "
               f"Predictions are within one star {r['reg_within1']:.0%} of the time, mostly because 79% of ratings are 4 or 5. "
               "It cannot pick out unhappy visitors.")
    l, rr = st.columns(2, gap="large")
    with l:
        lad = tbl(reg["ladder"], "features")
        fig = go.Figure(go.Bar(y=lad.index[::-1], x=lad["r2"][::-1], orientation="h", marker_color=T.TEAL, text=[f"{v:.3f}" for v in lad["r2"][::-1]], textposition="outside", cliponaxis=False))
        fig.update_layout(title=dict(text="Validation R-squared as features are added", x=0, font=dict(size=14)), xaxis=dict(range=[0, lad["r2"].max() * 1.3]))
        T.plot(T.style_fig(fig, height=300, legend=False), key="m_ladder")
    with rr:
        co = pd.Series(reg["coefficients"])
        co = co[co.index.str.startswith("Attraction")].sort_values()
        sel = pd.concat([co.head(5), co.tail(5)])
        fig = go.Figure(go.Bar(y=[i.replace("Attraction: ", "") for i in sel.index], x=sel.values, orientation="h", marker_color=[T.CORAL if v < 0 else T.TEAL for v in sel.values]))
        fig.update_layout(title=dict(text="Largest attraction effects on rating (points vs Balekambang Beach)", x=0, font=dict(size=14)))
        T.plot(T.style_fig(fig, height=300, legend=False), key="m_coef")
    pa = pd.DataFrame(reg["predicted_by_attraction"])
    pa = pa[pa["visits"] >= 30]
    fig = px.scatter(pa, x="predicted", y="actual", size="visits", hover_name="Attraction", color_discrete_sequence=[T.AMBER], size_max=30,
                     labels={"predicted": "Average predicted rating", "actual": "Average actual rating"})
    lo, hi = min(pa["predicted"].min(), pa["actual"].min()) - 0.05, max(pa["predicted"].max(), pa["actual"].max()) + 0.05
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color=T.MUTED, dash="dash"))
    fig.update_layout(title=dict(text="Test set: predicted vs actual average rating by attraction (attractions with 30+ test visits)", x=0, font=dict(size=14)))
    T.plot(T.style_fig(fig, height=360, legend=False), key="m_pa")

# =============================================================== classification
with tab_c:
    T.section("Predicting the visit mode", f"Four models, each tuned, compared with always guessing Couples. {cls['best_model']} was chosen on validation macro F1.")
    cols = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr", "log_loss", "mcc"]
    names = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)",
             "f1_weighted": "F1 (weighted)", "roc_auc_ovr": "ROC-AUC", "log_loss": "Log loss", "mcc": "MCC"}
    tt = tbl(cls["test"])[cols].rename(columns=names)
    st.dataframe(tt.style.format("{:.3f}").highlight_max(subset=[n for n in names.values() if n != "Log loss"], color="rgba(44,195,176,0.25)")
                 .highlight_min(subset=["Log loss"], color="rgba(44,195,176,0.25)"), width="stretch")
    T.takeaway("All four models beat the baseline by a similar margin (macro F1 within about 0.01 of each other). The limit is the information in the data, not the algorithm. "
               "Highlighted cells are the best value in each column. Log loss for the baseline is extreme because it is certain about Couples.")

    l, rr = st.columns(2, gap="large")
    with l:
        vd = tbl(cls["validation_default"])
        vt = tbl(cls["validation_tuned"])
        rows = []
        for n in vt.index:
            rows.append(dict(model=n, **{"Default F1": vd.loc[f"{n} (default)", "f1_macro"], "Tuned F1": vt.loc[n, "f1_macro"],
                                          "Default accuracy": vd.loc[f"{n} (default)", "accuracy"], "Tuned accuracy": vt.loc[n, "accuracy"]}))
        st.markdown("**Default vs tuned (validation set)**")
        st.dataframe(pd.DataFrame(rows).set_index("model").style.format("{:.3f}"), width="stretch")
        st.caption("Tuning mostly cured the overfitting of the Decision Tree and Random Forest. Gains in macro F1 are small.")
    with rr:
        wx = pd.DataFrame(cls["weight_experiment"])
        wx["power"] = wx["power"].map({0: "None (0)", 0.5: "Square-root (0.5, used)", 1: "Full (1)"})
        st.markdown("**Class weighting experiment (validation set)**")
        st.dataframe(wx.rename(columns={"power": "Weighting", "model": "Model", "accuracy": "Accuracy", "macro_f1": "Macro F1", "balanced_accuracy": "Balanced acc.", "business_recall": "Business recall"})
                     .set_index(["Weighting", "Model"]).style.format("{:.3f}"), width="stretch")
        st.caption("Full weighting finds Business visits but drops accuracy below the always-Couples baseline. Square-root weighting is the compromise.")

    T.section("Confusion matrix and per-class results", "Pick a model. Rows are what really happened, columns are what the model predicted.")
    a, b = st.columns([1, 1], gap="large")
    model = a.selectbox("Model", list(cls["confusion"]), index=list(cls["confusion"]).index(cls["best_model"]), key="m_model")
    norm = b.toggle("Show as share of each actual class", value=True, key="m_norm")
    cm = np.array(cls["confusion"][model])
    data = cm / cm.sum(axis=1, keepdims=True) if norm else cm
    labs = cls["labels"]
    fig = px.imshow(data * (100 if norm else 1), x=labs, y=labs, color_continuous_scale=T.COLOR_SCALES["Lagoon"], text_auto=".0f" if norm else "d", aspect="auto")
    fig.update_coloraxes(showscale=False)
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", title=dict(text=f"{model}, test set" + (" (% of each actual class)" if norm else " (visits)"), x=0, font=dict(size=14)))
    l, rr = st.columns([1.1, 1], gap="large")
    with l:
        T.plot(T.style_fig(fig, height=420, legend=False), key="m_cm")
    with rr:
        pc = tbl(cls["per_class"][model]).rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1", "support": "Visits"})
        st.dataframe(pc.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}", "Visits": "{:,.0f}"}), width="stretch")
        imp = pd.Series(cls["importance"]).sort_values()
        fig2 = go.Figure(go.Bar(y=imp.index, x=imp.values * 100, orientation="h", marker_color=T.TEAL, text=[f"{v:.0%}" for v in imp.values], textposition="outside", cliponaxis=False))
        fig2.update_layout(title=dict(text=f"What {cls['best_model']} relies on (% importance)", x=0, font=dict(size=14)), xaxis=dict(range=[0, imp.max() * 130]))
        T.plot(T.style_fig(fig2, height=300, legend=False), key="m_imp")
    T.takeaway("Most Solo, Friends and many Family visits are predicted as Couples, the biggest class. Business is rare (about 1% of visits) and effectively unpredictable. "
               "The model is useful for telling couples from families, not for labelling individual solo or business travellers.")
    with st.expander("Best settings found by the tuning search"):
        st.json(cls["best_params"])

# =============================================================== recommender
with tab_rec:
    T.section("Recommending attractions", "Each visitor with 2 or more attractions has one liked attraction hidden. The method sees the rest and tries to rank the hidden one near the top.")
    rk = tbl(rc["ranking"])[["hit_rate@5", "precision@5", "map@5", "ndcg@5", "hit_rate@10", "map@10", "ndcg@10", "mean_rank"]]
    rk = rk.loc[["Random", "Popularity", "Content-based", "Item-based CF"]]
    rk.columns = ["Hit rate@5", "Precision@5", "MAP@5", "NDCG@5", "Hit rate@10", "MAP@10", "NDCG@10", "Mean rank"]
    st.dataframe(rk.style.format("{:.3f}").highlight_max(subset=rk.columns[:-1], color="rgba(44,195,176,0.25)").highlight_min(subset=["Mean rank"], color="rgba(44,195,176,0.25)"),
                 width="stretch")
    st.caption(f"{rc['n_cases']:,} hidden-item cases in the test set. Similarity measure used for collaborative filtering: {rc['similarity']}.")
    l, rr = st.columns(2, gap="large")
    with l:
        order = ["Random", "Popularity", "Content-based", "Item-based CF"]
        fig = go.Figure(go.Bar(y=order, x=[rk.loc[o, "Hit rate@5"] * 100 for o in order], orientation="h", marker_color=[T.MUTED, T.AMBER, T.ORCHID, T.TEAL],
                               text=[f"{rk.loc[o, 'Hit rate@5']:.1%}" for o in order], textposition="outside", cliponaxis=False))
        fig.update_layout(title=dict(text="Hit rate@5 (hidden attraction in the top 5)", x=0, font=dict(size=14)), xaxis=dict(range=[0, 105]))
        T.plot(T.style_fig(fig, height=300, legend=False), key="m_hit")
    with rr:
        rm = pd.Series(rc["rmse"])
        fig = go.Figure(go.Bar(y=rm.index, x=rm.values, orientation="h", marker_color=[T.MUTED, T.AMBER, T.TEAL], text=[f"{v:.3f}" for v in rm.values], textposition="outside", cliponaxis=False))
        fig.update_layout(title=dict(text="Rating prediction RMSE (lower is better)", x=0, font=dict(size=14)), xaxis=dict(range=[0.8, 0.95]))
        T.plot(T.style_fig(fig, height=300, legend=False), key="m_rmse")
    cs = pd.Series(rc["cold_start"])
    st.markdown("**New visitors with no history (hit rate@5 per visit)**")
    st.dataframe(cs.to_frame("Hit rate@5").style.format("{:.1%}"), width="stretch")
    T.takeaway(f"Collaborative filtering is the best method but only edges out plain popularity, because three attractions hold half of all visits. The user-attraction matrix is only "
               f"<b>{rc['matrix_density']:.1%}</b> filled and <b>{rc['share_single']:.0%}</b> of visitors have a single attraction, so there is little personal history to learn from.")
