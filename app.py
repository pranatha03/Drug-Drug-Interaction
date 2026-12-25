"""Drug Combination Risk Explorer: Streamlit dashboard (run:  streamlit run app.py)."""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chat_page
from chatbot import ChatEngine, INDICATION
from model_utils import DATA, Predictor

st.set_page_config(page_title="Drug Combination Risk Explorer", page_icon="💊", layout="wide")
SEX = {"Female": "F", "Male": "M", "Unknown": "UNK"}
RED, GREY, BLUE = "#c0504d", "#9aa0a6", "#3b6ea5"


# ---------------------------------------------------------------- loading (cached: runs once per server start)
@st.cache_data
def read_csv(name, **kw):
    p = DATA / name
    return pd.read_csv(p, **kw) if p.exists() else None


def model_info_md(pred):
    res = read_csv("model_comparison_test.csv", index_col=0)
    md = (f"### Model details\nA multi-label **MLP** (hidden layers {pred.cfg.get('hidden')}, dropout {pred.cfg.get('dropout')}, "
          "BatchNorm, sigmoid outputs, binary cross-entropy) trained on FAERS 2024 Q1 reports, with a fixed train/validation/test split. "
          "Architecture chosen by validation loss.\n")
    if res is not None:
        cols = [c for c in ["f1_micro", "f1_macro", "precision@3", "pr_auc_macro"] if c in res.columns]
        md += "\n**Test-set results** (reports the model never saw):\n\n" + res[cols].round(3).to_markdown() + \
              "\n\nThe popularity baseline always predicts the most common reactions; the MLP beating it is the evidence that it learned something."
    return md + "\n\nSee the **Model performance** page for per-reaction results and training curves."


@st.cache_resource
def load_all():
    pred = Predictor.load(DATA)
    rules, items, clusters = read_csv("drug_reaction_rules.csv"), read_csv("frequent_itemsets.csv"), read_csv("cluster_summary.csv")
    lookup = read_csv("ddinter_lookup.csv")
    if lookup is None:                                    # fallback: only the pairs inside frequent combinations
        pairs = read_csv("ddinter_pairs.csv")
        lookup = (pairs[pairs.in_ddinter == 1].rename(columns={"drug_a": "a", "drug_b": "b", "severity": "level"})[["a", "b", "level"]]
                  if pairs is not None else pd.DataFrame(columns=["a", "b", "level"]))
    engine = ChatEngine(lambda d, a, s: pred.predict_reactions(d, a, s), pred.drug_vocab, rules, items, clusters, lookup, model_info_md(pred))
    return pred, engine, rules, items, clusters


# ---------------------------------------------------------------- pages
def page_analyse(pred, engine, rules, clusters):
    st.title("Analyse a drug combination")
    c1, c2, c3 = st.columns([5, 1.3, 1.3])
    drugs = c1.multiselect("Drugs in the combination (choose 2 or more)", pred.drug_vocab)
    age_unknown = c2.checkbox("Age unknown")
    age = c2.number_input("Age (years)", 0, 110, 55, disabled=age_unknown)
    sex = SEX[c3.selectbox("Sex", list(SEX))]
    if len(drugs) < 2:
        st.info("Choose at least two drugs to see predictions.")
        return
    age_val = None if age_unknown else float(age)
    probs = pred.predict_reactions(drugs, age_val, sex)
    t1, t2, t3, t4 = st.tabs(["Predicted reactions (MLP)", "Association rules", "Patient group", "DDInter check"])

    with t1:
        st.warning("Experimental model output: the probability that a *report* with these inputs mentions each reaction term. "
                   "Not a patient risk estimate and not medical advice.")
        n = st.slider("How many reactions to show", 3, 20, 10)
        top = probs.head(n)
        is_ind = [bool(INDICATION.search(r)) for r in top.index]
        fig, ax = plt.subplots(figsize=(8, 0.38 * n + 1))
        ax.barh(top.index[::-1], top.values[::-1], color=[GREY if i else RED for i in is_ind][::-1])
        ax.axvline(pred.threshold, ls="--", color="k", lw=.8)
        ax.set_xlabel("Predicted probability"); ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False); plt.tight_layout()
        st.pyplot(fig); plt.close(fig)
        st.dataframe(pd.DataFrame({"reaction": top.index, "probability": top.values.round(3), "predicted": top.values >= pred.threshold,
                                   "type": ["Disease / indication-like" if i else "Adverse event" for i in is_ind]}),
                     width="stretch", hide_index=True)
        st.caption("Red bars = adverse-event terms, grey = disease/indication-like terms (these mostly reflect what the drugs are used to treat). "
                   "Reactions above the dashed line are the model's positive predictions.")

    with t2:
        hide = st.checkbox("Hide indication-like reactions", True, key="a_hide")
        r = rules[rules.itemset.map(lambda x: set(x.split("|")) <= set(drugs))]
        if hide:
            r = r[r.likely_indication == 0]
        r = r.sort_values("lift", ascending=False)
        if r.empty:
            st.info("No mined rule covers this combination or its sub-combinations of 3+ drugs. Rules exist only for combinations seen in about 95+ reports.")
        else:
            st.dataframe(r[["itemset", "reaction", "n_combo", "n_combo_reaction", "confidence", "lift", "known_regimen"]].round(3),
                         width="stretch", hide_index=True)
        st.caption("Association is not causation. Lift = how much more often the reaction is reported with this combination than across all reports.")

    with t3:
        k = clusters.copy()
        feats = {"mean_age": age_val, "mean_n_drugs": float(len(drugs))}
        d2 = sum(((k[c] - v) / max(k[c].std(), 1e-9)) ** 2 for c, v in feats.items() if v is not None)
        best = k.loc[d2.idxmin()]
        st.markdown(f"Closest report group on **age and number of drugs**: **Cluster {int(best.cluster)}**")
        st.dataframe(k[["cluster", "n_reports", "mean_age", "pct_female", "mean_n_drugs", "top_drugs", "top_reactions"]], width="stretch", hide_index=True)
        st.caption("Approximate: clusters are broad groups of similar reports, driven mostly by age and number of drugs, not risk levels.")

    with t4:
        import inspect
        st.write("File:", inspect.getfile(type(engine)))
        st.write("Class has method:", hasattr(type(engine), "ddinter_table"))
        st.write("Engine has method:", hasattr(engine, "ddinter_table"))
        tbl = engine.ddinter_table(drugs)
        st.dataframe(tbl, width="stretch", hide_index=True)
        st.caption("'Not listed' does not mean safe, and it is not a newly discovered interaction. DDInter covers known pairs only.")


def page_rules(rules, items):
    st.title("Association rules explorer")
    isum = read_csv("ddinter_itemset_summary.csv")
    tab1, tab2 = st.tabs(["Drug combination → reaction rules", "Frequent drug combinations"])
    with tab1:
        c1, c2, c3 = st.columns(3)
        min_lift = c1.slider("Minimum lift", 1.0, float(max(rules.lift.max(), 2)), 2.0, 0.5)
        min_conf = c2.slider("Minimum confidence", 0.05, 1.0, 0.20, 0.05)
        min_n = c3.slider("Minimum reports with the combination", int(rules.n_combo.min()), int(rules.n_combo.max()), int(rules.n_combo.min()))
        h1, h2 = st.columns(2)
        hide_ind = h1.checkbox("Hide indication-like reactions", True)
        hide_reg = h2.checkbox("Hide known regimens (e.g. R-CHOP)", True)
        all_drugs = sorted({d for s in rules.itemset for d in s.split("|")})
        pick = st.multiselect("Only rules containing these drugs", all_drugs)
        r = rules[(rules.lift >= min_lift) & (rules.confidence >= min_conf) & (rules.n_combo >= min_n)]
        if hide_ind: r = r[r.likely_indication == 0]
        if hide_reg: r = r[r.known_regimen.fillna("") == ""]
        if pick: r = r[r.itemset.map(lambda x: set(pick) <= set(x.split("|")))]
        st.markdown(f"**{len(r):,} rules match**")
        st.dataframe(r[["itemset", "reaction", "n_combo", "n_combo_reaction", "confidence", "lift"]].round(3), width="stretch", hide_index=True)
    with tab2:
        c1, c2 = st.columns(2)
        sizes = c1.multiselect("Combination size", sorted(items["size"].unique()), default=sorted(items["size"].unique()))
        q = c2.text_input("Search drug name").strip().upper()
        t = items[items["size"].isin(sizes)]
        if q: t = t[t.itemset.str.contains(q, regex=False)]
        if isum is not None:
            t = t.merge(isum[["itemset", "max_severity"]].rename(columns={"max_severity": "ddinter_max_severity"}), on="itemset", how="left")
        st.dataframe(t, width="stretch", hide_index=True)
        st.caption("Frequent co-reporting often just means an intended treatment regimen, not an interaction.")


def page_clusters(clusters):
    st.title("Patient clusters (K-Means)")
    st.dataframe(clusters, width="stretch", hide_index=True)
    pts = read_csv("cluster_pca_sample.csv")
    if pts is not None:
        fig, ax = plt.subplots(figsize=(8, 5))
        for c, col in zip(sorted(pts.cluster.unique()), [BLUE, RED, "#4f9a5b", "#d8a032", "#7b5ea7"]):
            s = pts[pts.cluster == c]; ax.scatter(s.pc1, s.pc2, s=6, alpha=.5, color=col, label=f"Cluster {c}")
        ax.legend(frameon=False); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.spines[["top", "right"]].set_visible(False)
        st.pyplot(fig); plt.close(fig)
    st.caption("Clusters are groups of similar reports (age, number of drugs, sex and the 30 most common reactions), found without labels. "
               "Silhouette ≈ 0.25: weak-to-moderate structure. About 29% of ages in clusters 0 and 1 were imputed, so cluster 2 having no missing ages is partly an artefact. "
               "The diagonal stripes appear because age and drug count are integers.")


def page_performance():
    st.title("Model performance")
    res = read_csv("model_comparison_test.csv", index_col=0)
    if res is not None:
        st.subheader("Test-set comparison"); st.dataframe(res.round(4), width="stretch")
    sweep = read_csv("mlp_sweep.csv")
    if sweep is not None:
        st.subheader("Hyperparameter sweep (validation loss)"); st.dataframe(sweep, width="stretch", hide_index=True)
    pl = read_csv("per_label_results.csv")
    if pl is not None:
        st.subheader("Per-reaction results (test set)"); st.dataframe(pl, width="stretch", hide_index=True)
    for f, cap in [("fig_training_curve.png", "MLP training curve"), ("fig_model_comparison.png", "Model comparison"),
                   ("fig_per_label_f1.png", "Best and worst reactions"), ("fig_mlp_vs_rules.png", "MLP vs association rules")]:
        if (DATA / f).exists():
            st.image(str(DATA / f), caption=cap)
    cmp_ = read_csv("mlp_vs_rules.csv")
    if cmp_ is not None:
        st.markdown(f"**MLP vs rules:** for {len(cmp_)} Apriori rules, the MLP ranks the rule's reaction in its top 5 for "
                    f"{cmp_.in_top5.mean():.0%} and in its top 10 for {cmp_.in_top10.mean():.0%} of rules.")


# ---------------------------------------------------------------- navigation
pred, engine, rules, items, clusters = load_all()
st.sidebar.title("Drug Combination Risk Explorer")
page = st.sidebar.radio("Go to", ["Analyse a combination", "Association rules explorer", "Patient clusters", "Model performance", "Ask the model"])
st.sidebar.caption("FAERS 2024 Q1: research prototype. Associations from spontaneous reports, not medical advice.")

if page == "Analyse a combination":
    page_analyse(pred, engine, rules, clusters)
elif page == "Association rules explorer":
    page_rules(rules, items)
elif page == "Patient clusters":
    page_clusters(clusters)
elif page == "Model performance":
    page_performance()
else:
    chat_page.render(engine)
