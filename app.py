"""Drug Combination Risk Explorer: Streamlit dashboard (run:  streamlit run app.py)."""
import altair as alt
import pandas as pd
import streamlit as st

import chat_page
import ui
from chatbot import ChatEngine, INDICATION
from model_utils import DATA, Predictor

st.set_page_config(page_title="Drug Combination Explorer", page_icon="💊", layout="wide")
ui.inject()
SEX = {"Female": "F", "Male": "M", "Unknown": "UNK"}
EXAMPLE = ["METHOTREXATE", "ADALIMUMAB", "RITUXIMAB"]
SEV_ORDER = ["Major", "Moderate", "Minor", "Unknown"]


# ---------------------------------------------------------------- loading (cached)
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
    missing = [f for f in ["app_config.json", "mlp_numpy.npz", "drug_reaction_rules.csv", "frequent_itemsets.csv", "cluster_summary.csv"]
               if not (DATA / f).exists()]
    if missing:
        st.error(f"Missing data files next to app.py: {', '.join(missing)}")
        st.stop()
    pred = Predictor.load(DATA)
    rules, items, clusters = read_csv("drug_reaction_rules.csv"), read_csv("frequent_itemsets.csv"), read_csv("cluster_summary.csv")
    lookup = read_csv("ddinter_lookup.csv")
    if lookup is None:                                    # fallback: only the pairs inside frequent combinations
        pairs = read_csv("ddinter_pairs.csv")
        lookup = (pairs[pairs.in_ddinter == 1].rename(columns={"drug_a": "a", "drug_b": "b", "severity": "level"})[["a", "b", "level"]]
                  if pairs is not None else pd.DataFrame(columns=["a", "b", "level"]))
    engine = ChatEngine(lambda d, a, s: pred.predict_reactions(d, a, s), pred.drug_vocab, rules, items, clusters, lookup, model_info_md(pred))
    return pred, engine, rules, items, clusters


pred, engine, rules, items, clusters = load_all()


def bar_chart(top, threshold):
    df = pd.DataFrame({"Reaction": top.index, "Probability": top.values,
                       "Type": ["Disease / indication-like" if INDICATION.search(r) else "Adverse event" for r in top.index]})
    base = alt.Chart(df).encode(y=alt.Y("Reaction:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("Probability:Q", title="Predicted probability", scale=alt.Scale(domainMin=0)),
        color=alt.Color("Type:N", scale=alt.Scale(domain=["Adverse event", "Disease / indication-like"], range=[ui.ADVERSE, ui.INDIC]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Reaction", alt.Tooltip("Probability:Q", format=".1%"), "Type"])
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[5, 4], color="#555").encode(x="t:Q")
    return (bars + rule).properties(height=alt.Step(26)).configure_view(stroke=None)


# ---------------------------------------------------------------- pages
def page_analyse():
    ui.hero("Analyse a drug combination", "Pick two or more medicines and see what the model, the mined rules and DDInter say about reports that mention them.")
    with st.container(border=True):
        c1, c2, c3 = st.columns([5, 1.6, 1.6], vertical_alignment="bottom")
        c3.markdown("&nbsp;")
        drugs = c1.multiselect("Medicines in the combination (choose 2 or more)", pred.drug_vocab, key="drugs", placeholder="Start typing a drug name…")
        with c2:
            age_unknown = st.checkbox("Age unknown")
            age = st.number_input("Age (years)", 0, 110, 55, disabled=age_unknown, label_visibility="collapsed")
        sex = SEX[c3.selectbox("Sex", list(SEX))]
    if len(drugs) < 2:
        st.markdown('<div class="empty"><div class="big">💊 + 💊</div><b>Choose at least two medicines to begin</b><br>'
                    'or load an example combination.</div>', unsafe_allow_html=True)
        st.button("Try an example (methotrexate + adalimumab + rituximab)", type="primary",
                  on_click=lambda: st.session_state.update(drugs=EXAMPLE))
        return

    age_val = None if age_unknown else float(age)
    probs = pred.predict_reactions(drugs, age_val, sex)
    adverse = probs[[not INDICATION.search(r) for r in probs.index]]
    r_all = rules[rules.itemset.map(lambda x: set(x.split("|")) <= set(drugs))]
    r_clean = r_all[r_all.likely_indication == 0].sort_values("lift", ascending=False)
    dd = engine.ddinter_table(drugs)
    found = dd.DDInter[dd.DDInter.isin(SEV_ORDER)]
    worst = next((s for s in SEV_ORDER if s in set(found)), "None listed")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Most likely adverse-event term", adverse.index[0].title(), f"{adverse.iloc[0]:.0%} of similar reports")
    k2.metric("Mined rules covering this", f"{len(r_clean)}", help="Rules with indication-like reactions removed")
    k3.metric("Highest DDInter severity", worst, help="Among all pairs in your combination. 'None listed' is not the same as safe.")
    k4.metric("Drugs checked", f"{len(drugs)}")

    t1, t2, t3, t4 = st.tabs(["🧠 Predicted reactions", "🔗 Association rules", "👥 Patient group", "⚠️ DDInter check"])
    with t1:
        ui.note("Experimental model output: the probability that a <i>report</i> with these inputs mentions each reaction term. "
                "Not a patient risk estimate and not medical advice.", warn=True)
        n = st.slider("How many reactions to show", 3, 20, 10)
        top = probs.head(n)
        st.altair_chart(bar_chart(top, pred.threshold), width="stretch")
        st.caption("Dashed line = the model's decision threshold. Grey bars are mostly the illness the drugs treat, not side effects.")
        with st.expander("See the table"):
            st.dataframe(pd.DataFrame({"reaction": top.index, "probability": top.values.round(3), "predicted": top.values >= pred.threshold}),
                         width="stretch", hide_index=True)
    with t2:
        hide = st.toggle("Hide indication-like reactions", True, key="a_hide")
        r = (r_clean if hide else r_all.sort_values("lift", ascending=False))
        if r.empty:
            st.info("No mined rule covers this combination or its 3+ drug sub-combinations. Rules exist only for combinations seen in about 95+ reports.")
        else:
            st.dataframe(r[["itemset", "reaction", "n_combo", "n_combo_reaction", "confidence", "lift", "known_regimen"]].round(3),
                         width="stretch", hide_index=True,
                         column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f"),
                                        "lift": st.column_config.NumberColumn("lift", format="%.2f ×")})
        st.caption("Association is not causation. Lift = how much more often the reaction is reported with this combination than across all reports.")
    with t3:
        k = clusters.copy()
        feats = {"mean_age": age_val, "mean_n_drugs": float(len(drugs))}
        d2 = sum(((k[c] - v) / max(k[c].std(), 1e-9)) ** 2 for c, v in feats.items() if v is not None)
        best = k.loc[d2.idxmin()]
        st.markdown(f'Closest report group on age and number of drugs: <span class="chip teal">Cluster {int(best.cluster)}</span>', unsafe_allow_html=True)
        st.dataframe(k[["cluster", "n_reports", "mean_age", "pct_female", "mean_n_drugs", "top_drugs", "top_reactions"]], width="stretch", hide_index=True)
        st.caption("Approximate: clusters are broad groups of similar reports, driven mostly by age and number of drugs, not risk levels.")
    with t4:
        st.dataframe(dd, width="stretch", hide_index=True)
        st.caption("'Not listed' does not mean safe, and it is not a newly discovered interaction. DDInter covers known pairs only.")


def page_rules():
    ui.hero("Association rules explorer", "Apriori-mined patterns: which drug combinations are reported together with which reactions.")
    isum = read_csv("ddinter_itemset_summary.csv")
    tab1, tab2 = st.tabs(["Combination → reaction rules", "Frequent combinations"])
    with tab1:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            min_lift = c1.slider("Minimum lift", 1.0, float(max(rules.lift.max(), 2)), 2.0, 0.5)
            min_conf = c2.slider("Minimum confidence", 0.05, 1.0, 0.20, 0.05)
            min_n = c3.slider("Minimum reports with the combination", int(rules.n_combo.min()), int(rules.n_combo.max()), int(rules.n_combo.min()))
            h1, h2 = st.columns(2)
            hide_ind = h1.toggle("Hide indication-like reactions", True)
            hide_reg = h2.toggle("Hide known regimens (e.g. R-CHOP)", True)
            pick = st.multiselect("Only rules containing these drugs", sorted({d for s in rules.itemset for d in s.split("|")}))
        r = rules[(rules.lift >= min_lift) & (rules.confidence >= min_conf) & (rules.n_combo >= min_n)]
        if hide_ind: r = r[r.likely_indication == 0]
        if hide_reg: r = r[r.known_regimen.fillna("") == ""]
        if pick: r = r[r.itemset.map(lambda x: set(pick) <= set(x.split("|")))]
        st.markdown(f"**{len(r):,} rules match**")
        st.dataframe(r[["itemset", "reaction", "n_combo", "n_combo_reaction", "confidence", "lift"]].round(3), width="stretch", hide_index=True,
                     column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="%.2f")})
    with tab2:
        c1, c2 = st.columns(2)
        sizes = c1.multiselect("Combination size", sorted(items["size"].unique()), default=sorted(items["size"].unique()))
        q = c2.text_input("Search drug name", placeholder="e.g. rituximab").strip().upper()
        t = items[items["size"].isin(sizes)]
        if q: t = t[t.itemset.str.contains(q, regex=False)]
        if isum is not None:
            t = t.merge(isum[["itemset", "max_severity"]].rename(columns={"max_severity": "ddinter_max_severity"}), on="itemset", how="left")
        st.dataframe(t, width="stretch", hide_index=True)
        st.caption("Frequent co-reporting often just means an intended treatment regimen, not an interaction.")


def page_clusters():
    ui.hero("Patient clusters", "K-Means groups of similar reports (age, number of drugs, sex and the 30 most common reactions).")
    pts = read_csv("cluster_pca_sample.csv")
    cols = st.columns(len(clusters))
    for col, (_, c) in zip(cols, clusters.iterrows()):
        with col, st.container(border=True):
            st.markdown(f'<span class="chip teal">Cluster {int(c.cluster)}</span>', unsafe_allow_html=True)
            st.metric("Reports", f"{int(c.n_reports):,}")
            st.caption(f"Mean age **{c.mean_age:.0f}** · **{c.pct_female:.0f}%** female · **{c.mean_n_drugs:.1f}** drugs on average")
            st.caption(f"Top drugs: {c.top_drugs}")
    if pts is not None:
        pts = pts.assign(Cluster="Cluster " + pts.cluster.astype(str))
        names = sorted(pts.Cluster.unique())
        ch = alt.Chart(pts).mark_circle(size=22, opacity=.5).encode(
            x=alt.X("pc1:Q", title="PC1"), y=alt.Y("pc2:Q", title="PC2"),
            color=alt.Color("Cluster:N", scale=alt.Scale(domain=names, range=ui.CLUSTER_COLORS[:len(names)]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Cluster"]).properties(height=420).interactive()
        st.altair_chart(ch, width="stretch")
    with st.expander("Full cluster table"):
        st.dataframe(clusters, width="stretch", hide_index=True)
    st.caption("Silhouette ≈ 0.25: weak-to-moderate structure. About 29% of ages in clusters 0 and 1 were imputed, so cluster 2 having no missing ages is partly an artefact. "
               "The diagonal stripes appear because age and drug count are integers.")


def page_performance():
    ui.hero("Model performance", "How the MLP compares with simple baselines on reports it never saw.")
    res = read_csv("model_comparison_test.csv", index_col=0)
    if res is not None:
        best = res.index[res["f1_micro"].argmax()] if "f1_micro" in res.columns else res.index[0]
        k = st.columns(4)
        for col, m in zip(k, ["f1_micro", "f1_macro", "precision@3", "pr_auc_macro"]):
            if m in res.columns:
                col.metric(m.replace("_", " ").upper() if "auc" in m else m.replace("_", " "), f"{res.loc[best, m]:.3f}", help=f"Best model: {best}")
        st.dataframe(res.round(4), width="stretch")
    t1, t2, t3 = st.tabs(["Charts", "Per-reaction results", "Hyperparameter sweep"])
    with t1:
        figs = [("fig_training_curve.png", "MLP training curve"), ("fig_model_comparison.png", "Model comparison"),
                ("fig_per_label_f1.png", "Best and worst reactions"), ("fig_mlp_vs_rules.png", "MLP vs association rules")]
        a, b = st.columns(2)
        for i, (f, cap) in enumerate(figs):
            if (DATA / f).exists():
                (a if i % 2 == 0 else b).image(str(DATA / f), caption=cap, width="stretch")
        cmp_ = read_csv("mlp_vs_rules.csv")
        if cmp_ is not None:
            ui.note(f"<b>MLP vs rules:</b> for {len(cmp_)} Apriori rules, the MLP ranks the rule's reaction in its top 5 for "
                    f"{cmp_.in_top5.mean():.0%} and in its top 10 for {cmp_.in_top10.mean():.0%} of rules.")
    with t2:
        pl = read_csv("per_label_results.csv")
        if pl is not None: st.dataframe(pl, width="stretch", hide_index=True)
    with t3:
        sw = read_csv("mlp_sweep.csv")
        if sw is not None: st.dataframe(sw, width="stretch", hide_index=True)


# ---------------------------------------------------------------- navigation
nav = st.navigation([
    st.Page(page_analyse, title="Analyse", icon="🔬", default=True, url_path="analyse"),
    st.Page(page_rules, title="Rules explorer", icon="🔗", url_path="rules"),
    st.Page(page_clusters, title="Patient clusters", icon="👥", url_path="clusters"),
    st.Page(page_performance, title="Model performance", icon="📈", url_path="performance"),
    st.Page(lambda: chat_page.render(engine), title="Ask the model", icon="💬", url_path="chat"),
], position="top")
nav.run()
st.caption("FAERS 2024 Q1 research prototype. Associations from spontaneous reports, not medical advice.")
