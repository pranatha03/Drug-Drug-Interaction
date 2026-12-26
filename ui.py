"""Shared look: CSS, hero banner, small helpers. Colours work in light and dark themes."""
import streamlit as st

ADVERSE, INDIC, TEAL, BLUE = "#E4572E", "#9AA0A6", "#0F766E", "#3B6EA5"
CLUSTER_COLORS = [TEAL, ADVERSE, "#D8A032", BLUE, "#7B5EA7"]

CSS = """
<style>
.block-container{padding-top:3.5rem;padding-bottom:3rem;max-width:1180px}
footer{visibility:hidden}
h1,h2,h3{letter-spacing:-.01em}
.hero{background:linear-gradient(120deg,#0F766E 0%,#1D6FA5 100%);color:#fff;border-radius:18px;padding:1.6rem 1.8rem;margin-bottom:1.2rem}
.hero h1{color:#fff;margin:0 0 .25rem 0;font-size:1.9rem;padding:0}
.hero p{margin:0;opacity:.92;font-size:1rem}
.chip{display:inline-block;padding:.12rem .65rem;border-radius:999px;font-size:.78rem;font-weight:600;margin-right:.35rem}
.chip.red{background:rgba(228,87,46,.15);color:#C2410C}.chip.grey{background:rgba(128,128,128,.18)}
.chip.teal{background:rgba(15,118,110,.15);color:#0F766E}
.note{border-left:4px solid #0F766E;background:rgba(15,118,110,.07);padding:.7rem 1rem;border-radius:0 10px 10px 0;font-size:.92rem;margin:.4rem 0 1rem}
.note.warn{border-color:#D8A032;background:rgba(216,160,50,.10)}
div[data-testid="stMetric"]{background:rgba(128,128,128,.07);border:1px solid rgba(128,128,128,.2);border-radius:14px;padding:.8rem 1rem}
div[data-testid="stMetricValue"]{font-size:1.35rem}
div[data-testid="stMetric"]{min-height:118px}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:14px}
div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stMetric"]{border:none;background:none;padding:0;min-height:0}
button[kind="secondary"]{border-radius:10px}
.stTabs [data-baseweb="tab"]{font-weight:600}
.empty{text-align:center;padding:2.2rem 1rem;border:2px dashed rgba(128,128,128,.35);border-radius:16px;margin:.5rem 0 1rem}
.empty .big{font-size:2.4rem}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def note(text, warn=False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)
