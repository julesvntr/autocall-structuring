"""Streamlit app: autocallable pricing and structuring. Run with: uv run streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import streamlit as st  # noqa: E402

import sections  # noqa: E402
import state  # noqa: E402

st.set_page_config(page_title="Autocall structuring", layout="wide", initial_sidebar_state="expanded")

# Re-read whenever the pointer or the file changes; falls back to an older readable snapshot, labelled as such.
try:
    live = state.live_market()
except state.SNAPSHOT_ERRORS as err:
    st.error(f"Market snapshot not available: {err}")
    st.stop()
market = live.snapshot

st.title("Autocallable note: pricing and structuring")
st.caption("Set the underlying, the barriers and the coupon terms; the price, the solved coupon, the risk and the history follow.")
sections.freshness_banner(market, live.problem)
sections.about(market)
inputs = sections.sidebar(market, live.source)
sections.term_sheet(inputs, market)
figures = st.container()  # key figures sit above the tabs but need the coupon from the Pricing tab: filled below

# Keyed tab bar so that the correlation warning's button can open the Surrogate tab. Every tab runs on each rerun;
# cached results keep that cheap.
pricing, compare, history, risk, market_tab, surrogate = st.tabs(sections.TABS, key=sections.TAB_KEY, on_change="rerun")
with pricing:
    coupon = sections.pricing_tab(inputs, market)
with figures:
    sections.key_figures(inputs, market, coupon)
with compare:
    sections.compare_tab(inputs, market)
with history:
    sections.history_tab(inputs, coupon, market)
with risk:
    sections.risk_tab(inputs, coupon, market)
with market_tab:
    sections.market_tab(market)
with surrogate:
    sections.surrogate_tab(inputs, coupon)
