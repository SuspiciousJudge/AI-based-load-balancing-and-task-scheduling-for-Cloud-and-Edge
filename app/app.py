"""QDAAM Dashboard — entry point.

Run from the project root:
    streamlit run app/app.py
"""
from __future__ import annotations

import os
import sys

# Project root on path so src.* imports work from both the project root
# and when streamlit is invoked from elsewhere.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import streamlit as st

st.set_page_config(
    page_title="QDAAM — Cloud-Edge Scheduler",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "QDAAM: AI-Based Load Balancing and Task Scheduling for Cloud and Edge Computing\n\nSimulation powered by Google Borg 2019 workload traces.",
    },
)

from app.styles import inject_css
inject_css()

# ── Session state defaults ────────────────────────────────────────────────────
_DEFAULTS = {
    "sim_result": None,
    "sim_params": {},
    "cmp_result": None,
    "cmp_params": {},
    "generated_tasks_preview": None,
    "trigger_compare": False,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ── Navigation ────────────────────────────────────────────────────────────────
PAGES = {
    "⚡ Overview": "home",
    "▶ Live Simulation": "simulation",
    "🔍 Request Inspector": "inspector",
    "📈 Algorithm Comparison": "comparison",
    "🗄️ Dataset → Simulation": "dataset",
    "🖥️ Node Details": "nodes",
}

with st.sidebar:
    st.markdown("""
<div style="padding:4px 0 12px">
  <div style="font-size:1.1rem;font-weight:800;color:#F1F5F9;letter-spacing:-0.02em">⚡ QDAAM</div>
  <div style="font-size:0.68rem;color:#475569;margin-top:2px">AI-Based Cloud-Edge Scheduler</div>
</div>""", unsafe_allow_html=True)

    page_name = st.radio(
        "Navigation", list(PAGES.keys()),
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Quick status
    sim_result = st.session_state.get("sim_result")
    if sim_result:
        p = st.session_state.get("sim_params", {})
        st.markdown(f"""
<div style="background:#052e16;border:1px solid #064E3B;border-radius:6px;padding:8px 10px;font-size:0.72rem">
  <div style="color:#4ADE80;font-weight:600">✓ Simulation Ready</div>
  <div style="color:#64748B;margin-top:4px">{p.get('algorithm','')} · {p.get('n_tasks','')} tasks</div>
  <div style="color:#64748B">{p.get('scenario','')} · seed {p.get('seed','')}</div>
</div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
<div style="background:#1A1D2E;border:1px solid #252842;border-radius:6px;padding:8px 10px;font-size:0.72rem;color:#64748B">
  No simulation run yet.<br>Go to <strong style="color:#94A3B8">Overview</strong> to start.
</div>""", unsafe_allow_html=True)

    cmp_result = st.session_state.get("cmp_result")
    if cmp_result:
        st.markdown(f"""
<div style="background:#0a1628;border:1px solid #1E3A5F;border-radius:6px;padding:8px 10px;font-size:0.72rem;margin-top:8px">
  <div style="color:#60A5FA;font-weight:600">✓ Comparison Ready</div>
  <div style="color:#64748B;margin-top:4px">{len(cmp_result)} algorithms compared</div>
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
<div style="font-size:0.65rem;color:#374151;line-height:1.5">
Powered by Google Borg 2019<br>
SimPy discrete-event engine<br>
8 Cloud VMs · 2 Edge nodes<br>
QDAAM + 4 baselines
</div>""", unsafe_allow_html=True)

# ── Route to page ─────────────────────────────────────────────────────────────
page_key = PAGES[page_name]

try:
    if page_key == "home":
        from app.pages.home import render
        render()
    elif page_key == "simulation":
        from app.pages.simulation import render
        render()
    elif page_key == "inspector":
        from app.pages.inspector import render
        render()
    elif page_key == "comparison":
        from app.pages.comparison import render
        render()
    elif page_key == "dataset":
        from app.pages.dataset import render
        render()
    elif page_key == "nodes":
        from app.pages.nodes import render
        render()
except Exception as exc:
    st.error(f"**Page error:** {exc}")
    import traceback
    with st.expander("Traceback"):
        st.code(traceback.format_exc())
