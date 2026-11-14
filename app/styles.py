"""Global CSS injected into every page."""
import streamlit as st


def inject_css():
    st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
.stApp { background-color: #0F1117; }
section[data-testid="stSidebar"] { background-color: #13151f !important; border-right: 1px solid #1e2235; }
section[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
.stButton > button { border-radius: 6px; font-weight: 600; }
div[data-testid="stMetric"] { background: #1A1D2E; border: 1px solid #252842; border-radius: 8px; padding: 12px 16px; }
div[data-testid="stMetric"] label { color: #94A3B8 !important; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #F1F5F9 !important; font-size: 1.5rem; font-weight: 700; }
div[data-testid="stDataFrame"] { border: 1px solid #252842; border-radius: 8px; overflow: hidden; }
.stTabs [data-baseweb="tab-list"] { background: #1A1D2E; border-radius: 8px; }
.stTabs [data-baseweb="tab"] { color: #94A3B8; }
.stTabs [aria-selected="true"] { color: #3B82F6 !important; }
hr { border-color: #1e2235 !important; }

/* ── Page header ── */
.page-header { margin-bottom: 1.5rem; }
.page-title { font-size: 1.75rem; font-weight: 700; color: #F1F5F9; margin: 0; }
.page-subtitle { font-size: 0.9rem; color: #64748B; margin-top: 4px; }

/* ── Metric cards ── */
.metric-row { display: flex; gap: 12px; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 140px;
    background: #1A1D2E; border: 1px solid #252842;
    border-radius: 10px; padding: 16px 18px;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #3B82F6; }
.metric-label { font-size: 0.72rem; color: #64748B; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 500; }
.metric-value { font-size: 1.6rem; font-weight: 700; color: #F1F5F9; margin: 4px 0 2px; line-height: 1.2; }
.metric-delta { font-size: 0.75rem; }
.metric-delta.positive { color: #059669; }
.metric-delta.negative { color: #DC2626; }
.metric-delta.neutral { color: #94A3B8; }
.metric-icon { font-size: 1.1rem; margin-bottom: 4px; }

/* ── Node cards ── */
.nodes-grid { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 1rem; }
.node-card {
    flex: 0 0 220px;
    background: #1A1D2E; border: 1px solid #252842;
    border-radius: 10px; padding: 14px; border-left: 4px solid;
}
.node-card.cloud { border-left-color: #1E40AF; }
.node-card.edge { border-left-color: #7C3AED; }
.node-card.load-high { border-left-color: #D97706; }
.node-card.load-critical { border-left-color: #DC2626; }
.node-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }
.node-id { font-size: 0.8rem; font-weight: 600; color: #CBD5E1; }
.node-type-cloud { color: #60A5FA; font-size: 0.7rem; }
.node-type-edge { color: #A78BFA; font-size: 0.7rem; }
.resource-bar { margin-bottom: 7px; }
.bar-row { display: flex; align-items: center; gap: 6px; }
.bar-label { font-size: 0.65rem; color: #64748B; width: 32px; flex-shrink: 0; }
.bar-track { flex: 1; height: 6px; background: #252842; border-radius: 3px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 3px; transition: width 0.3s; }
.bar-fill.cpu { background: linear-gradient(90deg, #3B82F6, #60A5FA); }
.bar-fill.mem { background: linear-gradient(90deg, #7C3AED, #A78BFA); }
.bar-fill.queue { background: linear-gradient(90deg, #D97706, #FBBF24); }
.bar-fill.cpu.high { background: linear-gradient(90deg, #D97706, #FBBF24); }
.bar-fill.cpu.critical { background: linear-gradient(90deg, #DC2626, #F87171); }
.bar-value { font-size: 0.65rem; color: #94A3B8; width: 30px; text-align: right; flex-shrink: 0; }
.node-meta { font-size: 0.65rem; color: #475569; margin-top: 6px; display: flex; gap: 10px; flex-wrap: wrap; }

/* ── Badges ── */
.badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.65rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
}
.badge.active, .badge.completed { background: #064E3B; color: #6EE7B7; }
.badge.idle { background: #1E2235; color: #64748B; }
.badge.busy { background: #1E3A5F; color: #93C5FD; }
.badge.overloaded { background: #7F1D1D; color: #FCA5A5; }
.badge.failed { background: #450A0A; color: #FCA5A5; }
.badge.cloud-badge { background: #1E3A5F; color: #93C5FD; }
.badge.edge-badge { background: #3B0764; color: #DDD6FE; }
.badge.interactive { background: #1E3A5F; color: #93C5FD; }
.badge.batch { background: #431407; color: #FDBA74; }
.badge.data_intensive { background: #2E1065; color: #C4B5FD; }
.badge.best_effort { background: #1E2235; color: #94A3B8; }

/* ── Pipeline flow ── */
.pipeline-container { display: flex; gap: 0; margin: 1rem 0; overflow-x: auto; }
.pipeline-stage {
    flex: 1; min-width: 110px;
    border: 1px solid #252842; background: #1A1D2E;
    border-radius: 0; padding: 10px 8px;
}
.pipeline-stage:first-child { border-radius: 8px 0 0 8px; }
.pipeline-stage:last-child { border-radius: 0 8px 8px 0; }
.stage-header {
    font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; padding: 4px 6px; border-radius: 4px; margin-bottom: 8px; text-align: center;
}
.stage-header.arrived { background: #1e2235; color: #94A3B8; }
.stage-header.scheduling { background: #1E3A5F; color: #93C5FD; }
.stage-header.executing { background: #064E3B; color: #6EE7B7; }
.stage-header.completed { background: #052e16; color: #4ADE80; }
.stage-header.failed { background: #450A0A; color: #FCA5A5; }
.stage-header.missed { background: #431407; color: #FDBA74; }
.task-badges { display: flex; flex-wrap: wrap; gap: 4px; }
.task-badge {
    font-size: 0.6rem; padding: 2px 6px; border-radius: 3px;
    font-family: 'JetBrains Mono', monospace; cursor: pointer;
    white-space: nowrap;
}
.task-badge.interactive { background: #1E3A5F; color: #93C5FD; }
.task-badge.batch { background: #431407; color: #FDBA74; }
.task-badge.data_intensive { background: #2E1065; color: #C4B5FD; }
.task-badge.best_effort { background: #1E2235; color: #94A3B8; }
.task-badge.failed { background: #450A0A; color: #FCA5A5; }

/* ── Topology diagram ── */
.topology-container { background: #131625; border: 1px solid #252842; border-radius: 12px; padding: 20px; margin-bottom: 1rem; overflow-x: auto; }
.topo-row { display: flex; align-items: flex-start; gap: 0; justify-content: center; }
.topo-box {
    background: #1A1D2E; border: 1px solid #252842; border-radius: 8px;
    padding: 12px 16px; text-align: center; min-width: 100px;
}
.topo-box.requests { border-color: #3B82F6; }
.topo-box.gateway { border-color: #6366F1; }
.topo-box.balancer { border-color: #8B5CF6; background: #1f1835; }
.topo-box.cloud { border-color: #1E40AF; }
.topo-box.edge { border-color: #7C3AED; }
.topo-title { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
.topo-title.requests { color: #60A5FA; }
.topo-title.gateway { color: #818CF8; }
.topo-title.balancer { color: #A78BFA; }
.topo-title.cloud { color: #60A5FA; }
.topo-title.edge { color: #A78BFA; }
.topo-label { font-size: 0.75rem; font-weight: 600; color: #CBD5E1; }
.topo-arrow { display: flex; align-items: center; padding: 0 8px; color: #374151; font-size: 1.2rem; align-self: center; }
.topo-col { display: flex; flex-direction: column; gap: 8px; }
.topo-node-mini { font-size: 0.6rem; padding: 3px 6px; border-radius: 4px; white-space: nowrap; }
.topo-node-mini.cloud { background: #1E3A5F; color: #93C5FD; }
.topo-node-mini.edge { background: #3B0764; color: #DDD6FE; }

/* ── Inspector card ── */
.inspector-card { background: #131625; border: 1px solid #252842; border-radius: 10px; padding: 20px; }
.inspector-section { margin: 14px 0; }
.inspector-section-title { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #3B82F6; margin-bottom: 10px; border-bottom: 1px solid #1e2235; padding-bottom: 6px; }
.inspector-row { display: flex; justify-content: space-between; align-items: baseline; padding: 4px 0; }
.inspector-key { font-size: 0.78rem; color: #64748B; }
.inspector-val { font-size: 0.82rem; color: #CBD5E1; font-weight: 500; text-align: right; }
.inspector-val.good { color: #059669; }
.inspector-val.bad { color: #DC2626; }
.inspector-val.warn { color: #D97706; }
.inspector-id { font-size: 1.1rem; font-weight: 700; color: #F1F5F9; font-family: monospace; }
.prov-original { color: #4ADE80; font-size: 0.7rem; }
.prov-derived { color: #FBBF24; font-size: 0.7rem; }
.prov-synthetic { color: #F87171; font-size: 0.7rem; }

/* ── Flow diagram (how it works) ── */
.how-it-works { background: #131625; border: 1px solid #252842; border-radius: 12px; padding: 24px; margin: 1rem 0; }
.how-title { font-size: 1rem; font-weight: 700; color: #F1F5F9; margin-bottom: 20px; text-align: center; }
.flow-steps { display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 0; }
.flow-step { text-align: center; padding: 12px 10px; }
.flow-step-icon { font-size: 1.5rem; margin-bottom: 6px; }
.flow-step-label { font-size: 0.7rem; font-weight: 600; color: #CBD5E1; text-transform: uppercase; letter-spacing: 0.04em; }
.flow-step-desc { font-size: 0.65rem; color: #475569; margin-top: 2px; max-width: 90px; }
.flow-arrow { font-size: 1.2rem; color: #374151; padding: 0 4px; align-self: center; }
.flow-box { background: #1A1D2E; border-radius: 8px; border: 1px solid #252842; padding: 10px; }
.flow-box.highlight { border-color: #3B82F6; background: #0f1a2e; }

/* ── Comparison table ── */
.comp-table { width: 100%; border-collapse: collapse; }
.comp-table th { background: #131625; color: #94A3B8; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; padding: 10px 12px; text-align: left; border-bottom: 2px solid #252842; }
.comp-table td { padding: 9px 12px; font-size: 0.82rem; color: #CBD5E1; border-bottom: 1px solid #1e2235; }
.comp-table tr:hover td { background: #1A1D2E; }
.comp-table td.best { color: #4ADE80; font-weight: 700; background: #052e16; }
.comp-table td.worst { color: #F87171; }
.comp-table td.metric-name { color: #94A3B8; font-size: 0.75rem; }

/* ── Empty state ── */
.empty-state { text-align: center; padding: 60px 20px; }
.empty-state-icon { font-size: 3rem; margin-bottom: 12px; }
.empty-state-title { font-size: 1.1rem; font-weight: 600; color: #CBD5E1; margin-bottom: 8px; }
.empty-state-desc { font-size: 0.85rem; color: #475569; max-width: 400px; margin: 0 auto; }

/* ── Section headers ── */
.section-header { font-size: 0.75rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #64748B; margin: 1.5rem 0 0.75rem; padding-bottom: 6px; border-bottom: 1px solid #1e2235; }

/* ── Conclusion panel ── */
.conclusion-panel { background: #0a1628; border: 1px solid #1E3A5F; border-radius: 10px; padding: 20px; margin-top: 1.5rem; }
.conclusion-title { font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #3B82F6; margin-bottom: 12px; }
.conclusion-text { font-size: 0.88rem; color: #CBD5E1; line-height: 1.6; }
.conclusion-text strong { color: #60A5FA; }

/* ── Scrollbars ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0F1117; }
::-webkit-scrollbar-thumb { background: #252842; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #374151; }
</style>
""", unsafe_allow_html=True)
