"""Home page — overview, controls, and how-it-works explainer."""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from app.runner import (
    get_config, get_resources, run_simulation_cached, generate_tasks_cached,
    SCENARIO_MAP, ALG_MAP
)


CATEGORY_COLORS = {
    "interactive": "#3B82F6",
    "batch": "#F97316",
    "data_intensive": "#8B5CF6",
    "best_effort": "#64748B",
}


def _metric_card(label: str, value: str, icon: str = "", delta: str = "", delta_good: bool = True) -> str:
    delta_cls = "positive" if delta_good else "negative"
    delta_html = f'<div class="metric-delta {delta_cls}">{delta}</div>' if delta else ""
    return f"""
<div class="metric-card">
  <div class="metric-icon">{icon}</div>
  <div class="metric-label">{label}</div>
  <div class="metric-value">{value}</div>
  {delta_html}
</div>"""


def _flow_diagram():
    return """
<div class="how-it-works">
  <div class="how-title">How QDAAM Works — Request Lifecycle</div>
  <div class="flow-steps">
    <div class="flow-step">
      <div class="flow-box">
        <div class="flow-step-icon">🗄️</div>
        <div class="flow-step-label">Borg Dataset</div>
        <div class="flow-step-desc">121,535 Google task traces</div>
      </div>
    </div>
    <div class="flow-arrow">→</div>
    <div class="flow-step">
      <div class="flow-box">
        <div class="flow-step-icon">🔄</div>
        <div class="flow-step-label">Request Gateway</div>
        <div class="flow-step-desc">Tasks arrive via Poisson process</div>
      </div>
    </div>
    <div class="flow-arrow">→</div>
    <div class="flow-step">
      <div class="flow-box highlight">
        <div class="flow-step-icon">🧠</div>
        <div class="flow-step-label">QDAAM Scheduler</div>
        <div class="flow-step-desc">Adaptive weights + urgency-aware</div>
      </div>
    </div>
    <div class="flow-arrow">→</div>
    <div class="flow-step">
      <div class="flow-box">
        <div class="flow-step-icon">☁️</div>
        <div class="flow-step-label">Cloud VMs (8)</div>
        <div class="flow-step-desc">High capacity, 20–25ms latency</div>
      </div>
    </div>
    <div class="flow-arrow">+</div>
    <div class="flow-step">
      <div class="flow-box">
        <div class="flow-step-icon">🔮</div>
        <div class="flow-step-label">Edge Nodes (2)</div>
        <div class="flow-step-desc">Low latency, 5ms, local compute</div>
      </div>
    </div>
    <div class="flow-arrow">→</div>
    <div class="flow-step">
      <div class="flow-box">
        <div class="flow-step-icon">📊</div>
        <div class="flow-step-label">Metrics</div>
        <div class="flow-step-desc">Response time, cost, energy, SLA</div>
      </div>
    </div>
  </div>
</div>"""


def _topology_html(resources_summary):
    cloud = [r for r in resources_summary["resources"] if r["type"] == "cloud"]
    edge = [r for r in resources_summary["resources"] if r["type"] == "edge"]

    cloud_nodes = "".join(
        f'<div class="topo-node-mini cloud">☁ {r["resource_id"]}<br><span style="color:#475569">{int(r["mips"])} MIPS · {int(r["memory_mb"]//1024)}GB</span></div>'
        for r in cloud
    )
    edge_nodes = "".join(
        f'<div class="topo-node-mini edge">🔮 {r["resource_id"]}<br><span style="color:#475569">{int(r["mips"])} MIPS · {int(r["memory_mb"]//1024)}GB</span></div>'
        for r in edge
    )

    return f"""
<div class="topology-container">
  <div style="text-align:center;font-size:0.65rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#64748B;margin-bottom:16px;">Infrastructure Topology</div>
  <div class="topo-row">
    <div class="topo-box requests" style="align-self:center">
      <div class="topo-title requests">Incoming</div>
      <div class="topo-label">Requests</div>
      <div style="font-size:0.65rem;color:#475569;margin-top:4px">Borg Traces</div>
    </div>
    <div class="topo-arrow">→</div>
    <div class="topo-box gateway" style="align-self:center">
      <div class="topo-title gateway">Gateway</div>
      <div class="topo-label">Request<br>Router</div>
    </div>
    <div class="topo-arrow">→</div>
    <div class="topo-box balancer" style="align-self:center">
      <div class="topo-title balancer">Scheduler</div>
      <div class="topo-label">QDAAM<br>Load Balancer</div>
    </div>
    <div class="topo-arrow">→</div>
    <div class="topo-col">
      <div style="font-size:0.65rem;font-weight:700;color:#60A5FA;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px">☁ Cloud VMs</div>
      {cloud_nodes}
    </div>
    <div style="padding:0 16px;align-self:center;color:#374151;font-size:0.8rem">+</div>
    <div class="topo-col">
      <div style="font-size:0.65rem;font-weight:700;color:#A78BFA;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px">🔮 Edge Nodes</div>
      {edge_nodes}
    </div>
  </div>
</div>"""


def _node_cards_html(resources_summary, util_by_resource: dict = None):
    cards = []
    for r in resources_summary["resources"]:
        rid = r["resource_id"]
        rtype = r["type"]
        cpu_pct = 0.0
        mem_pct = 0.0
        queue = 0
        if util_by_resource and rid in util_by_resource:
            u = util_by_resource[rid]
            cpu_pct = u.get("cpu_utilization", 0) * 100
            mem_pct = u.get("memory_utilization", 0) * 100
            queue = u.get("queue_length", 0)

        load_cls = ""
        if cpu_pct > 80:
            load_cls = " load-critical"
        elif cpu_pct > 50:
            load_cls = " load-high"

        cpu_cls = "critical" if cpu_pct > 80 else ("high" if cpu_pct > 50 else "")
        icon = "☁" if rtype == "cloud" else "🔮"
        type_badge = f'<span class="node-type-{"cloud" if rtype=="cloud" else "edge"}">{rtype.upper()}</span>'

        status = "ACTIVE" if cpu_pct > 0 else "IDLE"
        status_cls = "busy" if cpu_pct > 0 else "idle"

        cards.append(f"""
<div class="node-card {rtype}{load_cls}">
  <div class="node-header">
    <span class="node-id">{icon} {rid}</span>
    <span class="badge {status_cls}">{status}</span>
  </div>
  {type_badge}
  <div style="margin-top:8px">
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">CPU</span>
        <div class="bar-track"><div class="bar-fill cpu {cpu_cls}" style="width:{min(cpu_pct,100):.0f}%"></div></div>
        <span class="bar-value">{cpu_pct:.0f}%</span>
      </div>
    </div>
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">MEM</span>
        <div class="bar-track"><div class="bar-fill mem" style="width:{min(mem_pct,100):.0f}%"></div></div>
        <span class="bar-value">{mem_pct:.0f}%</span>
      </div>
    </div>
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">Queue</span>
        <div class="bar-track"><div class="bar-fill queue" style="width:{min(queue/10*100,100):.0f}%"></div></div>
        <span class="bar-value">{queue}</span>
      </div>
    </div>
  </div>
  <div class="node-meta">
    <span>{int(r['mips'])} MIPS</span>
    <span>{int(r['memory_mb']//1024)} GB</span>
    <span>{r['latency_ms']} ms</span>
  </div>
</div>""")

    return f'<div class="nodes-grid">{"".join(cards)}</div>'


def render():
    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
<div class="page-header">
  <div class="page-title">⚡ QDAAM — AI-Based Cloud-Edge Task Scheduler</div>
  <div class="page-subtitle">Real-time simulation powered by Google Borg 2019 workload traces · Discrete-event engine · 10 resources (8 Cloud + 2 Edge)</div>
</div>""", unsafe_allow_html=True)

    # ── Sidebar controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚙️ Simulation Controls")
        scenario_display = st.selectbox(
            "Workload Scenario", list(SCENARIO_MAP.keys()), index=1,
            help="Scenario controls arrival rate, deadline tightness, and priority mix"
        )
        n_tasks = st.slider("Number of Tasks", 20, 200, 50, 10)
        algorithm_display = st.selectbox(
            "Scheduling Algorithm", list(ALG_MAP.keys()), index=4,
            help="QDAAM is the proposed adaptive metaheuristic"
        )
        seed = st.number_input("Random Seed", value=42, min_value=0, max_value=9999)
        st.markdown("---")
        run_btn = st.button("▶ RUN SIMULATION", type="primary", use_container_width=True)
        compare_btn = st.button("⚡ COMPARE ALL ALGORITHMS", use_container_width=True)
        st.markdown("---")
        st.markdown("""
<div style="font-size:0.7rem;color:#475569">
<b style="color:#64748B">Algorithm Guide</b><br>
🟢 QDAAM — Proposed adaptive AI<br>
🔵 Least Loaded — Greedy baseline<br>
🟡 Min-Min — Completion time opt.<br>
🟠 Round Robin — Simple rotation<br>
🔴 FCFS — First come first served
</div>""", unsafe_allow_html=True)

    scenario_key = SCENARIO_MAP[scenario_display]
    algorithm_key = ALG_MAP[algorithm_display]

    # Trigger simulation
    if run_btn:
        with st.spinner(f"Running {algorithm_display} on {n_tasks} Borg tasks…"):
            try:
                result = run_simulation_cached(scenario_key, n_tasks, algorithm_key, int(seed))
                st.session_state["sim_result"] = result
                st.session_state["sim_params"] = {
                    "scenario": scenario_display, "n_tasks": n_tasks,
                    "algorithm": algorithm_display, "seed": int(seed)
                }
                st.success(f"✓ Simulation complete — {result['stats']['n_completed']}/{result['stats']['n_submitted']} tasks completed")
            except Exception as e:
                st.error(f"Simulation error: {e}")

    if compare_btn:
        st.session_state["trigger_compare"] = True
        st.info("Switch to **Algorithm Comparison** page to view results.")

    # ── Show results or explainer ─────────────────────────────────────────────
    result = st.session_state.get("sim_result")

    if result is None:
        # How it works
        st.markdown(_flow_diagram(), unsafe_allow_html=True)

        resources = get_resources()
        st.markdown(_topology_html(resources), unsafe_allow_html=True)

        st.markdown("""
<div class="empty-state">
  <div class="empty-state-icon">🚀</div>
  <div class="empty-state-title">Configure and run a simulation to see live results</div>
  <div class="empty-state-desc">Select a scenario, task count, and algorithm in the sidebar, then click <strong>RUN SIMULATION</strong>.</div>
</div>""", unsafe_allow_html=True)
        return

    # ── Metric cards ──────────────────────────────────────────────────────────
    stats = result["stats"]
    params = st.session_state.get("sim_params", {})

    cards_html = '<div class="metric-row">'
    cards_html += _metric_card("Total Tasks", str(stats["n_submitted"]), "📋")
    cards_html += _metric_card("Completed", str(stats["n_completed"]), "✅",
                               delta=f"{stats['n_completed']/max(stats['n_submitted'],1)*100:.0f}% success", delta_good=True)
    cards_html += _metric_card("Failed", str(stats["n_failed"]), "❌",
                               delta="0 silent drops" if stats["n_failed"] == 0 else "", delta_good=True)
    cards_html += _metric_card("Avg Response Time", f"{stats['avg_response_s']:.2f}s", "⏱️")
    cards_html += _metric_card("Deadline Met", f"{stats['deadline_satisfaction']*100:.1f}%", "🎯",
                               delta="✓ SLA satisfied" if stats["deadline_satisfaction"] > 0.9 else "⚠ SLA pressure",
                               delta_good=stats["deadline_satisfaction"] > 0.9)
    cards_html += '</div>'
    st.markdown(cards_html, unsafe_allow_html=True)

    # ── Second row ────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Avg Cost", f"{stats['avg_cost']:.6f} CU", help="Cost units per task")
    with col2:
        st.metric("Total Energy", f"{stats['total_energy_kwh']*1000:.3f} Wh", help="Total energy consumed")
    with col3:
        st.metric("Load Imbalance", f"{stats['load_imbalance']:.3f}", help="Lower = better distribution")
    with col4:
        st.metric("Throughput", f"{stats['throughput']:.3f} tasks/s")

    # ── Algorithm + Scenario info ─────────────────────────────────────────────
    st.markdown(f"""
<div style="background:#1A1D2E;border:1px solid #252842;border-radius:8px;padding:12px 16px;margin:0.5rem 0;display:flex;gap:24px;flex-wrap:wrap">
  <span style="font-size:0.75rem;color:#64748B">Algorithm: <strong style="color:#60A5FA">{params.get('algorithm','')}</strong></span>
  <span style="font-size:0.75rem;color:#64748B">Scenario: <strong style="color:#A78BFA">{params.get('scenario','')}</strong></span>
  <span style="font-size:0.75rem;color:#64748B">Tasks: <strong style="color:#CBD5E1">{params.get('n_tasks','')}</strong></span>
  <span style="font-size:0.75rem;color:#64748B">Seed: <strong style="color:#CBD5E1">{params.get('seed','')}</strong></span>
  <span style="font-size:0.75rem;color:#64748B">Wall clock: <strong style="color:#CBD5E1">{result['wall_clock_s']:.2f}s</strong></span>
</div>""", unsafe_allow_html=True)

    # ── Topology with utilisation ─────────────────────────────────────────────
    resources = get_resources()
    # Build per-resource last-known utilisation from util samples
    util_by_resource = {}
    for u in result["utilisation"]:
        util_by_resource[u["resource_id"]] = u
    st.markdown(_topology_html(resources), unsafe_allow_html=True)
    st.markdown("""<div class="section-header">Node Status (avg over simulation)</div>""", unsafe_allow_html=True)
    # Compute avg utilisation per resource
    util_avg = {}
    for u in result["utilisation"]:
        rid = u["resource_id"]
        if rid not in util_avg:
            util_avg[rid] = {"cpu": [], "mem": [], "queue": []}
        util_avg[rid]["cpu"].append(u["cpu_utilization"])
        util_avg[rid]["mem"].append(u["memory_utilization"])
        util_avg[rid]["queue"].append(u["queue_length"])
    util_summary = {
        rid: {
            "cpu_utilization": np.mean(v["cpu"]),
            "memory_utilization": np.mean(v["mem"]),
            "queue_length": int(np.mean(v["queue"])),
        }
        for rid, v in util_avg.items()
    }
    st.markdown(_node_cards_html(resources, util_summary), unsafe_allow_html=True)

    # ── Pipeline view ─────────────────────────────────────────────────────────
    tasks_records = result["tasks"]
    status_groups: dict = {
        "ARRIVED": [], "SCHEDULING": [], "EXECUTING": [], "COMPLETED": [], "MISSED": [], "FAILED": []
    }
    for t in tasks_records:
        s = t["status"]
        cat = t.get("category", "batch")
        tid_short = t["task_id"][:12]
        badge = f'<span class="task-badge {cat}" title="{t["task_id"]}">{tid_short}</span>'
        if s == "completed":
            status_groups["COMPLETED"].append(badge)
        elif s == "deadline_missed":
            status_groups["MISSED"].append(badge)
        elif s.startswith("failed"):
            status_groups["FAILED"].append(badge)
        elif s == "dispatched":
            status_groups["EXECUTING"].append(badge)
        else:
            status_groups["SCHEDULING"].append(badge)

    def _stage(label, badges, header_cls):
        joined = "".join(badges[:20])
        more = f'<span style="color:#475569;font-size:0.6rem"> +{len(badges)-20} more</span>' if len(badges) > 20 else ""
        return f"""
<div class="pipeline-stage">
  <div class="stage-header {header_cls}">{label} ({len(badges)})</div>
  <div class="task-badges">{joined}{more}</div>
</div>"""

    pipeline_html = '<div class="pipeline-container">'
    pipeline_html += _stage("COMPLETED", status_groups["COMPLETED"], "completed")
    pipeline_html += _stage("DEADLINE MISSED", status_groups["MISSED"], "missed")
    pipeline_html += _stage("FAILED", status_groups["FAILED"], "failed")
    pipeline_html += '</div>'

    st.markdown("""<div class="section-header">Task Outcomes by Category</div>""", unsafe_allow_html=True)
    st.markdown(pipeline_html, unsafe_allow_html=True)

    # ── Response time distribution chart ─────────────────────────────────────
    st.markdown("""<div class="section-header">Response Time Distribution</div>""", unsafe_allow_html=True)
    df = pd.DataFrame(tasks_records)
    df_fin = df[df["status"].isin(["completed", "deadline_missed"])]
    if not df_fin.empty:
        fig = go.Figure()
        for cat, color in CATEGORY_COLORS.items():
            sub = df_fin[df_fin["category"] == cat]
            if not sub.empty:
                fig.add_trace(go.Histogram(
                    x=sub["response_s"], name=cat.replace("_", " ").title(),
                    marker_color=color, opacity=0.75, nbinsx=20,
                ))
        fig.update_layout(
            template="plotly_dark", barmode="overlay",
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            xaxis_title="Response Time (s)", yaxis_title="Count",
            font=dict(size=11),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Recent scheduling decisions ───────────────────────────────────────────
    if result["decisions"]:
        st.markdown("""<div class="section-header">Scheduling Decisions</div>""", unsafe_allow_html=True)
        dec_rows = []
        for d in result["decisions"][:20]:
            dec_rows.append({
                "Time (s)": f"{d['time']:.1f}",
                "Tasks Scheduled": d["n_tasks"],
                "Algorithm": d["algorithm"].upper(),
                "Overhead (ms)": f"{d['overhead_ms']:.1f}",
                "Evaluations": d["evaluations"],
                "Obj. Value": f"{d['objective_value']:.4f}" if d["objective_value"] else "—",
            })
        st.dataframe(pd.DataFrame(dec_rows), use_container_width=True, hide_index=True)
