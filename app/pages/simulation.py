"""Live Simulation page — topology, pipeline, activity log, charts."""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


CATEGORY_COLORS = {
    "interactive": "#3B82F6",
    "batch": "#F97316",
    "data_intensive": "#8B5CF6",
    "best_effort": "#64748B",
}

PRIORITY_LABELS = {0: "Low", 1: "Medium", 2: "High"}


def _node_card(r_info, avg_cpu=0.0, avg_mem=0.0, avg_queue=0.0, task_count=0):
    rtype = r_info["type"]
    rid = r_info["resource_id"]
    icon = "☁" if rtype == "cloud" else "🔮"
    cpu_pct = avg_cpu * 100
    mem_pct = avg_mem * 100
    cpu_cls = "critical" if cpu_pct > 80 else ("high" if cpu_pct > 50 else "")
    card_cls = " load-critical" if cpu_pct > 80 else (" load-high" if cpu_pct > 50 else "")
    status = "ACTIVE" if task_count > 0 or cpu_pct > 1 else "IDLE"
    status_cls = "busy" if task_count > 0 else "idle"

    return f"""
<div class="node-card {rtype}{card_cls}">
  <div class="node-header">
    <span class="node-id">{icon} {rid}</span>
    <span class="badge {status_cls}">{status}</span>
  </div>
  <span class="badge {'cloud-badge' if rtype=='cloud' else 'edge-badge'}">{rtype.upper()}</span>
  <div style="margin-top:10px">
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">CPU</span>
        <div class="bar-track"><div class="bar-fill cpu {cpu_cls}" style="width:{min(cpu_pct,100):.1f}%"></div></div>
        <span class="bar-value">{cpu_pct:.1f}%</span>
      </div>
    </div>
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">MEM</span>
        <div class="bar-track"><div class="bar-fill mem" style="width:{min(mem_pct,100):.1f}%"></div></div>
        <span class="bar-value">{mem_pct:.1f}%</span>
      </div>
    </div>
    <div class="resource-bar">
      <div class="bar-row">
        <span class="bar-label">Queue</span>
        <div class="bar-track"><div class="bar-fill queue" style="width:{min(avg_queue/8*100,100):.1f}%"></div></div>
        <span class="bar-value">{avg_queue:.1f}</span>
      </div>
    </div>
  </div>
  <div class="node-meta">
    <span>{int(r_info['mips'])} MIPS</span>
    <span>{int(r_info['memory_mb']//1024)} GB</span>
    <span>⚡{r_info['latency_ms']}ms</span>
    <span>🔄{task_count} tasks</span>
  </div>
</div>"""


def render():
    st.markdown("""
<div class="page-header">
  <div class="page-title">▶ Live Simulation</div>
  <div class="page-subtitle">Infrastructure topology · Request pipeline · Resource utilisation over time</div>
</div>""", unsafe_allow_html=True)

    result = st.session_state.get("sim_result")
    if result is None:
        st.markdown("""
<div class="empty-state">
  <div class="empty-state-icon">▶️</div>
  <div class="empty-state-title">No simulation has been run yet</div>
  <div class="empty-state-desc">Go to the <strong>Overview</strong> page and click <strong>RUN SIMULATION</strong>.</div>
</div>""", unsafe_allow_html=True)
        return

    from app.runner import get_resources
    resources_summary = get_resources()
    tasks_records = result["tasks"]
    util_samples = result["utilisation"]
    stats = result["stats"]
    params = st.session_state.get("sim_params", {})

    # ── Compute per-resource stats ────────────────────────────────────────────
    util_by_res: dict = {}
    for u in util_samples:
        rid = u["resource_id"]
        if rid not in util_by_res:
            util_by_res[rid] = {"cpu": [], "mem": [], "queue": []}
        util_by_res[rid]["cpu"].append(u["cpu_utilization"])
        util_by_res[rid]["mem"].append(u["memory_utilization"])
        util_by_res[rid]["queue"].append(u["queue_length"])

    task_count_by_res: dict = {}
    for t in tasks_records:
        rid = t.get("resource_id", "")
        task_count_by_res[rid] = task_count_by_res.get(rid, 0) + 1

    # ── Topology / Node cards ─────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Infrastructure Topology — Node Status</div>""", unsafe_allow_html=True)

    cloud_res = [r for r in resources_summary["resources"] if r["type"] == "cloud"]
    edge_res = [r for r in resources_summary["resources"] if r["type"] == "edge"]

    # Cloud VMs
    st.markdown('<div style="font-size:0.75rem;font-weight:700;color:#60A5FA;margin-bottom:8px">☁ CLOUD VMs</div>', unsafe_allow_html=True)
    cloud_cards = ""
    for r in cloud_res:
        rid = r["resource_id"]
        u = util_by_res.get(rid, {"cpu": [0], "mem": [0], "queue": [0]})
        cloud_cards += _node_card(r, np.mean(u["cpu"]), np.mean(u["mem"]), np.mean(u["queue"]), task_count_by_res.get(rid, 0))
    st.markdown(f'<div class="nodes-grid">{cloud_cards}</div>', unsafe_allow_html=True)

    # Edge nodes
    st.markdown('<div style="font-size:0.75rem;font-weight:700;color:#A78BFA;margin:12px 0 8px">🔮 EDGE NODES</div>', unsafe_allow_html=True)
    edge_cards = ""
    for r in edge_res:
        rid = r["resource_id"]
        u = util_by_res.get(rid, {"cpu": [0], "mem": [0], "queue": [0]})
        edge_cards += _node_card(r, np.mean(u["cpu"]), np.mean(u["mem"]), np.mean(u["queue"]), task_count_by_res.get(rid, 0))
    st.markdown(f'<div class="nodes-grid">{edge_cards}</div>', unsafe_allow_html=True)

    # ── Resource utilisation over time ────────────────────────────────────────
    st.markdown("""<div class="section-header">CPU Utilisation Over Time</div>""", unsafe_allow_html=True)
    if util_samples:
        df_util = pd.DataFrame(util_samples)
        fig_util = go.Figure()
        all_rids = df_util["resource_id"].unique()
        for rid in sorted(all_rids):
            sub = df_util[df_util["resource_id"] == rid].sort_values("time")
            rtype = "cloud" if "cloud" in rid else "edge"
            color = "#3B82F6" if rtype == "cloud" else "#A78BFA"
            dash = "solid" if rtype == "cloud" else "dash"
            fig_util.add_trace(go.Scatter(
                x=sub["time"], y=sub["cpu_utilization"] * 100,
                name=rid, line=dict(color=color, dash=dash, width=1.5),
                hovertemplate="%{y:.1f}%<extra>" + rid + "</extra>",
            ))
        fig_util.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=50, r=20, t=20, b=40),
            yaxis=dict(title="CPU Utilisation (%)", range=[0, 110]),
            xaxis_title="Simulation Time (s)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=10)),
            font=dict(size=11),
        )
        st.plotly_chart(fig_util, use_container_width=True)
    else:
        st.info("No utilisation samples collected.")

    # ── Pipeline view ─────────────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Request Pipeline — Task Outcomes</div>""", unsafe_allow_html=True)

    df = pd.DataFrame(tasks_records)

    # Category breakdown
    col1, col2 = st.columns(2)
    with col1:
        cat_counts = df.groupby("category").size().reset_index(name="count")
        fig_cat = px.pie(cat_counts, values="count", names="category",
                         color_discrete_map=CATEGORY_COLORS,
                         hole=0.5)
        fig_cat.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=240, margin=dict(l=10, r=10, t=30, b=10),
            title=dict(text="Task Categories", font=dict(size=12), x=0.5),
            showlegend=True, legend=dict(font=dict(size=10)),
            font=dict(size=11),
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col2:
        status_counts = df.groupby("status").size().reset_index(name="count")
        status_colors = {
            "completed": "#059669", "deadline_missed": "#D97706",
            "failed_no_resource": "#DC2626", "failed_requeue_exhausted": "#7F1D1D",
            "failed_horizon": "#450A0A", "pending": "#64748B", "dispatched": "#3B82F6",
        }
        colors = [status_colors.get(s, "#94A3B8") for s in status_counts["status"]]
        fig_status = px.bar(status_counts, x="status", y="count", color="status",
                            color_discrete_map=status_colors)
        fig_status.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=240, margin=dict(l=50, r=10, t=30, b=60),
            title=dict(text="Task Status Distribution", font=dict(size=12), x=0.5),
            showlegend=False, xaxis_tickangle=-30,
            font=dict(size=11),
        )
        st.plotly_chart(fig_status, use_container_width=True)

    # ── Response time by resource ─────────────────────────────────────────────
    st.markdown("""<div class="section-header">Response Time by Resource</div>""", unsafe_allow_html=True)
    df_fin = df[df["status"].isin(["completed", "deadline_missed"])]
    if not df_fin.empty:
        fig_box = go.Figure()
        for rid in sorted(df_fin["resource_id"].unique()):
            sub = df_fin[df_fin["resource_id"] == rid]
            rtype = "cloud" if "cloud" in rid else "edge"
            color = "#3B82F6" if rtype == "cloud" else "#A78BFA"
            fig_box.add_trace(go.Box(
                y=sub["response_s"], name=rid,
                marker_color=color, line_color=color,
                boxpoints="outliers",
            ))
        fig_box.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=50, r=10, t=20, b=60),
            yaxis_title="Response Time (s)", xaxis_tickangle=-30,
            font=dict(size=11),
        )
        st.plotly_chart(fig_box, use_container_width=True)

    # ── Queue length over time ────────────────────────────────────────────────
    if util_samples:
        st.markdown("""<div class="section-header">Queue Length Over Time</div>""", unsafe_allow_html=True)
        df_util = pd.DataFrame(util_samples)
        fig_q = go.Figure()
        for rid in sorted(df_util["resource_id"].unique()):
            sub = df_util[df_util["resource_id"] == rid].sort_values("time")
            rtype = "cloud" if "cloud" in rid else "edge"
            color = "#3B82F6" if rtype == "cloud" else "#A78BFA"
            fig_q.add_trace(go.Scatter(
                x=sub["time"], y=sub["queue_length"],
                name=rid, line=dict(color=color, width=1.5),
                fill="tozeroy", fillcolor=color.replace(")", ",0.07)").replace("rgb", "rgba") if color.startswith("rgb") else color + "12",
            ))
        fig_q.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=250, margin=dict(l=50, r=20, t=20, b=40),
            yaxis_title="Queue Length (tasks)", xaxis_title="Simulation Time (s)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(size=10)),
            font=dict(size=11),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    # ── Scheduling activity log ───────────────────────────────────────────────
    st.markdown("""<div class="section-header">Scheduling Activity Log</div>""", unsafe_allow_html=True)
    df_fin_sorted = df_fin.sort_values("completion_time") if not df_fin.empty else df_fin
    log_rows = []
    for _, row in df_fin_sorted.head(50).iterrows():
        dl_met = "✅ MET" if row["deadline_met"] else "❌ MISSED"
        log_rows.append({
            "Task ID": row["task_id"][:16],
            "Category": row["category"].replace("_", " ").title(),
            "Priority": PRIORITY_LABELS.get(int(row["priority"]), str(row["priority"])),
            "Resource": row["resource_id"],
            "Wait (s)": f"{row['wait_s']:.2f}",
            "Exec (s)": f"{row['exec_s']:.2f}",
            "Net (s)": f"{row['network_s']:.2f}",
            "Response (s)": f"{row['response_s']:.2f}",
            "Deadline": dl_met,
            "Cost (CU)": f"{row['cost']:.6f}",
        })
    if log_rows:
        st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True, height=350)
    else:
        st.info("No completed tasks to display.")
