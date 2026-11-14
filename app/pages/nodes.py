"""Node Details page — per-resource specs and utilisation."""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from app.runner import get_resources


def render():
    st.markdown("""
<div class="page-header">
  <div class="page-title">🖥️ Node Details</div>
  <div class="page-subtitle">Cloud VMs and Edge nodes — static specs and simulation utilisation</div>
</div>""", unsafe_allow_html=True)

    resources_summary = get_resources()
    result = st.session_state.get("sim_result")

    # Build per-resource utilisation averages from sim
    util_avg = {}
    task_count_by_res = {}
    if result:
        for u in result["utilisation"]:
            rid = u["resource_id"]
            if rid not in util_avg:
                util_avg[rid] = {"cpu": [], "mem": [], "queue": [], "in_service": []}
            util_avg[rid]["cpu"].append(u["cpu_utilization"])
            util_avg[rid]["mem"].append(u["memory_utilization"])
            util_avg[rid]["queue"].append(u["queue_length"])
            util_avg[rid]["in_service"].append(u["in_service"])
        for t in result["tasks"]:
            rid = t.get("resource_id", "")
            task_count_by_res[rid] = task_count_by_res.get(rid, 0) + 1

    tab_all, tab_cloud, tab_edge = st.tabs(["All Resources", "☁ Cloud VMs", "🔮 Edge Nodes"])

    def _render_resource_grid(res_list):
        for r in res_list:
            rid = r["resource_id"]
            rtype = r["type"]
            icon = "☁" if rtype == "cloud" else "🔮"
            u = util_avg.get(rid, {})
            avg_cpu = float(np.mean(u.get("cpu", [0]))) * 100
            avg_mem = float(np.mean(u.get("mem", [0]))) * 100
            avg_queue = float(np.mean(u.get("queue", [0])))
            avg_in_svc = float(np.mean(u.get("in_service", [0])))
            task_count = task_count_by_res.get(rid, 0)

            cpu_cls = "critical" if avg_cpu > 80 else ("high" if avg_cpu > 50 else "")
            card_cls = " load-critical" if avg_cpu > 80 else (" load-high" if avg_cpu > 50 else "")

            with st.container():
                st.markdown(f"""
<div class="node-card {rtype}{card_cls}" style="max-width:100%;flex:none">
  <div class="node-header">
    <span class="node-id" style="font-size:0.9rem">{icon} {rid}</span>
    <span class="badge {'cloud-badge' if rtype=='cloud' else 'edge-badge'}">{rtype.upper()}</span>
  </div>
  <div style="display:flex;gap:24px;flex-wrap:wrap;margin-top:10px">
    <div style="flex:1;min-width:180px">
      <div style="font-size:0.65rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px">Utilisation (avg over simulation)</div>
      <div class="resource-bar">
        <div class="bar-row">
          <span class="bar-label" style="width:50px">CPU</span>
          <div class="bar-track" style="height:10px"><div class="bar-fill cpu {cpu_cls}" style="width:{min(avg_cpu,100):.1f}%"></div></div>
          <span class="bar-value" style="width:40px">{avg_cpu:.1f}%</span>
        </div>
      </div>
      <div class="resource-bar">
        <div class="bar-row">
          <span class="bar-label" style="width:50px">Memory</span>
          <div class="bar-track" style="height:10px"><div class="bar-fill mem" style="width:{min(avg_mem,100):.1f}%"></div></div>
          <span class="bar-value" style="width:40px">{avg_mem:.1f}%</span>
        </div>
      </div>
      <div class="resource-bar">
        <div class="bar-row">
          <span class="bar-label" style="width:50px">Queue</span>
          <div class="bar-track" style="height:10px"><div class="bar-fill queue" style="width:{min(avg_queue/8*100,100):.1f}%"></div></div>
          <span class="bar-value" style="width:40px">{avg_queue:.1f}</span>
        </div>
      </div>
    </div>
    <div style="flex:1;min-width:180px">
      <div style="font-size:0.65rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px">Static Specifications</div>
      <table style="font-size:0.75rem;width:100%;border-collapse:collapse">
        <tr><td style="color:#64748B;padding:2px 0">CPU Capacity</td><td style="color:#CBD5E1;text-align:right">{int(r['mips'])} MIPS</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">CPU Cores</td><td style="color:#CBD5E1;text-align:right">{r['cores']}</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Memory</td><td style="color:#CBD5E1;text-align:right">{int(r['memory_mb']//1024)} GB ({int(r['memory_mb'])} MB)</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Bandwidth</td><td style="color:#CBD5E1;text-align:right">{int(r['bandwidth_mbps'])} Mbps</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Latency</td><td style="color:#CBD5E1;text-align:right">{r['latency_ms']} ms</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Idle Power</td><td style="color:#CBD5E1;text-align:right">{r['idle_w']} W</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Max Power</td><td style="color:#CBD5E1;text-align:right">{r['max_w']} W</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Cost Rate</td><td style="color:#CBD5E1;text-align:right">{r['cost_per_s']:.6f} CU/s</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Queue Cap.</td><td style="color:#CBD5E1;text-align:right">{r['queue_capacity']} tasks</td></tr>
      </table>
    </div>
    <div style="flex:1;min-width:140px">
      <div style="font-size:0.65rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:8px">Simulation Stats</div>
      <table style="font-size:0.75rem;width:100%;border-collapse:collapse">
        <tr><td style="color:#64748B;padding:2px 0">Tasks Processed</td><td style="color:#CBD5E1;text-align:right">{task_count}</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Avg In-Service</td><td style="color:#CBD5E1;text-align:right">{avg_in_svc:.1f}</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Peak CPU</td><td style="color:#CBD5E1;text-align:right">{max(u.get('cpu',[0]))*100:.1f}%</td></tr>
        <tr><td style="color:#64748B;padding:2px 0">Peak Queue</td><td style="color:#CBD5E1;text-align:right">{max(u.get('queue',[0]))}</td></tr>
      </table>
    </div>
  </div>
</div>
<div style="margin-bottom:12px"></div>""", unsafe_allow_html=True)

    with tab_all:
        _render_resource_grid(resources_summary["resources"])

    with tab_cloud:
        cloud = [r for r in resources_summary["resources"] if r["type"] == "cloud"]
        _render_resource_grid(cloud)

    with tab_edge:
        edge = [r for r in resources_summary["resources"] if r["type"] == "edge"]
        _render_resource_grid(edge)

    # ── Comparison chart ──────────────────────────────────────────────────────
    if result:
        st.markdown("""<div class="section-header">CPU Utilisation per Node (simulation average)</div>""", unsafe_allow_html=True)
        rids = [r["resource_id"] for r in resources_summary["resources"]]
        cpu_avgs = [float(np.mean(util_avg.get(rid, {}).get("cpu", [0]))) * 100 for rid in rids]
        colors = ["#3B82F6" if "cloud" in rid else "#A78BFA" for rid in rids]

        fig = go.Figure(go.Bar(
            x=rids, y=cpu_avgs,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in cpu_avgs], textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=50, r=10, t=20, b=60),
            yaxis=dict(title="Avg CPU (%)", range=[0, 110]),
            xaxis_tickangle=-30, font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Task distribution
        st.markdown("""<div class="section-header">Task Distribution Across Nodes</div>""", unsafe_allow_html=True)
        task_counts = [task_count_by_res.get(rid, 0) for rid in rids]
        fig2 = go.Figure(go.Bar(
            x=rids, y=task_counts,
            marker_color=colors,
            text=task_counts, textposition="outside",
        ))
        fig2.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=50, r=10, t=20, b=60),
            yaxis_title="Tasks Processed", xaxis_tickangle=-30, font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.markdown("""
<div style="background:#1A1D2E;border:1px solid #252842;border-radius:8px;padding:14px;margin-top:1rem;font-size:0.82rem;color:#64748B;text-align:center">
Run a simulation on the Overview page to see per-node utilisation statistics.
</div>""", unsafe_allow_html=True)
