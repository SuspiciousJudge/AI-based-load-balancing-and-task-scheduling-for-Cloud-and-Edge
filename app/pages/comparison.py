"""Algorithm Comparison page — same workload, all algorithms, real measured results."""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from app.runner import run_comparison_cached, SCENARIO_MAP, ALG_MAP


ALGO_COLORS = {
    "FCFS": "#EF4444",
    "Round Robin": "#F97316",
    "Min-Min": "#EAB308",
    "Least Loaded": "#3B82F6",
    "QDAAM": "#10B981",
}

METRICS = [
    ("avg_response_s", "Avg Response Time", "s", "lower"),
    ("deadline_satisfaction", "Deadline Satisfaction", "%", "higher"),
    ("avg_cost", "Avg Cost per Task", "CU", "lower"),
    ("total_energy_kwh", "Total Energy", "kWh", "lower"),
    ("load_imbalance", "Load Imbalance", "", "lower"),
    ("throughput", "Throughput", "tasks/s", "higher"),
    ("mean_cpu_utilization", "Mean CPU Utilisation", "%", "higher"),
    ("n_failed", "Failed Tasks", "", "lower"),
]


def _fmt_val(key, val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if key == "deadline_satisfaction":
        return f"{val*100:.1f}%"
    if key == "mean_cpu_utilization":
        return f"{val*100:.1f}%"
    if key in ("avg_response_s", "total_energy_kwh", "avg_cost"):
        return f"{val:.4f}"
    if key == "load_imbalance":
        return f"{val:.4f}"
    if key == "throughput":
        return f"{val:.4f}"
    return str(val)


def render():
    st.markdown("""
<div class="page-header">
  <div class="page-title">📈 Algorithm Comparison</div>
  <div class="page-subtitle">Identical workload · All algorithms · Real measured results — no hardcoded values</div>
</div>""", unsafe_allow_html=True)

    # ── Controls ──────────────────────────────────────────────────────────────
    with st.expander("⚙️ Comparison Configuration", expanded=True):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            scenario_display = st.selectbox("Scenario", list(SCENARIO_MAP.keys()), index=1, key="cmp_scenario")
        with col2:
            n_tasks = st.slider("Tasks", 20, 100, 40, 10, key="cmp_ntasks")
        with col3:
            seed = st.number_input("Seed", value=42, min_value=0, max_value=9999, key="cmp_seed")
        with col4:
            algorithms = st.multiselect(
                "Algorithms", list(ALG_MAP.keys()), default=list(ALG_MAP.keys()), key="cmp_algos"
            )
        run_btn = st.button("⚡ RUN COMPARISON", type="primary")

    if run_btn and algorithms:
        with st.spinner(f"Running {len(algorithms)} algorithms on {n_tasks} tasks…"):
            try:
                cmp_result = run_comparison_cached(
                    SCENARIO_MAP[scenario_display], n_tasks,
                    tuple(algorithms), int(seed)
                )
                st.session_state["cmp_result"] = cmp_result
                st.session_state["cmp_params"] = {
                    "scenario": scenario_display, "n_tasks": n_tasks, "seed": int(seed)
                }
                st.success(f"✓ Comparison complete for {len(cmp_result)} algorithms")
            except Exception as e:
                st.error(f"Comparison error: {e}")

    cmp_result = st.session_state.get("cmp_result")
    if cmp_result is None:
        # Check if triggered from home page
        if st.session_state.get("trigger_compare"):
            st.session_state.pop("trigger_compare")
            st.info("Configure and click **RUN COMPARISON** above.")
        else:
            st.markdown("""
<div class="empty-state">
  <div class="empty-state-icon">📊</div>
  <div class="empty-state-title">No comparison run yet</div>
  <div class="empty-state-desc">Select algorithms above and click <strong>RUN COMPARISON</strong>.</div>
</div>""", unsafe_allow_html=True)
        return

    algos = [a for a in algorithms if a in cmp_result and "stats" in cmp_result[a]]
    if not algos:
        st.error("No valid results to display.")
        return

    # ── Summary metric cards ──────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Key Metrics at a Glance</div>""", unsafe_allow_html=True)
    metric_cols = st.columns(len(algos))
    for i, alg in enumerate(algos):
        s = cmp_result[alg]["stats"]
        with metric_cols[i]:
            color = ALGO_COLORS.get(alg, "#94A3B8")
            st.markdown(f"""
<div class="metric-card" style="border-left:4px solid {color}">
  <div class="metric-label">{alg}</div>
  <div class="metric-value" style="font-size:1.1rem">{s.get('avg_response_s',0):.2f}s</div>
  <div class="metric-delta neutral">Avg Response</div>
  <div style="margin-top:6px;font-size:0.75rem;color:#94A3B8">{s.get('deadline_satisfaction',0)*100:.1f}% SLA met</div>
</div>""", unsafe_allow_html=True)

    # ── Comparison table ──────────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Full Comparison Table</div>""", unsafe_allow_html=True)

    # Build table
    rows = []
    for metric_key, metric_label, unit, direction in METRICS:
        row = {"Metric": f"{metric_label} ({unit})" if unit else metric_label, "_direction": direction, "_key": metric_key}
        vals = {}
        for alg in algos:
            s = cmp_result[alg].get("stats", {})
            v = s.get(metric_key)
            vals[alg] = v
        # Find best
        numeric = {k: v for k, v in vals.items() if v is not None and not (isinstance(v, float) and np.isnan(v))}
        if numeric:
            best_alg = min(numeric, key=lambda k: numeric[k]) if direction == "lower" else max(numeric, key=lambda k: numeric[k])
        else:
            best_alg = None
        for alg in algos:
            v = vals.get(alg)
            row[alg] = _fmt_val(metric_key, v)
            row[f"_{alg}_best"] = (alg == best_alg)
        rows.append(row)

    # Render HTML table
    _fallback = "#94A3B8"
    header = "<tr><th class='comp-table'>Metric</th>" + "".join(
        "<th class='comp-table' style='color:{}'>{}</th>".format(ALGO_COLORS.get(a, _fallback), a)
        for a in algos
    ) + "</tr>"
    body = ""
    for row in rows:
        body += "<tr>"
        body += f"<td class='comp-table metric-name'>{row['Metric']}</td>"
        for alg in algos:
            best_cls = " best" if row.get(f"_{alg}_best") else ""
            body += f"<td class='comp-table{best_cls}'>{row[alg]}</td>"
        body += "</tr>"

    st.markdown(f"""
<div style="overflow-x:auto">
<table class="comp-table">
  <thead>{header}</thead>
  <tbody>{body}</tbody>
</table>
<div style="font-size:0.7rem;color:#475569;margin-top:6px">🟢 Green = best value in row · All values from actual simulation runs on identical workload</div>
</div>""", unsafe_allow_html=True)

    # ── Chart 1: Response Time ────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Response Time Comparison</div>""", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        rt_vals = [cmp_result[a]["stats"].get("avg_response_s", 0) for a in algos]
        fig_rt = go.Figure(go.Bar(
            x=algos, y=rt_vals,
            marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos],
            text=[f"{v:.2f}s" for v in rt_vals], textposition="outside",
        ))
        fig_rt.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Average Response Time (lower = better)", font=dict(size=12)),
            yaxis_title="Seconds", font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_rt, use_container_width=True)
        st.markdown('<div style="font-size:0.75rem;color:#475569">Lower response time means tasks complete faster. QDAAM optimizes this via adaptive multi-objective scheduling.</div>', unsafe_allow_html=True)

    with col2:
        dl_vals = [cmp_result[a]["stats"].get("deadline_satisfaction", 0) * 100 for a in algos]
        fig_dl = go.Figure(go.Bar(
            x=algos, y=dl_vals,
            marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos],
            text=[f"{v:.1f}%" for v in dl_vals], textposition="outside",
        ))
        fig_dl.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=300, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Deadline Satisfaction % (higher = better)", font=dict(size=12)),
            yaxis=dict(title="Percentage (%)", range=[0, 110]),
            font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_dl, use_container_width=True)
        st.markdown('<div style="font-size:0.75rem;color:#475569">Fraction of tasks completing before their deadline. QDAAM uses urgency-aware weighting to prioritize at-risk tasks.</div>', unsafe_allow_html=True)

    # ── Chart 2: Cost and Energy ──────────────────────────────────────────────
    st.markdown("""<div class="section-header">Cost & Energy</div>""", unsafe_allow_html=True)
    col3, col4 = st.columns(2)

    with col3:
        cost_vals = [cmp_result[a]["stats"].get("avg_cost", 0) for a in algos]
        energy_vals = [cmp_result[a]["stats"].get("total_energy_kwh", 0) * 1000 for a in algos]  # Wh
        fig_ce = go.Figure()
        fig_ce.add_trace(go.Bar(name="Avg Cost (CU)", x=algos, y=cost_vals,
                                marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos], yaxis="y"))
        fig_ce.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Average Cost per Task", font=dict(size=12)),
            yaxis_title="Cost Units", font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_ce, use_container_width=True)

    with col4:
        fig_en = go.Figure(go.Bar(
            x=algos, y=energy_vals,
            marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos],
            text=[f"{v:.2f}" for v in energy_vals], textposition="outside",
        ))
        fig_en.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Total Energy Consumed (Wh)", font=dict(size=12)),
            yaxis_title="Watt-hours", font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_en, use_container_width=True)

    # ── Chart 3: Scatter — Response time vs Cost ──────────────────────────────
    st.markdown("""<div class="section-header">Response Time vs Cost Trade-off</div>""", unsafe_allow_html=True)
    scatter_data = []
    for alg in algos:
        s = cmp_result[alg]["stats"]
        scatter_data.append({
            "Algorithm": alg,
            "Avg Response Time (s)": s.get("avg_response_s", 0),
            "Avg Cost (CU)": s.get("avg_cost", 0),
            "Deadline Satisfaction": s.get("deadline_satisfaction", 0),
        })
    df_scatter = pd.DataFrame(scatter_data)
    fig_scatter = px.scatter(
        df_scatter, x="Avg Response Time (s)", y="Avg Cost (CU)",
        color="Algorithm", size="Deadline Satisfaction",
        color_discrete_map=ALGO_COLORS,
        text="Algorithm", size_max=30,
    )
    fig_scatter.update_traces(textposition="top center")
    fig_scatter.update_layout(
        template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=320, margin=dict(l=60, r=20, t=20, b=50),
        font=dict(size=11),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.markdown('<div style="font-size:0.75rem;color:#475569">Bottom-left = best (low cost AND low response time). Bubble size = deadline satisfaction rate.</div>', unsafe_allow_html=True)

    # ── Chart 4: Load Imbalance ───────────────────────────────────────────────
    st.markdown("""<div class="section-header">Load Distribution Quality</div>""", unsafe_allow_html=True)
    col5, col6 = st.columns(2)
    with col5:
        li_vals = [cmp_result[a]["stats"].get("load_imbalance", 0) for a in algos]
        fig_li = go.Figure(go.Bar(
            x=algos, y=li_vals,
            marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos],
            text=[f"{v:.4f}" for v in li_vals], textposition="outside",
        ))
        fig_li.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Load Imbalance Index (lower = better)", font=dict(size=12)),
            yaxis_title="Imbalance (σ of utilisation)", font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_li, use_container_width=True)
        st.markdown('<div style="font-size:0.75rem;color:#475569">Standard deviation of CPU utilisation across nodes. Lower = more even distribution.</div>', unsafe_allow_html=True)

    with col6:
        tput_vals = [cmp_result[a]["stats"].get("throughput", 0) for a in algos]
        fig_tp = go.Figure(go.Bar(
            x=algos, y=tput_vals,
            marker_color=[ALGO_COLORS.get(a, "#94A3B8") for a in algos],
            text=[f"{v:.4f}" for v in tput_vals], textposition="outside",
        ))
        fig_tp.update_layout(
            template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            height=280, margin=dict(l=50, r=10, t=40, b=40),
            title=dict(text="Throughput (tasks/s, higher = better)", font=dict(size=12)),
            yaxis_title="Tasks per second", font=dict(size=11), showlegend=False,
        )
        st.plotly_chart(fig_tp, use_container_width=True)

    # ── Utilisation over time ─────────────────────────────────────────────────
    st.markdown("""<div class="section-header">Mean CPU Utilisation Over Time</div>""", unsafe_allow_html=True)
    fig_util_time = go.Figure()
    for alg in algos:
        util_samples = cmp_result[alg].get("utilisation", [])
        if util_samples:
            df_u = pd.DataFrame(util_samples)
            mean_by_time = df_u.groupby("time")["cpu_utilization"].mean().reset_index()
            mean_by_time = mean_by_time.sort_values("time")
            fig_util_time.add_trace(go.Scatter(
                x=mean_by_time["time"],
                y=mean_by_time["cpu_utilization"] * 100,
                name=alg, line=dict(color=ALGO_COLORS.get(alg, "#94A3B8"), width=2),
            ))
    fig_util_time.update_layout(
        template="plotly_dark", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=300, margin=dict(l=50, r=20, t=20, b=50),
        yaxis=dict(title="Mean CPU Utilisation (%)", range=[0, 110]),
        xaxis_title="Simulation Time (s)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(size=11),
    )
    st.plotly_chart(fig_util_time, use_container_width=True)

    # ── Conclusion panel ──────────────────────────────────────────────────────
    _render_conclusion(cmp_result, algos)


def _render_conclusion(cmp_result, algos):
    if "QDAAM" not in algos or len(algos) < 2:
        return

    qdaam_stats = cmp_result["QDAAM"].get("stats", {})
    qdaam_rt = qdaam_stats.get("avg_response_s", 0)
    qdaam_dl = qdaam_stats.get("deadline_satisfaction", 0)

    # Find best baseline (excluding QDAAM)
    baselines = [a for a in algos if a != "QDAAM"]
    if not baselines:
        return

    baseline_rts = {a: cmp_result[a]["stats"].get("avg_response_s", float("inf")) for a in baselines}
    best_baseline = min(baseline_rts, key=lambda k: baseline_rts[k])
    best_rt = baseline_rts[best_baseline]

    rt_diff = (best_rt - qdaam_rt) / max(best_rt, 1e-9) * 100

    baseline_dls = {a: cmp_result[a]["stats"].get("deadline_satisfaction", 0) for a in baselines}
    best_dl_baseline = max(baseline_dls, key=lambda k: baseline_dls[k])
    best_dl = baseline_dls[best_dl_baseline]
    dl_diff = (qdaam_dl - best_dl) * 100

    qdaam_li = qdaam_stats.get("load_imbalance", 0)
    baseline_lis = {a: cmp_result[a]["stats"].get("load_imbalance", float("inf")) for a in baselines}
    worst_li_baseline = max(baseline_lis, key=lambda k: baseline_lis[k])
    worst_li = baseline_lis[worst_li_baseline]

    conclusion_parts = []

    if rt_diff > 1:
        conclusion_parts.append(f"QDAAM reduced average response time by <strong>{rt_diff:.1f}%</strong> compared to the best baseline ({best_baseline}, {best_rt:.2f}s vs {qdaam_rt:.2f}s).")
    elif rt_diff < -1:
        conclusion_parts.append(f"QDAAM's average response time ({qdaam_rt:.2f}s) was <strong>{abs(rt_diff):.1f}% higher</strong> than {best_baseline} ({best_rt:.2f}s) on this workload.")
    else:
        conclusion_parts.append(f"QDAAM and {best_baseline} achieved comparable response times ({qdaam_rt:.2f}s vs {best_rt:.2f}s) on this workload.")

    if abs(dl_diff) > 1:
        direction = "improved" if dl_diff > 0 else "reduced"
        conclusion_parts.append(f"Deadline satisfaction was <strong>{direction} by {abs(dl_diff):.1f} percentage points</strong> relative to {best_dl_baseline} ({qdaam_dl*100:.1f}% vs {best_dl*100:.1f}%).")

    if qdaam_li < worst_li:
        conclusion_parts.append(f"Load distribution improved — QDAAM's imbalance index ({qdaam_li:.4f}) is lower than {worst_li_baseline} ({worst_li:.4f}), indicating more even resource utilisation.")

    conclusion_parts.append("These results are measured from actual discrete-event simulation runs using identical workloads and resource configurations.")

    st.markdown(f"""
<div class="conclusion-panel">
  <div class="conclusion-title">📋 What the Results Show</div>
  <div class="conclusion-text">{"<br><br>".join(conclusion_parts)}</div>
</div>""", unsafe_allow_html=True)
