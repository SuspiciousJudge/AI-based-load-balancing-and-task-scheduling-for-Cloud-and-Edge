"""Request Inspector — drill into any task, see original Borg row + scheduling trace."""
import streamlit as st
import pandas as pd
from app.runner import load_borg_sample


PRIORITY_LABELS = {0: "Low ⬇", 1: "Medium ➡", 2: "High ⬆"}
CATEGORY_ICONS = {
    "interactive": "🔵 Interactive",
    "batch": "🟠 Batch",
    "data_intensive": "🟣 Data Intensive",
    "best_effort": "⚪ Best Effort",
}
PROVENANCE = {
    "mi": ("derived", "runtime_seconds × 1,000 MIPS reference speed"),
    "memory_mb": ("derived", "req_memory × 79,000 MB (empirical p99 anchor)"),
    "category": ("derived", "runtime shape + priority threshold rules"),
    "deadline": ("synthetic", "arrival + slack_factor × best_case_response_time"),
    "input_mb": ("synthetic", "log-normal draw per category IO profile"),
    "output_mb": ("synthetic", "input_mb × category output ratio"),
    "arrival_time": ("derived", "re-timed from trace start_time ordering"),
    "priority": ("derived", "Borg priority → 3-class {0=low, 1=medium, 2=high}"),
    "task_id": ("derived", "collection_id + instance_index hash"),
}
PROV_BADGE = {
    "original": '<span class="prov-original">🟢 ORIGINAL</span>',
    "derived": '<span class="prov-derived">🟡 DERIVED</span>',
    "synthetic": '<span class="prov-synthetic">🔴 SYNTHETIC</span>',
}


def _inspector_row(key, value, value_cls=""):
    cls_attr = f' class="inspector-val {value_cls}"' if value_cls else ' class="inspector-val"'
    return f'<div class="inspector-row"><span class="inspector-key">{key}</span><span{cls_attr}>{value}</span></div>'


def _prov_row(field, ptype, note):
    badge = PROV_BADGE.get(ptype, "")
    return f'<div class="inspector-row"><span class="inspector-key">{field}</span><span class="inspector-val" style="text-align:right">{badge} <span style="color:#475569;font-size:0.7rem">{note}</span></span></div>'


def render():
    st.markdown("""
<div class="page-header">
  <div class="page-title">🔍 Request Inspector</div>
  <div class="page-subtitle">Trace any task from its original Borg dataset row through scheduling to completion</div>
</div>""", unsafe_allow_html=True)

    result = st.session_state.get("sim_result")
    if result is None:
        st.markdown("""
<div class="empty-state">
  <div class="empty-state-icon">🔍</div>
  <div class="empty-state-title">No simulation results available</div>
  <div class="empty-state-desc">Run a simulation on the Overview page first.</div>
</div>""", unsafe_allow_html=True)
        return

    tasks_records = result["tasks"]
    params = st.session_state.get("sim_params", {})

    # ── Filter sidebar ────────────────────────────────────────────────────────
    col_list, col_detail = st.columns([1, 2])

    with col_list:
        st.markdown("""<div class="section-header">Task List</div>""", unsafe_allow_html=True)
        # Filters
        filter_cat = st.multiselect(
            "Category", ["interactive", "batch", "data_intensive", "best_effort"],
            default=["interactive", "batch", "data_intensive", "best_effort"],
        )
        filter_status = st.multiselect(
            "Status", ["completed", "deadline_missed", "failed_no_resource", "failed_requeue_exhausted", "failed_horizon"],
            default=["completed", "deadline_missed"],
        )
        filter_pri = st.multiselect("Priority", [0, 1, 2], default=[0, 1, 2],
                                    format_func=lambda x: PRIORITY_LABELS[x])

        filtered = [
            t for t in tasks_records
            if t.get("category", "") in filter_cat
            and t["status"] in filter_status
            and t.get("priority", 1) in filter_pri
        ]

        # Build a simple selectable list
        df_list = pd.DataFrame([{
            "Task ID": t["task_id"][:18],
            "Cat": t.get("category", "")[:5],
            "RT (s)": f"{t.get('response_s', 0):.2f}",
            "DL": "✅" if t.get("deadline_met") else "❌",
        } for t in filtered])

        if df_list.empty:
            st.info("No tasks match the filters.")
            selected_task = None
        else:
            selected_idx = st.dataframe(
                df_list, use_container_width=True, hide_index=True,
                on_select="rerun", selection_mode="single-row", height=500,
            )
            sel_rows = selected_idx.get("selection", {}).get("rows", []) if isinstance(selected_idx, dict) else []
            if sel_rows:
                selected_task = filtered[sel_rows[0]]
            else:
                selected_task = filtered[0] if filtered else None

    # ── Detail panel ──────────────────────────────────────────────────────────
    with col_detail:
        if selected_task is None:
            st.markdown("""
<div class="empty-state" style="padding:40px 10px">
  <div class="empty-state-icon">👆</div>
  <div class="empty-state-title">Select a task to inspect</div>
</div>""", unsafe_allow_html=True)
            return

        t = selected_task
        tid = t["task_id"]
        cat = t.get("category", "batch")
        pri = t.get("priority", 1)
        dl_met = t.get("deadline_met", False)
        status = t["status"]
        resource_id = t.get("resource_id", "—")
        rtype = "☁ Cloud" if "cloud" in resource_id else ("🔮 Edge" if "edge" in resource_id else "—")

        dl_cls = "good" if dl_met else "bad"
        dl_text = "✅ MET" if dl_met else "❌ MISSED"

        html = f"""
<div class="inspector-card">
  <div style="border-bottom:1px solid #252842;padding-bottom:12px;margin-bottom:14px">
    <div class="inspector-id">{tid}</div>
    <div style="margin-top:6px;display:flex;gap:8px;flex-wrap:wrap">
      <span class="badge {cat}">{CATEGORY_ICONS.get(cat, cat)}</span>
      <span class="badge {'active' if status=='completed' else 'failed'}">{status.upper().replace('_',' ')}</span>
      <span class="badge {'active' if dl_met else 'overloaded'}">{dl_text}</span>
    </div>
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">🗄️ Dataset Provenance</div>
    {_inspector_row("Source Dataset", t.get('source_dataset', 'google_borg_2019'))}
    {_inspector_row("Source Record ID", t.get('source_record_id', '—'))}
    {_inspector_row("Simulation Algorithm", params.get('algorithm', '—'))}
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">📋 Task Requirements</div>
    {_inspector_row("Computational Load", f"{t.get('mi', 0):,.0f} MI")}
    {_inspector_row("Memory Required", f"{t.get('memory_mb', 0):.1f} MB")}
    {_inspector_row("Input Data Size", f"{t.get('input_mb', 0):.2f} MB")}
    {_inspector_row("Output Data Size", f"{t.get('output_mb', 0):.2f} MB")}
    {_inspector_row("Category", CATEGORY_ICONS.get(cat, cat))}
    {_inspector_row("Priority Class", PRIORITY_LABELS.get(pri, str(pri)))}
    {_inspector_row("Network Sensitivity", f"{t.get('network_sensitivity', 0):.2f}")}
    {_inspector_row("Cost Sensitivity", f"{t.get('cost_sensitivity', 0):.2f}")}
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">⏱️ Timing</div>
    {_inspector_row("Arrival Time", f"{t.get('arrival_time', 0):.3f} s")}
    {_inspector_row("Deadline", f"{t.get('deadline', 0):.3f} s")}
    {_inspector_row("Deadline Interval", f"{t.get('deadline', 0) - t.get('arrival_time', 0):.3f} s")}
    {_inspector_row("Dispatch Time", f"{t.get('dispatch_time', 0):.3f} s")}
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">🧠 Scheduling Decision</div>
    {_inspector_row("Algorithm", params.get('algorithm', '—'))}
    {_inspector_row("Assigned To", resource_id)}
    {_inspector_row("Resource Type", rtype)}
    {_inspector_row("Predicted Response", f"{t.get('predicted_response_s', 0):.3f} s")}
    {_inspector_row("Util. at Dispatch", f"{t.get('utilisation_at_dispatch', 0)*100:.1f}%")}
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">📊 Actual Results</div>
    {_inspector_row("Wait Time", f"{t.get('wait_s', 0):.3f} s")}
    {_inspector_row("Network Transfer", f"{t.get('network_s', 0):.3f} s")}
    {_inspector_row("Execution Time", f"{t.get('exec_s', 0):.3f} s")}
    {_inspector_row("Response Time", f"<strong>{t.get('response_s', 0):.3f} s</strong>")}
    {_inspector_row("Completion Time", f"{t.get('completion_time', 0):.3f} s")}
    {_inspector_row("Deadline", f'<strong class="{dl_cls}">{dl_text}</strong>')}
    {_inspector_row("Cost", f"{t.get('cost', 0):.8f} CU")}
    {_inspector_row("Energy", f"{t.get('energy_j', 0):.4f} J")}
    {_inspector_row("Requeues", str(t.get('requeues', 0)))}
  </div>

  <div class="inspector-section">
    <div class="inspector-section-title">🔬 Field Provenance</div>
    {_prov_row('mi', 'derived', 'runtime_seconds × 1,000 MIPS')}
    {_prov_row('memory_mb', 'derived', 'req_memory × 79,000 MB')}
    {_prov_row('priority', 'derived', 'Borg int → 3-class {0,1,2}')}
    {_prov_row('category', 'derived', 'runtime shape + priority rules')}
    {_prov_row('deadline', 'synthetic', 'arrival + slack × best_RT')}
    {_prov_row('input_mb / output_mb', 'synthetic', 'log-normal per category')}
    {_prov_row('arrival_time', 'derived', 're-timed from trace ordering')}
  </div>
</div>"""

        st.markdown(html, unsafe_allow_html=True)

        # ── Original Borg row ─────────────────────────────────────────────────
        with st.expander("📂 View Raw Dataset Context (Borg 2019 sample)"):
            st.markdown("""
<div style="background:#0a1628;border:1px solid #1E3A5F;border-radius:6px;padding:10px;margin-bottom:8px;font-size:0.75rem;color:#94A3B8">
<strong style="color:#60A5FA">Note:</strong> The table below shows sample rows from the original Borg 2019 CSV
(<code>data/raw/borg2019_instance_sample_kaggle_prepared.csv</code>).
The <strong>source_record_id</strong> above identifies the specific row that generated this task.
Columns <code>avg_cpu</code>, <code>req_cpu</code> are zero in this dataset extract — CPU is
<em>derived</em> from <code>runtime_seconds</code> × MIPS reference (a documented assumption).
</div>""", unsafe_allow_html=True)
            try:
                df_borg = load_borg_sample(50)
                st.dataframe(df_borg.head(10), use_container_width=True, hide_index=True)
                st.markdown(f"""
<div style="font-size:0.72rem;color:#475569;margin-top:6px">
Showing 10 of {len(df_borg)} sampled rows · Full dataset: 121,535 rows · 25 columns
</div>""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Could not load Borg sample: {e}")
