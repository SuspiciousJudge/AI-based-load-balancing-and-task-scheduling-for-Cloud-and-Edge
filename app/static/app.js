/* ── QDAAM Dashboard — app.js ── */
'use strict';

// ── State ─────────────────────────────────────────────────────────────────────
const state = {
  currentPage:   'overview',
  simResult:     null,
  compareResult: null,
  resources:     null,
  selectedTask:  null,
  inspFilter:    'all',
  nodeTab:       'all',
  charts:        {},
};

// ── Utils ─────────────────────────────────────────────────────────────────────
const $  = id => document.getElementById(id);
const qs = sel => document.querySelector(sel);

function fmt(n, digits=2)   { return n == null ? '—' : Number(n).toFixed(digits); }
function fmtS(n)             { return n == null ? '—' : Number(n).toFixed(2) + ' s'; }
function pct(n)              { return n == null ? '—' : (Number(n)*100).toFixed(1) + '%'; }
function fmtMs(n)            { return n == null ? '—' : (Number(n)*1000).toFixed(0) + ' ms'; }

function badge(text, cls) {
  return `<span class="badge badge-${cls}">${text}</span>`;
}

function catBadge(cat) {
  const labels = {interactive:'Interactive',batch:'Batch',data_intensive:'Data-Intensive',best_effort:'Best-Effort'};
  return badge(labels[cat] || cat, cat);
}

function priLabel(p) {
  if (p === 0) return badge('Low', 'neutral');
  if (p === 1) return badge('Medium', 'warning');
  return badge('High', 'danger');
}

function statusBadge(status, deadline_met) {
  if (status === 'completed') return badge('✓ MET', 'success');
  if (status === 'deadline_missed') return badge('✗ MISSED', 'danger');
  if (status && status.startsWith('failed')) return badge('FAILED', 'neutral');
  return badge(status || '?', 'neutral');
}

function resBadge(id) {
  if (!id) return '—';
  if (id.startsWith('cloud')) return `<span class="badge badge-cloud">☁ ${id}</span>`;
  if (id.startsWith('edge'))  return `<span class="badge badge-edge">🔮 ${id}</span>`;
  return id;
}

function showLoading(msg='Processing…') {
  $('loading-msg').textContent = msg;
  $('loading-overlay').classList.remove('hidden');
}
function hideLoading() { $('loading-overlay').classList.add('hidden'); }

function destroyChart(key) {
  if (state.charts[key]) { state.charts[key].destroy(); delete state.charts[key]; }
}

// ── Navigation ─────────────────────────────────────────────────────────────────
document.querySelectorAll('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => switchPage(btn.dataset.page));
});

function switchPage(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
  $('page-' + name).classList.add('active');
  document.querySelector(`.nav-btn[data-page="${name}"]`).classList.add('active');
  state.currentPage = name;
  if (name === 'nodes') renderNodes();
  if (name === 'inspector' && state.simResult) renderInspector();
  if (name === 'simulation' && state.simResult) renderSimulationPage(state.simResult);
  if (name === 'dataset') loadDatasetStats();
  if (name === 'nodeperf') renderNodePerformance();
}

// ── Range sliders ──────────────────────────────────────────────────────────────
$('ov-ntasks').addEventListener('input', e => { $('ov-ntasks-val').textContent = e.target.value; });
$('cmp-ntasks').addEventListener('input', e => { $('cmp-ntasks-val').textContent = e.target.value; });

// ── Overview: Run Simulation ───────────────────────────────────────────────────
$('ov-run-btn').addEventListener('click', async () => {
  const scenario  = $('ov-scenario').value;
  const n_tasks   = parseInt($('ov-ntasks').value);
  const algorithm = $('ov-algorithm').value;
  const seed      = parseInt($('ov-seed').value);
  showLoading(`Running ${algorithm.toUpperCase()} on ${n_tasks} ${scenario} tasks…`);
  try {
    const res  = await fetch('/api/simulate', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({scenario, n_tasks, algorithm, seed}),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    state.simResult = data;
    renderOverviewMetrics(data);
    // Also update simulation page if it's already been visited
  } catch(e) {
    alert('Simulation error: ' + e.message);
  } finally { hideLoading(); }
});

$('ov-compare-btn').addEventListener('click', () => {
  switchPage('comparison');
});

function renderOverviewMetrics(data) {
  const s = data.stats;
  $('ov-metrics').classList.remove('hidden');
  $('m-total').textContent     = s.n_total;
  $('m-src').textContent       = data.manifest?.source || 'borg2019_derived';
  $('m-completed').textContent = s.n_completed;
  $('m-comp-pct').textContent  = pct(s.n_completed / s.n_total);
  $('m-failed').textContent    = s.n_failed;
  $('m-fail-pct').textContent  = pct(s.n_failed / s.n_total);
  $('m-rt').textContent        = fmtS(s.avg_response_s);
  $('m-rt-p95').textContent    = 'p95: ' + fmtS(s.p95_response_s);
  const dlPct = s.deadline_satisfaction * 100;
  $('m-dl').textContent = pct(s.deadline_satisfaction);
  $('m-dl').className   = 'metric-value ' + (dlPct >= 80 ? 'metric-good' : dlPct >= 50 ? 'metric-warn' : 'metric-bad');
  $('m-energy').textContent   = fmt(s.total_energy_wh, 3) + ' Wh total';

  // Category summary table
  const tasks = data.tasks || [];
  const catMap = {};
  for (const t of tasks) {
    const c = t.category || 'unknown';
    if (!catMap[c]) catMap[c] = {total:0,completed:0,met:0,rt:[]};
    catMap[c].total++;
    if (t.status === 'completed') catMap[c].completed++;
    if (t.deadline_met) catMap[c].met++;
    if (t.response_s) catMap[c].rt.push(t.response_s);
  }
  const tbody = $('ov-cat-tbody');
  tbody.innerHTML = '';
  for (const [cat, info] of Object.entries(catMap)) {
    const avgRt = info.rt.length ? (info.rt.reduce((a,b)=>a+b,0)/info.rt.length).toFixed(2)+' s' : '—';
    tbody.innerHTML += `<tr>
      <td>${catBadge(cat)}</td>
      <td>${info.total}</td>
      <td>${info.completed}</td>
      <td>${pct(info.met/info.total)}</td>
      <td>${avgRt}</td>
    </tr>`;
  }
  $('ov-summary').classList.remove('hidden');
}

// ── Simulation Page ────────────────────────────────────────────────────────────
function renderSimulationPage(data) {
  $('sim-empty').classList.add('hidden');
  $('sim-content').classList.remove('hidden');

  const s = data.stats;
  const algLabel = data.algorithm || '?';
  $('sim-algo-badge').innerHTML = `<span class="badge badge-cloud" style="font-size:12px; padding:5px 14px;">${algLabel.toUpperCase()}</span>`;

  // Topology counts
  $('topo-req-count').textContent = s.n_total;
  $('topo-completed').textContent = `▪ ${s.n_completed} completed`;
  $('topo-failed').textContent    = `▪ ${s.n_failed} failed`;
  $('topo-algo').textContent      = algLabel.toUpperCase();
  $('topo-decisions').textContent = `${data.decisions?.length || 0} scheduling windows`;

  // Node cards from resource_summary
  const nodesGrid = $('sim-nodes-grid');
  nodesGrid.innerHTML = '';
  const summary = data.resource_summary || {};
  const resources = state.resources || [];
  if (resources.length === 0) {
    nodesGrid.innerHTML = '<div class="text-muted text-sm">Load nodes page to see resources</div>';
  } else {
    // Compute per-resource utilisation from utilisation samples
    const utilMap = {};
    for (const u of (data.utilisation || [])) {
      if (!utilMap[u.resource_id]) utilMap[u.resource_id] = [];
      utilMap[u.resource_id].push(u.cpu_utilization);
    }
    for (const r of resources) {
      const cpuArr = utilMap[r.id] || [];
      const avgCpu = cpuArr.length ? cpuArr.reduce((a,b)=>a+b,0)/cpuArr.length : 0;
      const pctCpu = (avgCpu * 100).toFixed(0);
      const fillCls = avgCpu > 0.8 ? 'critical' : avgCpu > 0.5 ? 'high' : 'cpu';
      const isCloud = r.type === 'cloud';
      nodesGrid.innerHTML += `
        <div class="node-card ${r.type}" title="${r.id}">
          <div class="node-header">
            <span class="node-id">${isCloud ? '☁' : '🔮'} ${r.id}</span>
            <span class="badge ${isCloud ? 'badge-cloud' : 'badge-edge'}">${r.type}</span>
          </div>
          <div class="res-bar">
            <div class="res-bar-label"><span>CPU (avg)</span><span>${pctCpu}%</span></div>
            <div class="res-bar-track"><div class="res-bar-fill ${fillCls}" style="width:${pctCpu}%"></div></div>
          </div>
          <div class="node-stat">🏃 ${r.cores} cores · ${r.mips} MIPS</div>
          <div class="node-stat">🌐 ${r.latency_ms} ms latency</div>
          <div class="node-stat">📋 Queue cap: ${r.queue_capacity}</div>
        </div>`;
    }
  }

  // Pipeline: bucket tasks by status
  const tasks = data.tasks || [];
  const buckets = {arrived:[],queued:[],executing:[],completed:[],failed:[]};
  for (const t of tasks) {
    if (!t.status) { buckets.arrived.push(t); continue; }
    if (t.status === 'completed' || t.status === 'deadline_missed') buckets.completed.push(t);
    else if (t.status.startsWith('failed') || t.status.startsWith('failed')) buckets.failed.push(t);
    else if (t.status === 'dispatched' || t.status === 'requeued') buckets.queued.push(t);
    else buckets.arrived.push(t);
  }

  const makeChips = (list, max=15) => list.slice(0, max).map(t =>
    `<span class="task-chip ${t.category||''}" title="${t.task_id}" onclick="inspectTask('${t.task_id}')">${t.task_id.slice(-6)}</span>`
  ).join('') + (list.length > max ? `<span class="task-chip">+${list.length-max}</span>` : '');

  for (const [key, list] of Object.entries(buckets)) {
    $(`st-${key}`).textContent = list.length;
    $(`chips-${key}`).innerHTML = makeChips(list);
  }
  $('sim-log-count').textContent = tasks.length + ' tasks';

  // Scheduling log
  const tbody = $('sim-log-tbody');
  tbody.innerHTML = '';
  const show = tasks.slice(0, 200);
  for (const t of show) {
    const cls = t.status === 'completed' ? 'td-met' : t.status === 'deadline_missed' ? 'td-miss' : 'td-fail';
    tbody.innerHTML += `<tr onclick="inspectTask('${t.task_id}')" style="cursor:pointer;">
      <td class="td-mono">${fmt(t.arrival_time,1)}</td>
      <td class="td-mono">${t.task_id}</td>
      <td>${catBadge(t.category)}</td>
      <td>${priLabel(t.priority)}</td>
      <td>${resBadge(t.resource_id)}</td>
      <td class="td-mono">${fmt(t.response_s,2)}</td>
      <td class="td-mono">${fmt(t.deadline,1)}</td>
      <td class="${cls}">${statusBadge(t.status, t.deadline_met)}</td>
    </tr>`;
  }
}

function inspectTask(taskId) {
  if (!state.simResult) return;
  const task = (state.simResult.tasks || []).find(t => t.task_id === taskId)
            || (state.simResult.tasks_input || []).find(t => t.task_id === taskId);
  if (task) {
    state.selectedTask = task;
    switchPage('inspector');
    renderInspector();
  }
}

// ── Inspector Page ─────────────────────────────────────────────────────────────
function renderInspector() {
  if (!state.simResult) return;
  $('insp-empty').classList.add('hidden');
  $('insp-content').classList.remove('hidden');
  buildTaskList();
  if (state.selectedTask) renderTaskDetail(state.selectedTask);
}

function buildTaskList() {
  const tasks = state.simResult?.tasks || [];
  const filter = state.inspFilter;
  const search = ($('insp-search').value || '').toLowerCase();

  const filtered = tasks.filter(t => {
    if (search && !t.task_id.toLowerCase().includes(search)) return false;
    if (filter === 'all') return true;
    if (filter === 'completed') return t.deadline_met === true;
    if (filter === 'deadline_missed') return t.status === 'deadline_missed';
    if (filter === 'interactive') return t.category === 'interactive';
    if (filter === 'batch') return t.category === 'batch';
    return true;
  });

  const list = $('insp-task-list');
  list.innerHTML = '';
  for (const t of filtered.slice(0, 300)) {
    const sel = state.selectedTask?.task_id === t.task_id ? 'selected' : '';
    const icon = t.deadline_met ? '✓' : t.status === 'deadline_missed' ? '✗' : '•';
    const ic   = t.deadline_met ? 'color:var(--success)' : t.status === 'deadline_missed' ? 'color:var(--danger)' : '';
    list.innerHTML += `<div class="task-list-item ${sel}" onclick="selectTask('${t.task_id}')">
      <div>
        <div class="task-item-id">${t.task_id}</div>
        <div class="task-item-meta">${t.category || '?'} · pri ${t.priority}</div>
      </div>
      <span style="${ic}">${icon}</span>
    </div>`;
  }
}

function selectTask(taskId) {
  const task = (state.simResult?.tasks || []).find(t => t.task_id === taskId);
  if (!task) return;
  state.selectedTask = task;
  buildTaskList();
  renderTaskDetail(task);
}

$('insp-search').addEventListener('input', buildTaskList);
document.querySelectorAll('.filter-pill').forEach(pill => {
  pill.addEventListener('click', function() {
    document.querySelectorAll('.filter-pill').forEach(p => p.classList.remove('active'));
    this.classList.add('active');
    state.inspFilter = this.dataset.filter;
    buildTaskList();
  });
});

function renderTaskDetail(t) {
  const panel = $('insp-detail');
  const algLabel = state.simResult?.algorithm || 'unknown';
  const resType  = t.resource_id?.startsWith('cloud') ? '☁ Cloud VM' : t.resource_id?.startsWith('edge') ? '🔮 Edge Node' : '—';
  const meetsNote = t.deadline_met ? '✅ MET' : (t.status === 'deadline_missed' ? '❌ MISSED' : '—');

  const provenanceRows = [
    ['task_id',      '🟢 original',  'trace collection_id + instance_index'],
    ['mi',           '🟡 derived',   'runtime_seconds × 1,000 MIPS reference'],
    ['memory_mb',    '🟡 derived',   'req_memory × 79,000 MB (documented assumption)'],
    ['arrival_time', '🟡 derived',   'start_time scaled to simulation horizon'],
    ['category',     '🟡 derived',   'runtime shape + priority rule'],
    ['deadline',     '🔴 synthetic', 'arrival + slack_factor × best_case_RT + jitter'],
    ['input_mb',     '🔴 synthetic', 'log-normal per category'],
    ['output_mb',    '🔴 synthetic', 'category IO profile'],
    ['network_sensitivity', '🔴 synthetic', 'category sensitivity table'],
  ];

  panel.innerHTML = `
    <div class="detail-task-id">${t.task_id}</div>
    <div class="detail-source">Source: ${t.source_dataset || 'google_borg_2019'} · Record ID: <span class="text-mono">${t.source_record_id || t.task_id}</span></div>

    <div class="detail-section">
      <div class="detail-section-title">Task Requirements</div>
      <div class="detail-row"><div class="detail-key">Computation (MI)</div><div class="detail-value">${fmt(t.mi, 1)} MI</div></div>
      <div class="detail-row"><div class="detail-key">Memory Required</div><div class="detail-value">${fmt(t.memory_mb, 1)} MB</div></div>
      <div class="detail-row"><div class="detail-key">Input Data</div><div class="detail-value">${fmt(t.input_mb, 2)} MB</div></div>
      <div class="detail-row"><div class="detail-key">Output Data</div><div class="detail-value">${fmt(t.output_mb, 2)} MB</div></div>
      <div class="detail-row"><div class="detail-key">Category</div><div class="detail-value">${catBadge(t.category)}</div></div>
      <div class="detail-row"><div class="detail-key">Priority</div><div class="detail-value">${priLabel(t.priority)}</div></div>
      <div class="detail-row"><div class="detail-key">Network Sensitivity</div><div class="detail-value">${fmt(t.network_sensitivity, 2)}</div></div>
      <div class="detail-row"><div class="detail-key">Cost Sensitivity</div><div class="detail-value">${fmt(t.cost_sensitivity, 2)}</div></div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Timing</div>
      <div class="detail-row"><div class="detail-key">Arrival Time</div><div class="detail-value">${fmtS(t.arrival_time)}</div></div>
      <div class="detail-row"><div class="detail-key">Deadline</div><div class="detail-value">${fmtS(t.deadline)}</div></div>
      <div class="detail-row"><div class="detail-key">Time Window</div><div class="detail-value">${fmtS(t.deadline_interval || (t.deadline - t.arrival_time))}</div></div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Scheduling Decision (${algLabel.toUpperCase()})</div>
      <div class="detail-row"><div class="detail-key">Assigned To</div><div class="detail-value">${resBadge(t.resource_id)}</div></div>
      <div class="detail-row"><div class="detail-key">Resource Type</div><div class="detail-value">${resType}</div></div>
      <div class="detail-row"><div class="detail-key">Dispatch Time</div><div class="detail-value">${fmtS(t.dispatch_time)}</div></div>
      <div class="detail-row"><div class="detail-key">Predicted Response</div><div class="detail-value">${fmtS(t.predicted_response_s)}</div></div>
      <div class="detail-row"><div class="detail-key">Predicted Wait</div><div class="detail-value">${fmtS(t.predicted_wait_s)}</div></div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Actual Results</div>
      <div class="detail-row"><div class="detail-key">Wait Time</div><div class="detail-value">${fmtS(t.wait_s)}</div></div>
      <div class="detail-row"><div class="detail-key">Network Transfer</div><div class="detail-value">${fmtS(t.network_s)}</div></div>
      <div class="detail-row"><div class="detail-key">Execution Time</div><div class="detail-value">${fmtS(t.exec_s)}</div></div>
      <div class="detail-row"><div class="detail-key">Response Time</div><div class="detail-value">${fmtS(t.response_s)}</div></div>
      <div class="detail-row"><div class="detail-key">Completion Time</div><div class="detail-value">${fmtS(t.completion_time)}</div></div>
      <div class="detail-row"><div class="detail-key">Cost</div><div class="detail-value">${fmt(t.cost, 6)} CU</div></div>
      <div class="detail-row"><div class="detail-key">Energy</div><div class="detail-value">${fmt(t.energy_j, 2)} J</div></div>
      <div class="detail-row">
        <div class="detail-key">Deadline</div>
        <div class="detail-value ${t.deadline_met ? 'td-met' : 'td-miss'}">${meetsNote}</div>
      </div>
      <div class="detail-row"><div class="detail-key">Status</div><div class="detail-value">${statusBadge(t.status, t.deadline_met)}</div></div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Provenance</div>
      ${provenanceRows.map(([f, prov, desc]) =>
        `<div class="provenance-row">
           <div class="prov-field">${f}</div>
           <div class="prov-type text-sm">${prov}</div>
           <div class="prov-desc">${desc}</div>
         </div>`
      ).join('')}
    </div>
  `;
}

// ── Comparison Page ────────────────────────────────────────────────────────────
$('cmp-run-btn').addEventListener('click', async () => {
  const scenario = $('cmp-scenario').value;
  const n_tasks  = parseInt($('cmp-ntasks').value);
  const seed     = parseInt($('cmp-seed').value);
  const checkboxes = document.querySelectorAll('.checkbox-group input[type=checkbox]:checked');
  const algorithms = Array.from(checkboxes).map(c => c.value);
  if (algorithms.length === 0) { alert('Select at least one algorithm'); return; }

  showLoading(`Comparing ${algorithms.length} algorithms on ${n_tasks} tasks…`);
  try {
    const res  = await fetch('/api/compare', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({scenario, n_tasks, algorithms, seed}),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    state.compareResult = data;
    renderComparison(data);
  } catch(e) {
    alert('Comparison error: ' + e.message);
  } finally { hideLoading(); }
});

const METRIC_ROWS = [
  { key:'avg_response_s',       label:'Avg Response Time (s)',     lower:true,  fmt: v => fmt(v,2) },
  { key:'p95_response_s',       label:'P95 Response Time (s)',     lower:true,  fmt: v => fmt(v,2) },
  { key:'deadline_satisfaction',label:'Deadline Satisfaction',     lower:false, fmt: v => pct(v) },
  { key:'n_completed',          label:'Tasks Completed',           lower:false, fmt: v => v },
  { key:'n_failed',             label:'Tasks Failed',              lower:true,  fmt: v => v },
  { key:'avg_cost',             label:'Avg Cost (CU)',             lower:true,  fmt: v => fmt(v,6) },
  { key:'total_energy_wh',      label:'Total Energy (Wh)',         lower:true,  fmt: v => fmt(v,4) },
  { key:'load_imbalance',       label:'Load Imbalance',            lower:true,  fmt: v => fmt(v,4) },
  { key:'mean_cpu_utilization', label:'Avg CPU Utilization',       lower:false, fmt: v => pct(v) },
  { key:'throughput',           label:'Throughput (tasks/s)',      lower:false, fmt: v => fmt(v,4) },
  { key:'wall_clock_s',         label:'Scheduling Overhead (s)',   lower:true,  fmt: v => fmt(v,3) },
];

function renderComparison(data) {
  $('cmp-empty').classList.add('hidden');
  $('cmp-content').classList.remove('hidden');

  const algs     = data.algorithms;
  const results  = data.results;

  // Header
  const thead = $('cmp-thead');
  thead.innerHTML = '<th>Metric</th>' + algs.map(a =>
    `<th>${a.toUpperCase().replace('_',' ')}</th>`
  ).join('');

  // Rows
  const tbody = $('cmp-tbody');
  tbody.innerHTML = '';
  for (const row of METRIC_ROWS) {
    const vals = algs.map(a => results[a]?.stats?.[row.key]);
    const nums = vals.map(Number).filter(n => !isNaN(n));
    const best  = row.lower ? Math.min(...nums) : Math.max(...nums);
    const worst = row.lower ? Math.max(...nums) : Math.min(...nums);
    const cells = vals.map((v, i) => {
      const n = Number(v);
      const cls = isNaN(n) ? '' : (n === best ? 'best' : n === worst ? 'worst' : '');
      return `<td class="${cls}">${v == null ? '—' : row.fmt(v)}</td>`;
    });
    tbody.innerHTML += `<tr><td>${row.label}</td>${cells.join('')}</tr>`;
  }

  // Charts
  const alg_labels = algs.map(a => a.toUpperCase().replace('_',' '));
  const COLORS = ['#3B82F6','#F59E0B','#10B981','#EF4444','#A78BFA'];

  function barChart(canvasId, label, dataFn) {
    destroyChart(canvasId);
    const ctx = $(canvasId).getContext('2d');
    state.charts[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: alg_labels,
        datasets: [{
          label,
          data: algs.map(a => results[a]?.stats?.[dataFn] || 0),
          backgroundColor: COLORS.slice(0, algs.length),
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true,
        plugins: {
          legend: { display: false },
          tooltip: { callbacks: { label: ctx => ctx.formattedValue } },
        },
        scales: {
          x: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
          y: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
        },
      },
    });
  }

  barChart('chart-rt', 'Avg Response Time (s)',    'avg_response_s');
  barChart('chart-li', 'Load Imbalance',           'load_imbalance');
  barChart('chart-en', 'Total Energy (Wh)',        'total_energy_wh');

  // Deadline chart (percentage)
  destroyChart('chart-dl');
  const ctxDl = $('chart-dl').getContext('2d');
  state.charts['chart-dl'] = new Chart(ctxDl, {
    type: 'bar',
    data: {
      labels: alg_labels,
      datasets: [{
        label: 'Deadline Satisfaction %',
        data: algs.map(a => ((results[a]?.stats?.deadline_satisfaction || 0) * 100).toFixed(1)),
        backgroundColor: COLORS.slice(0, algs.length),
        borderRadius: 4,
      }],
    },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
        y: { ticks:{color:'#94A3B8', callback: v => v+'%'}, grid:{color:'#2D3348'}, max:100 },
      },
    },
  });

  // Conclusion
  const qdaamStats = results['qdaam']?.stats;
  const fcfsStats  = results['fcfs']?.stats;
  let conclusion = '<div class="conclusion-title">📋 What the Results Show</div><div class="conclusion-text">';
  if (qdaamStats && fcfsStats && fcfsStats.avg_response_s > 0) {
    const rtImpr = ((fcfsStats.avg_response_s - qdaamStats.avg_response_s) / fcfsStats.avg_response_s * 100);
    const dlImpr = ((qdaamStats.deadline_satisfaction - fcfsStats.deadline_satisfaction) * 100);
    conclusion += `Under the <strong>${$('cmp-scenario').value}</strong> scenario with ${$('cmp-ntasks').value} tasks (Borg 2019 workload), `;
    if (rtImpr > 0)
      conclusion += `QDAAM reduced average response time by <strong>${rtImpr.toFixed(1)}%</strong> compared to FCFS. `;
    else
      conclusion += `FCFS achieved lower average response time than QDAAM on this workload. `;
    if (dlImpr > 0)
      conclusion += `Deadline satisfaction improved by <strong>${dlImpr.toFixed(1)} percentage points</strong>. `;
    conclusion += `These results come from actual simulation runs using the same workload and resource configuration for all algorithms — no values are hardcoded.`;
  } else {
    conclusion += 'Results are based on actual simulation runs using the same Borg 2019 workload. All metrics are calculated from the simulator output.';
  }
  conclusion += '</div>';
  $('cmp-conclusion').innerHTML = conclusion;
}

// ── Dataset Page ───────────────────────────────────────────────────────────────
let datasetStatsLoaded = false;

async function loadDatasetStats() {
  if (datasetStatsLoaded) return;
  try {
    const res  = await fetch('/api/dataset/stats');
    const data = await res.json();
    renderDatasetCharts(data);
    datasetStatsLoaded = true;
  } catch(e) { console.error('Dataset stats error:', e); }
}

function renderDatasetCharts(data) {
  // Priority distribution
  destroyChart('chart-ds-priority');
  const priorities = data.priority_distribution || {};
  const pLabels = Object.keys(priorities).slice(0, 12);
  const pData   = pLabels.map(k => priorities[k]);
  const ctx1 = $('chart-ds-priority').getContext('2d');
  state.charts['chart-ds-priority'] = new Chart(ctx1, {
    type: 'bar',
    data: { labels: pLabels, datasets: [{ label:'Count', data: pData, backgroundColor: '#3B82F6', borderRadius: 3 }] },
    options: {
      responsive: true,
      plugins: { legend:{display:false} },
      scales: {
        x: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
        y: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
      },
    },
  });

  // Runtime histogram
  destroyChart('chart-ds-runtime');
  const rh = data.runtime_histogram || {};
  const rLabels = (rh.edges || []).slice(0,-1).map(v => Number(v).toFixed(3));
  const rData   = rh.counts || [];
  const ctx2 = $('chart-ds-runtime').getContext('2d');
  state.charts['chart-ds-runtime'] = new Chart(ctx2, {
    type: 'bar',
    data: { labels: rLabels, datasets: [{ label:'Count', data: rData, backgroundColor: '#A78BFA', borderRadius: 3 }] },
    options: {
      responsive: true,
      plugins: { legend:{display:false} },
      scales: {
        x: { ticks:{color:'#94A3B8', maxRotation:45}, grid:{color:'#2D3348'} },
        y: { ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
      },
    },
  });
}

$('ds-load-btn').addEventListener('click', async () => {
  showLoading('Loading dataset sample…');
  try {
    const res  = await fetch('/api/dataset/sample?n=10');
    const data = await res.json();
    renderDatasetSample(data);
  } catch(e) { alert('Error loading sample: ' + e.message); }
  finally { hideLoading(); }
});

function renderDatasetSample(data) {
  const wrap = $('ds-sample-wrap');
  if (!data.rows || data.rows.length === 0) { wrap.innerHTML = '<div class="text-muted text-sm">No data</div>'; return; }
  const cols = data.columns;
  let html = `<div class="ds-table-wrap"><table class="ds-table">
    <thead><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr></thead>
    <tbody>`;
  for (const row of data.rows) {
    html += `<tr>${cols.map(c => `<td>${row[c] == null ? '—' : String(row[c]).slice(0,20)}</td>`).join('')}</tr>`;
  }
  html += '</tbody></table></div>';
  wrap.innerHTML = html;
}

// ── Nodes Page ─────────────────────────────────────────────────────────────────
let resourcesLoaded = false;

async function ensureResources() {
  if (state.resources) return state.resources;
  const res  = await fetch('/api/resources');
  state.resources = await res.json();
  return state.resources;
}

async function renderNodes() {
  showLoading('Loading resources…');
  try {
    const resources = await ensureResources();
    const tab    = state.nodeTab;
    const grid   = $('nodes-grid');
    const filtered = resources.filter(r => tab === 'all' || r.type === tab);
    grid.innerHTML = '';
    for (const r of filtered) {
      const isCloud = r.type === 'cloud';
      // Look up utilisation from last sim
      let avgCpu = 0;
      if (state.simResult) {
        const util = (state.simResult.utilisation || []).filter(u => u.resource_id === r.id);
        if (util.length) avgCpu = util.reduce((a,b) => a + b.cpu_utilization, 0) / util.length;
      }
      const pctCpu = (avgCpu * 100).toFixed(0);
      const fillCls = avgCpu > 0.8 ? 'critical' : avgCpu > 0.5 ? 'high' : 'cpu';
      grid.innerHTML += `
        <div class="node-card-full ${r.type}">
          <div class="node-full-header">
            <div class="node-full-id">${isCloud ? '☁' : '🔮'} ${r.id}</div>
            <span class="badge ${isCloud ? 'badge-cloud' : 'badge-edge'}">${r.tier_name || r.type}</span>
          </div>
          <div class="res-bar">
            <div class="res-bar-label"><span>CPU Utilisation (last sim)</span><span>${pctCpu}%</span></div>
            <div class="res-bar-track"><div class="res-bar-fill ${fillCls}" style="width:${pctCpu}%"></div></div>
          </div>
          <div class="node-specs-grid">
            <div class="node-spec">🏃 Cores: <span>${r.cores}</span></div>
            <div class="node-spec">⚡ MIPS: <span>${r.mips}</span></div>
            <div class="node-spec">🧠 RAM: <span>${r.memory_mb} MB</span></div>
            <div class="node-spec">🌐 BW: <span>${r.bandwidth_mbps} Mbps</span></div>
            <div class="node-spec">📡 Latency: <span>${r.latency_ms} ms</span></div>
            <div class="node-spec">💰 Cost/s: <span>${r.cost_per_s}</span></div>
            <div class="node-spec">🔋 Idle W: <span>${r.idle_w} W</span></div>
            <div class="node-spec">⚡ Max W: <span>${r.max_w} W</span></div>
            <div class="node-spec">📋 Queue cap: <span>${r.queue_capacity}</span></div>
          </div>
        </div>`;
    }
  } finally { hideLoading(); }
}

document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', function() {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    this.classList.add('active');
    state.nodeTab = this.dataset.tab;
    renderNodes();
  });
});

// ── Node Performance Page ──────────────────────────────────────────────────────
const NP_NODE_COLORS = [
  '#3B82F6','#8B5CF6','#10B981','#F59E0B','#EF4444',
  '#06B6D4','#EC4899','#84CC16','#F97316','#6366F1',
];

function switchPage_extended(name) {
  if (name === 'nodeperf') renderNodePerformance();
}

async function renderNodePerformance() {
  if (!state.simResult) {
    $('np-empty').classList.remove('hidden');
    $('np-content').classList.add('hidden');
    return;
  }
  $('np-empty').classList.add('hidden');
  $('np-content').classList.remove('hidden');

  // read params from overview controls (last sim)
  const scenario  = $('ov-scenario').value;
  const n_tasks   = parseInt($('ov-ntasks').value);
  const algorithm = $('ov-algorithm').value;
  const seed      = parseInt($('ov-seed').value);

  showLoading('Analysing node performance…');
  let data;
  try {
    const r = await fetch(`/api/node-performance?scenario=${scenario}&n_tasks=${n_tasks}&algorithm=${algorithm}&seed=${seed}`);
    if (!r.ok) throw new Error(await r.text());
    data = await r.json();
  } catch(e) {
    hideLoading();
    $('np-content').innerHTML = `<div class="empty-state"><div class="empty-state-title">Error loading node data</div><div class="empty-state-sub">${e.message}</div></div>`;
    return;
  }
  hideLoading();

  const nodes = data.nodes || [];
  const sys   = data.system || {};

  // algo badge
  $('np-algo-badge').innerHTML = `<span class="badge badge-cloud" style="font-size:12px;padding:5px 14px;">${(data.algorithm||'?').toUpperCase()}</span>`;

  // ── Summary cards ──────────────────────────────────────────────────────────
  const simS = state.simResult.stats;
  $('np-summary-row').innerHTML = `
    <div class="metric-card"><div class="metric-label">Nodes Used</div><div class="metric-value">${sys.n_nodes_used}</div><div class="metric-sub">${sys.n_cloud} Cloud · ${sys.n_edge} Edge</div></div>
    <div class="metric-card"><div class="metric-label">Total Tasks</div><div class="metric-value">${sys.total_tasks}</div><div class="metric-sub">across all nodes</div></div>
    <div class="metric-card"><div class="metric-label">Total Computation</div><div class="metric-value">${(sys.total_mi/1000).toFixed(0)}k MI</div><div class="metric-sub">million instructions</div></div>
    <div class="metric-card"><div class="metric-label">Load Imbalance</div><div class="metric-value ${simS.load_imbalance < 0.1 ? 'metric-good' : simS.load_imbalance < 0.25 ? 'metric-warn' : 'metric-bad'}">${fmt(simS.load_imbalance,4)}</div><div class="metric-sub">0 = perfect balance</div></div>
    <div class="metric-card"><div class="metric-label">Avg CPU Utilization</div><div class="metric-value">${pct(simS.mean_cpu_utilization)}</div><div class="metric-sub">across all nodes</div></div>
  `;

  const nodeIds    = nodes.map(n => n.resource_id);
  const nodeColors = nodes.map((_,i) => NP_NODE_COLORS[i % NP_NODE_COLORS.length]);
  const isCloud    = id => id.startsWith('cloud');

  // ── Tasks assigned bar chart ───────────────────────────────────────────────
  destroyChart('np-chart-tasks');
  const ctxT = $('np-chart-tasks').getContext('2d');
  state.charts['np-chart-tasks'] = new Chart(ctxT, {
    type: 'bar',
    data: {
      labels: nodeIds,
      datasets: [
        { label:'Completed', data: nodes.map(n=>n.n_completed), backgroundColor:'#059669', borderRadius:3 },
        { label:'Missed',    data: nodes.map(n=>n.n_missed),    backgroundColor:'#D97706', borderRadius:3 },
        { label:'Failed',    data: nodes.map(n=>n.n_failed),    backgroundColor:'#DC2626', borderRadius:3 },
      ],
    },
    options: {
      responsive:true, scales:{x:{stacked:true,ticks:{color:'#94A3B8'},grid:{color:'#2D3348'}},y:{stacked:true,ticks:{color:'#94A3B8'},grid:{color:'#2D3348'}}},
      plugins:{legend:{labels:{color:'#F1F5F9'}},tooltip:{mode:'index'}},
    },
  });

  // ── MI load chart ──────────────────────────────────────────────────────────
  destroyChart('np-chart-mi');
  const ctxM = $('np-chart-mi').getContext('2d');
  state.charts['np-chart-mi'] = new Chart(ctxM, {
    type: 'bar',
    data: {
      labels: nodeIds,
      datasets: [{ label:'Total MI', data: nodes.map(n=>(n.total_mi/1000).toFixed(1)), backgroundColor: nodeColors, borderRadius:3 }],
    },
    options: {
      responsive:true,
      plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>`${c.formattedValue}k MI`}}},
      scales:{x:{ticks:{color:'#94A3B8'},grid:{color:'#2D3348'}},y:{ticks:{color:'#94A3B8',callback:v=>v+'k'},grid:{color:'#2D3348'}}},
    },
  });

  // ── Detailed node cards ────────────────────────────────────────────────────
  const cardsEl = $('np-node-cards');
  cardsEl.innerHTML = '';
  for (const n of nodes) {
    const cloud    = isCloud(n.resource_id);
    const dlPct    = (n.deadline_satisfaction * 100).toFixed(1);
    const cpuPct   = (n.avg_cpu_util * 100).toFixed(0);
    const maxCpuPct= (n.max_cpu_util * 100).toFixed(0);
    const fillCls  = n.avg_cpu_util > 0.8 ? 'critical' : n.avg_cpu_util > 0.5 ? 'high' : 'cpu';
    const dlCls    = n.deadline_satisfaction >= 0.8 ? 'metric-good' : n.deadline_satisfaction >= 0.5 ? 'metric-warn' : 'metric-bad';

    const catRows = Object.entries(n.category_breakdown || {}).map(([c,cnt]) =>
      `<span class="badge badge-${c}" style="font-size:11px;">${c}: ${cnt}</span>`
    ).join(' ');

    cardsEl.innerHTML += `
      <div class="card" style="padding:16px; border-left:4px solid ${cloud ? 'var(--cloud-light)' : 'var(--edge-light)'};">
        <div class="flex-between" style="margin-bottom:12px;">
          <div style="font-size:15px;font-weight:700;">${cloud ? '☁' : '🔮'} ${n.resource_id}</div>
          <span class="badge ${cloud ? 'badge-cloud' : 'badge-edge'}">${cloud ? 'Cloud VM' : 'Edge Node'}</span>
        </div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;">
          <div class="metric-card" style="padding:10px;text-align:center;">
            <div class="metric-label" style="font-size:11px;">Tasks Assigned</div>
            <div class="metric-value" style="font-size:22px;">${n.n_assigned}</div>
          </div>
          <div class="metric-card" style="padding:10px;text-align:center;">
            <div class="metric-label" style="font-size:11px;">Deadline Met</div>
            <div class="metric-value ${dlCls}" style="font-size:22px;">${dlPct}%</div>
          </div>
        </div>

        <div class="res-bar" style="margin-bottom:8px;">
          <div class="res-bar-label"><span>Avg CPU Utilization</span><span>${cpuPct}%</span></div>
          <div class="res-bar-track"><div class="res-bar-fill ${fillCls}" style="width:${cpuPct}%"></div></div>
        </div>
        <div style="font-size:11px;color:var(--text-muted);margin-bottom:10px;">Peak: ${maxCpuPct}%</div>

        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;font-size:12px;margin-bottom:10px;">
          <div>⏱ Avg Wait: <strong>${fmt(n.avg_wait_s,2)} s</strong></div>
          <div>⚙ Avg Exec: <strong>${fmt(n.avg_exec_s,2)} s</strong></div>
          <div>📡 Avg RT: <strong>${fmt(n.avg_response_s,2)} s</strong></div>
          <div>🔋 Energy: <strong>${fmt(n.total_energy_wh,4)} Wh</strong></div>
          <div>💰 Total Cost: <strong>${fmt(n.total_cost,5)} CU</strong></div>
          <div>✗ Missed: <strong style="color:var(--warning);">${n.n_missed}</strong></div>
        </div>

        <div style="font-size:11px;color:var(--text-muted);margin-bottom:4px;">Task categories:</div>
        <div>${catRows || '<span style="color:var(--text-muted);font-size:11px;">—</span>'}</div>
      </div>`;
  }

  // ── Utilization timeline ───────────────────────────────────────────────────
  destroyChart('np-chart-util');
  const utilCtx = $('np-chart-util').getContext('2d');
  // Build datasets per node
  const utilDatasets = nodes.filter(n => n.util_timeline?.length > 0).map((n, i) => {
    const tl = n.util_timeline;
    return {
      label: n.resource_id,
      data: tl.map(u => ({ x: parseFloat(u.time.toFixed(0)), y: parseFloat((u.cpu*100).toFixed(1)) })),
      borderColor: NP_NODE_COLORS[i % NP_NODE_COLORS.length],
      backgroundColor: 'transparent',
      borderWidth: 1.5,
      pointRadius: 0,
      tension: 0.3,
    };
  });
  state.charts['np-chart-util'] = new Chart(utilCtx, {
    type: 'line',
    data: { datasets: utilDatasets },
    options: {
      responsive:true,
      parsing: false,
      scales: {
        x: { type:'linear', title:{display:true,text:'Simulation Time (s)',color:'#94A3B8'}, ticks:{color:'#94A3B8'}, grid:{color:'#2D3348'} },
        y: { title:{display:true,text:'CPU %',color:'#94A3B8'}, ticks:{color:'#94A3B8',callback:v=>v+'%'}, grid:{color:'#2D3348'}, min:0, max:100 },
      },
      plugins: { legend:{labels:{color:'#F1F5F9',boxWidth:12,font:{size:11}}}, tooltip:{mode:'index',intersect:false} },
    },
  });

  // ── Accuracy / what was missed ─────────────────────────────────────────────
  const totalMissed = nodes.reduce((s,n)=>s+n.n_missed,0);
  const totalFailed = nodes.reduce((s,n)=>s+n.n_failed,0);
  const totalDone   = nodes.reduce((s,n)=>s+n.n_completed,0);
  const totalAll    = nodes.reduce((s,n)=>s+n.n_assigned,0);
  const overallDL   = totalAll > 0 ? (totalDone / totalAll * 100).toFixed(1) : '0';
  const missRate    = totalAll > 0 ? (totalMissed / totalAll * 100).toFixed(1) : '0';
  const failRate    = totalAll > 0 ? (totalFailed / totalAll * 100).toFixed(1) : '0';

  $('np-accuracy-cards').innerHTML = `
    <div class="metric-card" style="text-align:center;">
      <div class="metric-label">Completion Rate</div>
      <div class="metric-value metric-good" style="font-size:28px;">${overallDL}%</div>
      <div class="metric-sub">${totalDone} / ${totalAll} tasks completed on time</div>
    </div>
    <div class="metric-card" style="text-align:center;">
      <div class="metric-label">Deadline Miss Rate</div>
      <div class="metric-value ${parseFloat(missRate)>20?'metric-bad':parseFloat(missRate)>5?'metric-warn':'metric-good'}" style="font-size:28px;">${missRate}%</div>
      <div class="metric-sub">${totalMissed} tasks completed late</div>
    </div>
    <div class="metric-card" style="text-align:center;">
      <div class="metric-label">Failure Rate</div>
      <div class="metric-value ${parseFloat(failRate)>10?'metric-bad':parseFloat(failRate)>2?'metric-warn':'metric-good'}" style="font-size:28px;">${failRate}%</div>
      <div class="metric-sub">${totalFailed} tasks could not be scheduled</div>
    </div>
  `;

  // Misses per node bar chart
  destroyChart('np-chart-misses');
  const missCtx = $('np-chart-misses').getContext('2d');
  state.charts['np-chart-misses'] = new Chart(missCtx, {
    type: 'bar',
    data: {
      labels: nodeIds,
      datasets: [
        { label:'Missed', data: nodes.map(n=>n.n_missed), backgroundColor:'#D97706', borderRadius:3 },
        { label:'Failed', data: nodes.map(n=>n.n_failed), backgroundColor:'#DC2626', borderRadius:3 },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive:true,
      plugins:{legend:{labels:{color:'#F1F5F9'}}},
      scales:{
        x:{ticks:{color:'#94A3B8'},grid:{color:'#2D3348'}},
        y:{ticks:{color:'#94A3B8'},grid:{color:'#2D3348'}},
      },
    },
  });

  // ── Task table with node filter ────────────────────────────────────────────
  const filterSel = $('np-node-filter');
  filterSel.innerHTML = '<option value="all">All nodes</option>' +
    nodeIds.map(id => `<option value="${id}">${id}</option>`).join('');

  function renderNpTable(filterNode) {
    const tbody = $('np-task-tbody');
    tbody.innerHTML = '';
    const allTasks = nodes.flatMap(n => (n.tasks || []).map(t => ({...t, _node: n.resource_id, _type: n.type})));
    const show = filterNode === 'all' ? allTasks : allTasks.filter(t => t._node === filterNode);
    for (const t of show.slice(0,300)) {
      const cls = t.deadline_met ? 'td-met' : t.status === 'deadline_missed' ? 'td-miss' : 'td-fail';
      tbody.innerHTML += `<tr onclick="inspectTask('${t.task_id}')" style="cursor:pointer;">
        <td class="td-mono" style="font-size:11px;">${t.task_id}</td>
        <td>${catBadge(t.category)}</td>
        <td>${resBadge(t._node)}</td>
        <td><span class="badge ${t._type==='cloud'?'badge-cloud':'badge-edge'}">${t._type}</span></td>
        <td class="td-mono">${fmt(t.wait_s,2)}</td>
        <td class="td-mono">${fmt(t.exec_s,2)}</td>
        <td class="td-mono">${fmt(t.response_s,2)}</td>
        <td class="td-mono">${fmt(t.energy_j,2)}</td>
        <td class="${cls}">${statusBadge(t.status,t.deadline_met)}</td>
      </tr>`;
    }
  }

  renderNpTable('all');
  filterSel.onchange = () => renderNpTable(filterSel.value);
}

// ── Init ──────────────────────────────────────────────────────────────────────
(async () => {
  // Pre-load resources for topology
  try { await ensureResources(); } catch(e) { /* silent */ }
})();
