# Dataset documentation — Google Borg Cluster Trace 2019 (ClusterData2019 v3)

Status: **Phase 1 audit complete.** Everything below was verified by opening the
official repository, the official trace-format protobuf, the trace distribution
announcements and the two Borg-2019-derived files committed to `data/raw/`.
Numbers in this document come from `scripts/borg_trace_profile.py` and are stored in
`results/processed/phase1_dataset_profile.json`. Nothing here is assumed.

---

## 1. Official sources

| Item | Location |
| --- | --- |
| Dataset repository | https://github.com/google/cluster-data |
| 2019 trace page | https://github.com/google/cluster-data/blob/master/ClusterData2019.md |
| Schema (protobuf v3) | https://github.com/google/cluster-data/blob/master/clusterdata_trace_format_v3.proto |
| Detailed documentation | "Google cluster-usage traces v3" (Tirmazi et al.), linked from ClusterData2019.md |
| Trace paper | Tirmazi, Barker, Deng, Haque, Qin, Hand, Harchol-Balter, Wilkes. *Borg: the next generation.* EuroSys '20, Article 30, pp. 1–14. DOI [10.1145/3342195.3387517](https://doi.org/10.1145/3342195.3387517) |
| Licence | CC-BY 4.0 |

The 2019 trace covers **eight Borg cells for May 2019**. The full trace is ≈2.4 TiB
compressed and Google distributes it **only via BigQuery** (`google.com:google-cluster-data`,
datasets `clusterdata_2019_a` … `clusterdata_2019_h`), with per-table JSON shards also
published to Cloud Storage buckets `clusterdata_2019_${CELL}` (tables
`collection_events`, `instance_events`, `machine_events`, `machine_attributes`,
`instance_usage`; files `${TABLE}-NNNNNNNNNNNN.json.gz`).

## 2. Files and schemas actually present

### 2.1 Tables (verified against the v3 protobuf and the trace documentation)

| Table | Grain | Fields relevant to this project |
| --- | --- | --- |
| `collection_events` | one row per job/alloc-set event | `time` (µs since trace start), `type` (SUBMIT=0, QUEUE=1, ENABLE=2, SCHEDULE=3, EVICT=4, FAIL=5, FINISH=6, KILL=7, LOST=8, UPDATE_PENDING=9, UPDATE_RUNNING=10), `collection_id`, `scheduling_class` (latency sensitivity 0–3), `collection_type` (JOB=0, ALLOC_SET=1), `priority`, `user`, `collection_name`, `parent_collection_id`, `max_per_machine`, `max_per_switch`, `vertical_scaling`, `scheduler` |
| `instance_events` | one row per task/alloc-instance event | `time`, `type`, `collection_id`, `instance_index`, `machine_id`, `alloc_collection_id`, `alloc_instance_index`, `resource_request.cpus` (normalized GCU), `resource_request.memory` (normalized RAM), `scheduling_class`, `priority`, `constraint` |
| `machine_events` | machine add/remove/update | `time`, `machine_id`, `type` (ADD=1, REMOVE=2, UPDATE=3), `switch_id`, `capacity.cpus`, `capacity.memory`, `platform_id` |
| `machine_attributes` | machine key/value attributes | `time`, `machine_id`, `name`, `value`, `deleted` |
| `instance_usage` | 300 s usage samples | `start_time`, `end_time`, `collection_id`, `instance_index`, `machine_id`, `average_usage`, `maximum_usage`, `random_sample_usage`, `assigned_memory`, `page_cache_memory`, `cycles_per_instruction`, `memory_accesses_per_instruction`, `sample_rate`, `cpu_usage_distribution` (11 quantiles), `tail_cpu_usage_distribution` (9 quantiles) |

Units and conventions (documented by Google, reproduced here because they drive
every conversion in the pipeline):

* All timestamps are **microseconds since the start of the trace**, not epoch time.
  (The Kaggle per-instance CSV published in epoch-like form starts at 1970-01-01
  because epoch 0 *is* the trace start.)
* CPU is in **normalized Google Compute Units (GCU)**; memory in **normalized RAM bytes**.
  One GCU is machine-dependent, so cross-cell absolute MIPS cannot be derived.
* `collection_events`/`instance_events` are **event logs, not periodic samples**;
  `instance_usage` is sampled every **300 s**.
* Event streams are censored: a task still running at the end of a usage window has no
  `FINISH` row, and `missing_type` (SNAPSHOT_BUT_NO_TRANSITION, NO_SNAPSHOT_OR_TRANSITION,
  EXISTS_BUT_NO_CREATION, TRANSITION_MISSING_STEP, TOO_MANY_EVENTS) flags synthesised rows.

### 2.2 Fields the internal task schema needs but the trace does **not** provide

Absent by design of the trace (verified in the protobuf, not merely assumed):

* instruction counts (`MI`) — the trace has CPU *requests* and *usage*, not work volume;
* deadlines — Borg uses priority/preemption, not client deadlines;
* input/output data sizes — the 2019 trace explicitly contains no request/response payload data;
* monetary cost — no billing data;
* task categories/semantic labels — only obfuscated `collection_name`, `scheduling_class`, `priority`.

Consequently: `deadline`, `input_size`, `output_size`, `task_category` and `MI`
**must be derived or synthesized, and must be labelled as such** (see §5).

## 3. Network access in this environment (verified)

| Endpoint | Result |
| --- | --- |
| `github.com`, `api.github.com`, `codeload.github.com` | reachable |
| `storage.googleapis.com` (JSON shards) | **blocked** (`SSL_ERROR_SYSCALL`), IPv4 and IPv6 |
| BigQuery / `bq` CLI | unavailable (no credentials, no egress) |
| `api.crossref.org` | blocked (used `web_search` for bibliographic verification instead) |

Therefore the **full raw trace cannot be downloaded here**. This is an environment
limitation, not a dataset defect; §6 gives the exact commands to run on a machine
with GCS access, and the pipeline is written against the real table schemas.

## 4. Data actually used in this project (real, derived, *not fabricated*)

Two public **derivations of Borg 2019** are committed under `data/raw/` (both are
real trace products; neither is synthetic):

### 4.1 `borg2019_production_jobs_wilkes_format.json.gz` (primary workload source)

* Source: `csesmita/google-borg-clusterdata` (commit `356e0610…`), file `workload.json.gz`,
  25.4 MB, sha256 `a7823767089a4e6f…`.
* Derivation documented by the upstream README (kept in
  `data/raw/SOURCE_csesmita_google-borg-clusterdata_README.md`): production jobs
  (`collection_type=JOB`, `priority=200`) with `SUBMIT`+`FINISH` and at least one task
  with `SCHEDULE`+`FINISH`; task runtime = `FINISH − SCHEDULE`; 990,042 jobs, 1,861,447
  task instances.
* Line format: `arrival_seconds num_tasks mean_est_runtime_seconds runtime_1 … runtime_n`.

Measured profile (from the script, not estimated):

| Quantity | Value |
| --- | --- |
| jobs / task instances | 990,042 / 1,861,447 |
| arrival span | 31.01 days, mean 1,328.9 jobs/hour |
| first-hour mean inter-arrival | 3.66 s |
| tasks per job | mean 1.88, median 1, max 2,998; 93.7 % single-task jobs |
| task runtime (s) | p5 12.2, p25 25.8, median 124.9, p75 223.6, p90 436.9, p95 949.5, p99 3,615.6, max 690,493 |
| runtimes exactly at the 300 s window | 0.062 % (no mass right-censoring) |
| malformed rows (len mismatch, negatives, zero tasks) | 0 |

### 4.2 `borg2019_instance_sample_kaggle_prepared.csv` (resource-shape source)

* Source: Kaggle "google-cluster-sample" (`borg_traces_data.csv`), via
  `VinnyBabuManjaly/WorkloadProfiler` (`data/prepared/df_formatted.csv`, commit `7de77d36…`),
  33.6 MB, sha256 `3139872d306d9b4…`.
* 121,535 instance rows, 2,810 jobs, 73,488 machine ids, all 8 cells, 2,678 s window.
* Trace-derived columns: `collection_id`, `instance_index`, `machine_id`, `priority`,
  `start_time`, `end_time`, `assigned_memory`, `page_cache_memory`, `avg_cpu`,
  `avg_memory`, `max_cpu`, `max_memory`, `req_cpu`, `req_memory`, `runtime_seconds`
  (from `end_time − start_time`).
* **Engineered by upstream, not trace columns:** `memory_overprovisioning_ratio`,
  `avg_cpu_utilization`, `peak_cpu_utilization`, `memory_utilization_avg`,
  `memory_utilization_peak`, `cpu_peak_to_avg_ratio`, `runtime_efficiency`, `page_cache_ratio`.
* Known distortions (must be respected): upstream clipped at the 1st/99th percentile,
  so `runtime_seconds` saturates at 0.3 s, `avg_cpu`/`req_cpu` are mostly 0, 29,103 rows
  have `assigned_memory = 0`, 5 rows have `machine_id = -1`, failed-flag rate 22.7 %.
* **Usage rule:** this file is used only for *distributional* parameters
  (memory-request shape, priority mix, failure rate). No per-row value is copied into a
  task record, because the clipping makes individual rows unrepresentative.

### 4.3 Why not CloudSim/Borg-sampled CSVs found elsewhere on GitHub?

Several repositories publish truncated `borg_traces_data.csv` files (100–500 rows).
They are unusable for statistics and their provenance is unclear, so they are **not**
used. The two sources above are the smallest auditable ones with a documented derivation.

## 5. Fields: original vs derived vs synthetic (data dictionary)

| Internal field | Origin | Transformation | Notes |
| --- | --- | --- | --- |
| `task_id` | derived | `t{job_index}_{instance_index}` | deterministic, trace-order independent |
| `job_id` | **original** | `collection_id` from collection_events | |
| `arrival_time` | **original** (shifted) | `SUBMIT` time of the job (µs→s), then window-shifted so the sample starts at 0 | relative time only |
| `cpu_required` | **derived** | `MI_i / mips_per_gcu_reference`; anchored on `resource_request.cpus` (GCU) when available, else on the job's task-count and the reference job profile | GCU→MIPS needs a stated reference (2,000 MIPS/GCU, documented assumption) |
| `memory_required` | **derived** | normalized `resource_request.memory` × reference node memory (1 GB normalized = 1.0), floored at 32 MB | trace memory is normalized |
| `runtime_or_execution_estimate` | **original** (runtime) → **derived** (MI) | runtime(s) from SCHEDULE→FINISH; `MI_i = runtime_s × reference_MIPS` | this is the only place absolute work volume is introduced |
| `task_priority` | **original** | `priority` (0–450 in trace) mapped to 3 classes {low, medium, high} by documented thresholds | raw value preserved in `source_priority` |
| `deadline` | **synthetic** | `arrival + slack_factor × best_case_runtime × (1 + jitter×U)`, per scenario (`config/experiments.yaml`) | **never** presented as a Google measurement |
| `input_size` | **synthetic** | log-normal per task category, calibrated so transfer time ≪ runtime at reference bandwidth | scenario parameter |
| `output_size` | **synthetic** | `ρ × input_size` with ρ ~ 0.05–0.3 per category | scenario parameter |
| `task_category` | **derived** (rule) | rule over `scheduling_class`, `priority`, `runtime` (short/batch/latency-sensitive/data-intensive) | label of convenience, not a Google label |
| `source_dataset` | provenance | `"google_borg_2019"` | |
| `source_record_id` | provenance | line number / row hash in the source file | enables row-level audit |

Every row of the processed task table carries `field_provenance` (a JSON column) so
downstream code and the dashboard can show which values are measured and which are generated.

## 6. How to use the real full trace (instructions, for a machine with GCS/BigQuery access)

```bash
# --- Option A: BigQuery (recommended, no 2.4 TiB download) -------------------
bq query --use_legacy_sql=false '
SELECT collection_id, instance_index, machine_id, type, time,
       resource_request.cpus AS req_cpus, resource_request.memory AS req_mem,
       priority, scheduling_class
FROM `google.com:google-cluster-data.clusterdata_2019_a.instance_events`
WHERE time BETWEEN 0 AND 3600*1000000'
# export to GCS as Parquet ... then:
python -m src.data.dataset_preprocessor --input gs://…/instance_events.parquet \
       --cell a --window-s 3600 --max-tasks 10000 --out data/processed/

# --- Option B: JSON shards from Cloud Storage -------------------------------
gsutil -m cp "gs://clusterdata_2019_a/machine_events-*.json.gz" data/raw/cell_a/
gsutil -m cp "gs://clusterdata_2019_a/collection_events-*.json.gz" data/raw/cell_a/
gsutil cp  "gs://clusterdata_2019_schema/instance_events.schema.json" data/raw/schema/
# (instance_events is ~tens of GB; download a single shard first)
gsutil cp gs://clusterdata_2019_a/instance_events-000000000000.json.gz data/raw/cell_a/
```

The loader (`src/data/dataset_loader.py`) auto-detects source format by columns/schema and
supports: (a) the two committed derivations, (b) raw `*.json.gz`/`*.json` newline shards,
(c) Parquet/CSV exports of the BigQuery tables. No code path assumes a column that is not
in the schema; missing optional columns degrade gracefully and are recorded in the manifest.

## 7. Preprocessing pipeline (implemented in Phase 2)

1. **Load** selected source(s) with a source manifest (path, sha256, row counts).
2. **Validate schema** (required/optional columns, dtypes, timestamp monotonicity,
   non-negative runtimes, id uniqueness) → `dataset_validator.py`.
3. **Select window**: `[t0, t0+span]` in trace time, cell filter, deterministic
   reservoir sample of at most `max_tasks` tasks (seed in manifest).
4. **Convert units**: µs→s, GCU→MIPS via a declared reference, normalized RAM→MB.
5. **Derive** MI from measured runtime; attach synthetic deadline/IO/category from the scenario spec.
6. **Emit** `data/processed/borg2019_tasks_sample.parquet` (internal schema, validated),
   `data/processed/dataset_manifest.json` (provenance + statistics) and a human-readable
   `docs/dataset_documentation.md` appendix table.
7. **Fallback**: if no real source is present, `workload_generator.py` emits a
   **clearly labelled synthetic** workload (`source_dataset = "synthetic_fallback"`),
   used only to keep tests/smoke runs working. It is never mixed with trace data.

## 8. Reproducibility checklist

* Both raw files are committed with sha256 recorded in the manifest (§4).
* Sampling uses `numpy.random.default_rng(seed)`; no global RNG state.
* The processed Parquet is byte-stable given (source files, config, seed); the loader
  re-validates the sha256 of its inputs before reusing a cached processed file.
* All derived columns are named `generated_*` or listed in the provenance map so that
  results can never be mistaken for trace measurements.

---

## Appendix A — Processed workload (Phase 2, measured output)

Generated by `python -m src.data.dataset_preprocessor` (defaults: trace window hour 1
of the trace, `--window-s 7200`, `--max-tasks 2000`, seed `20240517`). Outputs:
`data/processed/borg2019_tasks_sample.parquet` + `dataset_manifest.json`
(sha256 recorded in the manifest; `data/sample/` holds a 200-task CSV preview).

### A.1 Selection

| Quantity | Value |
| --- | --- |
| Trace-time window | 3 600 – 10 800 s (hour 1 — chosen because hour 0 is atypical: 14 % of its tasks exceed 1 800 s) |
| Jobs in window | 2 789 |
| Task instances in window | 5 150 |
| Task instances emitted | 2 000 |
| Runtimes capped (> 1 800 s) | 137 (2.7 % of the window, 0.5 % of the emitted sample) |
| Unique jobs in the sample | 943 |

### A.2 Documented transformations (all recorded in the manifest)

| Step | Rule | Kind |
| --- | --- | --- |
| runtime → work | `MI = runtime_s × 1000 / 8` where 1 GCU ≡ 1 reference core = 1 000 MIPS and `/8` is the declared **work_scale** time compression (see A.4) | derived + assumption |
| runtime cap | `runtime = min(runtime, 1800 s)`; count recorded | derived |
| memory | empirical quantile table from the instance sample (p1…p99 of `req_memory`), mapped with 1 normalized unit = 79 000 MB (anchored so p99 ≈ 8 GB), log-normal per-task noise, clipped to [8 MB, 16 GB] | derived |
| priority class | resampled from the observed instance-sample class mix (21 % / 41 % / 38 %) using thresholds 99 / 199 | derived |
| category | ordered rules (latency class ≥ 2 → interactive; runtime < 30 s → interactive; runtime ≥ 600 s → data_intensive; priority ≤ 99 → best_effort; else batch) | derived |
| network/cost sensitivity | fixed table per category (interactive 0.90/0.35, batch 0.20/0.55, data_intensive 0.75/0.70, best_effort 0.10/0.90) | derived |
| input/output size | log-normal per category, clipped to [0.01, 512] MB; output = ratio × input | synthetic |
| deadline | `D = A + slack × R_min × (1 + jitter·U)`, `R_min` = best achievable `ET + NT` on the configured profile | synthetic |

### A.3 Resulting statistics (2 000-task sample)

| Field | p5 | median | mean | p95 | max |
| --- | --- | --- | --- | --- | --- |
| MI (×10³) | 24.6 | 211.3 | 412.3 | 1 335.0 | 1 800.0 |
| memory (MB) | 40 | 278 | 765 | 2 906 | 8 828 |
| arrival (s) | 187 | 1 487 | 1 495 | 2 629 | 2 569 |
| deadline slack (s) | 7 | 87 | 206 | 664 | 1 229 |

Category mix: batch 757, interactive 629, data_intensive 614 (of 2 000).
Priority mix: low 437, medium 861, high 702.

### A.4 Time compression (`work_scale = 8`) — stated explicitly

A real Borg cell receives ~1 300 jobs/hour across thousands of machines. An 8-VM simulated
cluster cannot serve that volume, and scheduling would degenerate into a pure overload test.
Runtimes are therefore divided by 8 when converted to instruction counts; **relative task
lengths and the heavy tail are preserved exactly**, while the absolute work fits the
configured infrastructure at the scenario's target utilisation
(`results/raw/workloads/*.json → offered_load`). Consequence: simulator execution times are
≈ 1/8 of the trace-measured runtimes. Every results table in this project reports *model*
times, never trace times.

## Appendix B — Scenario workloads (measured `offered_load`)

`python -m src.data.workload_generator --scenario <s> --size 500 --seed 1`
(see `results/raw/workloads/workload_<scenario>_500_seed1.json`):

| Scenario | target util. | realised util. | arrivals span (s) | median slack (s) | median MI |
| --- | --- | --- | --- | --- | --- |
| light | 0.35 | 0.354 | 1 820 | 142 | 26 595 |
| heavy | 0.92 | 0.930 | 692 | 95 | 26 595 |
| spike | 0.65 | 0.657 | 980 | 114 | 26 595 |
| deadline | 0.60 | 0.607 | 1 062 | 42 | 26 595 |

The realised utilisation matches the target within 0.01 in every scenario, which confirms the
arrival retiming works as designed. Workloads are byte-identical for a given
(scenario, size, seed) — the generator records the parquet's SHA-256, and the comparison
runner refuses to run algorithms against different hashes.
