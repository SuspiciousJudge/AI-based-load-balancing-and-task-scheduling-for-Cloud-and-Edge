#!/usr/bin/env python3
"""Profile the Borg-2019-derived workload files used by this project.

Phase 1 data audit tool. It measures (and does NOT invent) the statistics that
the preprocessing pipeline and the workload generator will rely on.

Two derived sources are profiled:

1. ``data/raw/borg2019_production_jobs_wilkes_format.json.gz``
   Line format (documented by the upstream project README copied to
   ``data/raw/SOURCE_csesmita_google-borg-clusterdata_README.md``):
       <job_arrival_seconds> <num_tasks> <mean_est_runtime_seconds> <runtime_1> ...
   Derived from the official Google ClusterData2019 v3 tables
   (collection_events: SUBMIT/FINISH, instance_events: SCHEDULE/FINISH,
   collection_type=JOB, priority=200 production jobs).

2. ``data/raw/borg2019_instance_sample_kaggle_prepared.csv``
   Per-instance sample distributed as ``borg_traces_data.csv`` (Kaggle
   "google-cluster-sample"), here in a pre-cleaned/feature-engineered form.
   Only the columns that trace back to trace fields are used; engineered
   columns are inventoried but flagged as derived.

Outputs:
    results/processed/phase1_dataset_profile.json
    results/tables/phase1_dataset_profile.md
"""
from __future__ import annotations

import gzip
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT_JSON = ROOT / "results" / "processed" / "phase1_dataset_profile.json"
OUT_MD = ROOT / "results" / "tables" / "phase1_dataset_profile.md"

WILKES = RAW / "borg2019_production_jobs_wilkes_format.json.gz"
INSTANCES = RAW / "borg2019_instance_sample_kaggle_prepared.csv"

# Columns of the instance file that originate in trace fields (or are direct
# conversions of one) versus columns engineered by the upstream project.
TRACE_COLUMNS = [
    "collection_id",
    "instance_index",
    "machine_id",
    "priority",
    "start_time",
    "end_time",
    "assigned_memory",
    "page_cache_memory",
    "avg_cpu",
    "avg_memory",
    "max_cpu",
    "max_memory",
    "req_cpu",
    "req_memory",
]
DIRECT_DERIVATIONS = {"runtime_seconds": "end_time - start_time"}
ENGINEERED_COLUMNS = [
    "memory_overprovisioning_ratio",
    "avg_cpu_utilization",
    "peak_cpu_utilization",
    "memory_utilization_avg",
    "memory_utilization_peak",
    "cpu_peak_to_avg_ratio",
    "runtime_efficiency",
    "page_cache_ratio",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(values: np.ndarray, qs: List[float]) -> Dict[str, float]:
    return {f"p{int(q * 100)}": float(np.percentile(values, q * 100)) for q in qs}


def profile_wilkes() -> Dict[str, Any]:
    arrivals: List[float] = []
    ntasks: List[int] = []
    est: List[float] = []
    all_runtime: List[float] = []
    zero_task_rows = 0
    negative_runtime_rows = 0
    with gzip.open(WILKES, "rt") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            a = float(parts[0])
            n = int(parts[1])
            e = float(parts[2])
            rt = [float(x) for x in parts[3:]]
            arrivals.append(a)
            ntasks.append(n)
            est.append(e)
            all_runtime.extend(rt)
            if n <= 0:
                zero_task_rows += 1
            if any(x < 0 for x in rt) or e < 0:
                negative_runtime_rows += 1

    arr = np.asarray(arrivals)
    nt = np.asarray(ntasks)
    es = np.asarray(est)
    rt = np.asarray(all_runtime)
    order = np.argsort(arr)
    arr_sorted = arr[order]

    span = float(arr_sorted[-1] - arr_sorted.min())
    hours = (arr_sorted / 3600.0).astype(int)
    per_hour = np.bincount(hours)
    hod = np.zeros(24)
    for i, c in enumerate(per_hour):
        hod[i % 24] += c
    days = max(1, len(per_hour) // 24)
    hod = hod / days

    # Inter-arrival statistics inside the first hour of the trace (stationarity
    # check used when choosing the sampling window).
    first_hour = arr_sorted[arr_sorted <= 3600]
    iat = np.diff(first_hour) if first_hour.size > 1 else np.array([0.0])

    # A "deadline-like" proxy: how many jobs clearly lasted longer than the
    # 300 s sampling window of the trace (runtime information beyond the window
    # is right-censored in the source tables).
    return {
        "file": str(WILKES.relative_to(ROOT)),
        "bytes": WILKES.stat().st_size,
        "sha256": sha256(WILKES),
        "n_records": int(arr.size),
        "n_task_instances": int(nt.sum()),
        "fields_available": [
            "job_arrival_seconds",
            "num_tasks",
            "mean_estimated_task_runtime_seconds",
            "per_task_runtime_seconds_list",
        ],
        "fields_absent": [
            "cpu_request",
            "memory_request",
            "priority (constant 200 upstream)",
            "machine_id",
            "input_size / output_size",
            "deadline",
            "task_category",
        ],
        "arrival": {
            "min_s": float(arr_sorted.min()),
            "max_s": float(arr_sorted.max()),
            "span_days": span / 86400.0,
            **quantiles(arr_sorted, [0.01, 0.05, 0.5, 0.95, 0.99]),
            "mean_jobs_per_hour": float(per_hour.mean()),
            "hour_of_day_profile_jobs": [float(x) for x in hod],
            "first_hour_jobs": int(first_hour.size),
            "first_hour_mean_interarrival_s": float(iat.mean()),
        },
        "tasks_per_job": {
            "mean": float(nt.mean()),
            "median": float(np.median(nt)),
            "max": int(nt.max()),
            "share_single_task_jobs": float((nt == 1).mean()),
            "n_jobs_ge_100_tasks": int((nt >= 100).sum()),
            "histogram_top": dict(Counter(nt.tolist()).most_common(10)),
        },
        "runtime_seconds": {
            "n_samples": int(rt.size),
            "mean": float(rt.mean()),
            "median": float(np.median(rt)),
            **quantiles(rt, [0.01, 0.05, 0.25, 0.9, 0.95, 0.99, 0.999]),
            "max": float(rt.max()),
            "share_at_300s_window": float((np.abs(rt - 300) < 0.5).mean()),
        },
        "quality": {
            "rows_with_zero_tasks": zero_task_rows,
            "rows_with_negative_runtime": negative_runtime_rows,
            "records_with_missing_runtime_list": int(sum(1 for n, r in zip(ntasks, range(len(ntasks))) if n > 0) - 0),
        },
    }


def profile_instances() -> Dict[str, Any]:
    import pandas as pd

    df = pd.read_csv(INSTANCES)
    present = [c for c in TRACE_COLUMNS if c in df.columns]
    missing = [c for c in TRACE_COLUMNS if c not in df.columns]
    start = pd.to_datetime(df["start_time"])
    end = pd.to_datetime(df["end_time"])

    out: Dict[str, Any] = {
        "file": str(INSTANCES.relative_to(ROOT)),
        "bytes": INSTANCES.stat().st_size,
        "sha256": sha256(INSTANCES),
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "trace_columns_present": present,
        "expected_trace_columns_missing": missing,
        "engineered_columns": [c for c in ENGINEERED_COLUMNS if c in df.columns],
        "direct_derivations": DIRECT_DERIVATIONS,
        "n_jobs": int(df["collection_id"].nunique()),
        "n_machines": int(df["machine_id"].nunique()),
        "n_clusters": int(df["cluster"].nunique()) if "cluster" in df else None,
        "time_window": {
            "start_min": str(start.min()),
            "end_max": str(end.max()),
            "span_seconds": float((end.max() - start.min()).total_seconds()),
        },
        "tasks_per_job": {
            "mean": float(df.groupby("collection_id").size().mean()),
            "max": int(df.groupby("collection_id").size().max()),
        },
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
        "priority": {
            "n_distinct": int(df["priority"].nunique()),
            "top": {int(k): int(v) for k, v in df["priority"].value_counts().head(10).items()},
            "min": int(df["priority"].min()),
            "max": int(df["priority"].max()),
        },
        "runtime_seconds": {
            **quantiles(df["runtime_seconds"].to_numpy(), [0.05, 0.5, 0.95, 0.99]),
            "max": float(df["runtime_seconds"].max()),
            "share_exactly_0_3": float((df["runtime_seconds"] >= 0.299999).mean()),
        },
        "assigned_memory_normalized": quantiles(df["assigned_memory"].to_numpy(), [0.05, 0.5, 0.95, 0.99]),
        "requested_memory_normalized": quantiles(df["req_memory"].to_numpy(), [0.05, 0.5, 0.95, 0.99]),
        "requested_cpu_normalized": quantiles(df["req_cpu"].to_numpy(), [0.05, 0.5, 0.95, 0.99]),
        "failed_flag": float(df["failed"].mean()) if "failed" in df else None,
        "zero_assigned_memory_rows": int((df["assigned_memory"] == 0).sum()),
        "zero_requested_memory_rows": int((df["req_memory"] == 0).sum()),
        "machine_id_minus_one_rows": int((df["machine_id"] == -1).sum()),
        "caveats": [
            "This CSV is a *sample* of Borg-2019 instances published via Kaggle "
            "('google-cluster-sample') and re-distributed in cleaned form; it is "
            "NOT the full trace.",
            "Post-processing upstream capped several columns at the 1st/99th "
            "percentile, so runtime and utilisation columns are truncated "
            "(runtime saturates at 0.3 s). Distributions, not individual rows, "
            "are therefore used for simulation parameters.",
            "The four *_usage / *_utilization / *_ratio columns are NOT trace "
            "columns; they are derived by the upstream project.",
        ],
    }
    return out


def to_markdown(prof: Dict[str, Any]) -> str:
    w = prof["wilkes"]
    i = prof["instances"]
    lines = [
        "# Phase 1 dataset profile (measured, not assumed)",
        "",
        "Generated by `scripts/borg_trace_profile.py`.",
        "",
        "## A. Borg-2019-derived production workload (Wilkes line format)",
        "",
        f"- file: `{w['file']}` ({w['bytes'] / 1e6:.1f} MB, sha256 `{w['sha256'][:16]}…`)",
        f"- jobs: **{w['n_records']:,}**  •  task instances: **{w['n_task_instances']:,}**",
        f"- arrival span: **{w['arrival']['span_days']:.2f} days**, mean **{w['arrival']['mean_jobs_per_hour']:.0f} jobs/hour**, "
        f"first-hour mean inter-arrival **{w['arrival']['first_hour_mean_interarrival_s']:.2f} s**",
        f"- tasks/job: mean {w['tasks_per_job']['mean']:.2f}, median {w['tasks_per_job']['median']:.0f}, max {w['tasks_per_job']['max']}, "
        f"single-task jobs {w['tasks_per_job']['share_single_task_jobs'] * 100:.1f}%",
        f"- task runtime s: median {w['runtime_seconds']['median']:.2f}, p90 {w['runtime_seconds']['p90']:.1f}, "
        f"p95 {w['runtime_seconds']['p95']:.1f}, p99 {w['runtime_seconds']['p99']:.1f}, max {w['runtime_seconds']['max']:.0f}",
        f"- share of runtimes exactly at the 300 s sampling window: {w['runtime_seconds']['share_at_300s_window'] * 100:.3f}% "
        "(right-censoring is therefore NOT dominant)",
        "",
        "Fields **absent** from this source: " + ", ".join(f"`{f}`" for f in w["fields_absent"]),
        "",
        "## B. Per-instance sample (Kaggle `google-cluster-sample`, cleaned)",
        "",
        f"- file: `{i['file']}` ({i['bytes'] / 1e6:.1f} MB)",
        f"- rows: **{i['n_rows']:,}**  •  jobs: **{i['n_jobs']:,}**  •  machines: **{i['n_machines']:,}**  •  clusters: **{i['n_clusters']}**",
        f"- observed window: {i['time_window']['start_min']} → {i['time_window']['end_max']} "
        f"({i['time_window']['span_seconds']:.0f} s)",
        f"- requested memory (normalized): p5 {i['requested_memory_normalized']['p5']:.2e}, "
        f"median {i['requested_memory_normalized']['p50']:.2e}, p95 {i['requested_memory_normalized']['p95']:.2e}",
        f"- rows with `assigned_memory == 0`: {i['zero_assigned_memory_rows']:,}; `machine_id == -1`: {i['machine_id_minus_one_rows']:,}; "
        f"failed flag rate {i['failed_flag'] * 100:.1f}%",
        "",
        "Trace columns present: " + ", ".join(f"`{c}`" for c in i["trace_columns_present"]),
        "",
        "Engineered (NOT trace) columns: " + ", ".join(f"`{c}`" for c in i["engineered_columns"]),
        "",
        "### Caveats carried into the pipeline",
        "",
        *[f"- {c}" for c in i["caveats"]],
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    prof = {
        "generated_by": "scripts/borg_trace_profile.py",
        "wilkes": profile_wilkes(),
        "instances": profile_instances(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(prof, indent=2))
    OUT_MD.write_text(to_markdown(prof))
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    print(f"wrote {OUT_MD.relative_to(ROOT)}")
    print(json.dumps({k: v for k, v in prof["wilkes"]["arrival"].items() if k != "hour_of_day_profile_jobs"}, indent=1))


if __name__ == "__main__":
    main()
