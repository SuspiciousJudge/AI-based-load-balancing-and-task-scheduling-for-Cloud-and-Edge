"""FastAPI backend for the QDAAM Cloud-Edge Scheduler Dashboard."""
from __future__ import annotations

import sys
import os
import math
import hashlib
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="QDAAM Dashboard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ── in-memory simulation cache ────────────────────────────────────────────────
_sim_cache: Dict[str, Any] = {}
_cmp_cache: Dict[str, Any] = {}
_task_cache: Dict[str, Any] = {}

# ── config (singleton) ────────────────────────────────────────────────────────
_config = None

def get_config():
    global _config
    if _config is None:
        from src.config import load_config
        _config = load_config()
    return _config


# ── serialisers ───────────────────────────────────────────────────────────────

def _safe(v):
    """Return JSON-safe value, replacing NaN/inf with None."""
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def serialize_task(t) -> Dict[str, Any]:
    return {
        "task_id": t.task_id,
        "job_id": t.job_id,
        "arrival_time": _safe(t.arrival_time),
        "mi": _safe(t.mi),
        "memory_mb": _safe(t.memory_mb),
        "input_mb": _safe(t.input_mb),
        "output_mb": _safe(t.output_mb),
        "deadline": _safe(t.deadline),
        "priority": t.priority,
        "category": t.category.value,
        "source_dataset": t.source_dataset,
        "source_record_id": t.source_record_id,
        "network_sensitivity": _safe(t.network_sensitivity),
        "cost_sensitivity": _safe(t.cost_sensitivity),
        "deadline_interval": _safe(t.deadline - t.arrival_time),
    }


def serialize_record(r) -> Dict[str, Any]:
    fields = [
        "task_id", "job_id", "resource_id", "arrival_time", "mi", "memory_mb",
        "deadline", "priority", "category", "dispatch_time", "scheduling_time",
        "start_time", "completion_time", "wait_s", "network_s", "exec_s",
        "response_s", "cost", "energy_j", "deadline_met", "status", "requeues",
        "predicted_response_s", "predicted_wait_s", "utilisation_at_dispatch", "note",
    ]
    d = {}
    for f in fields:
        v = getattr(r, f, None)
        d[f] = _safe(v)
    return d


def compute_stats(records: List[Dict]) -> Dict[str, Any]:
    finished = [r for r in records if r.get("status") in ("completed", "deadline_missed")]
    failed   = [r for r in records if str(r.get("status", "")).startswith("failed")]
    completed = [r for r in records if r.get("status") == "completed"]
    rts   = [r["response_s"] for r in finished if r.get("response_s")]
    costs = [r["cost"]       for r in finished if r.get("cost") is not None]
    energ = [r["energy_j"]   for r in finished if r.get("energy_j") is not None]
    waits = [r["wait_s"]     for r in finished if r.get("wait_s") is not None]
    nets  = [r["network_s"]  for r in finished if r.get("network_s") is not None]
    execs = [r["exec_s"]     for r in finished if r.get("exec_s") is not None]
    dl_met = [bool(r.get("deadline_met", False)) for r in finished]
    makespan = max((r.get("completion_time") or 0 for r in finished), default=0)
    return {
        "n_total":      len(records),
        "n_completed":  len(completed),
        "n_finished":   len(finished),
        "n_failed":     len(failed),
        "avg_response_s":  float(np.mean(rts))  if rts  else 0.0,
        "p50_response_s":  float(np.percentile(rts, 50)) if rts else 0.0,
        "p95_response_s":  float(np.percentile(rts, 95)) if rts else 0.0,
        "avg_wait_s":      float(np.mean(waits)) if waits else 0.0,
        "avg_network_s":   float(np.mean(nets))  if nets  else 0.0,
        "avg_exec_s":      float(np.mean(execs)) if execs else 0.0,
        "deadline_satisfaction": float(np.mean(dl_met)) if dl_met else 0.0,
        "deadline_violation_rate": 1.0 - (float(np.mean(dl_met)) if dl_met else 0.0),
        "avg_cost":        float(np.mean(costs)) if costs else 0.0,
        "total_cost":      float(sum(costs)),
        "total_energy_j":  float(sum(energ)),
        "total_energy_wh": float(sum(energ)) / 3600.0,
        "makespan":        makespan,
        "throughput":      len(finished) / max(makespan, 1.0),
    }


def _run_ep(tasks, alg_key: str, seed: int):
    from src.scheduler_factory import build_scheduler
    from src.simulation.simulation_engine import run_episode, EpisodeConfig, aggregate_utilisation
    cfg = get_config()
    ep_cfg = EpisodeConfig(
        horizon_seconds=7200,
        window_seconds=1.0,
        utilisation_sampling_interval_s=30,
        max_events=500_000,
    )
    result = run_episode(
        tasks,
        lambda k=alg_key: build_scheduler(k, cfg, seed=seed),
        config=cfg,
        episode_config=ep_cfg,
        seed=seed,
    )
    agg = aggregate_utilisation(result)
    records = [serialize_record(r) for r in result.task_records]
    util = [
        {
            "time": s.time,
            "resource_id": s.resource_id,
            "cpu_utilization": s.cpu_utilization,
            "memory_utilization": s.memory_utilization,
            "queue_length": s.queue_length,
            "in_service": s.in_service,
        }
        for s in result.utilisation
    ]
    decisions = [
        {
            "time": d.time,
            "n_tasks": d.n_tasks,
            "algorithm": d.algorithm,
            "overhead_ms": d.overhead_ms,
            "evaluations": d.evaluations,
            "objective_value": d.objective_value,
            "explanation": d.explanation,
            "context": dict(d.context),
        }
        for d in result.decisions
    ]
    stats = compute_stats(records)
    stats.update({
        "mean_cpu_utilization": agg.get("mean_cpu_utilization", 0.0),
        "max_cpu_utilization":  agg.get("max_cpu_utilization",  0.0),
        "load_imbalance":       agg.get("load_imbalance",       0.0),
        "mean_memory_utilization": agg.get("mean_memory_utilization", 0.0),
        "wall_clock_s": result.wall_clock_s,
        "simulated_seconds": result.simulated_seconds,
    })
    return {
        "algorithm": result.algorithm,
        "stats": stats,
        "tasks": records,
        "utilisation": util,
        "decisions": decisions,
        "resource_summary": result.resource_summary,
    }


# ── routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/resources")
def get_resources():
    from src.infrastructure.resource_manager import build_resources
    cfg = get_config()
    rm = build_resources(cfg.resources, "cloud_dominant_8c_2e")
    out = []
    for r in rm.resources:
        out.append({
            "id": r.resource_id,
            "type": r.resource_type.value,
            "tier_name": r.tier_name,
            "mips": r.cpu_capacity_mips,
            "cores": r.cpu_cores,
            "memory_mb": r.memory_capacity_mb,
            "bandwidth_mbps": r.bandwidth_mbps,
            "latency_ms": r.network_latency_ms,
            "cost_per_s": r.processing_cost_per_second,
            "idle_w": r.idle_power_watts,
            "max_w": r.maximum_power_watts,
            "queue_capacity": r.queue_capacity_tasks,
        })
    return out


@app.get("/api/dataset/sample")
def dataset_sample(n: int = Query(default=20, ge=1, le=200)):
    csv_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "raw", "borg2019_instance_sample_kaggle_prepared.csv"
    )
    if not os.path.exists(csv_path):
        raise HTTPException(404, "Dataset CSV not found")
    df = pd.read_csv(csv_path, nrows=n)
    # Replace NaN with None for JSON serialisation
    df = df.where(pd.notna(df), None)
    return {
        "columns": list(df.columns),
        "rows": df.to_dict(orient="records"),
        "n": len(df),
    }


@app.get("/api/dataset/stats")
def dataset_stats():
    csv_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "raw", "borg2019_instance_sample_kaggle_prepared.csv"
    )
    if not os.path.exists(csv_path):
        raise HTTPException(404, "Dataset CSV not found")
    df = pd.read_csv(csv_path)
    priority_counts = df["priority"].value_counts().head(10).to_dict()
    priority_counts = {str(k): int(v) for k, v in priority_counts.items()}
    runtime_hist, runtime_edges = np.histogram(
        df["runtime_seconds"].dropna(), bins=20
    )
    mem_hist, mem_edges = np.histogram(
        df["req_memory"].dropna(), bins=20
    )
    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "columns": list(df.columns),
        "source": "Google Borg Cluster 2019 (Kaggle sample)",
        "failed_count": int(df["failed"].sum()),
        "priority_distribution": priority_counts,
        "runtime_histogram": {
            "counts": runtime_hist.tolist(),
            "edges": [round(float(e), 4) for e in runtime_edges],
        },
        "memory_histogram": {
            "counts": mem_hist.tolist(),
            "edges": [round(float(e), 6) for e in mem_edges],
        },
    }


class SimRequest(BaseModel):
    scenario: str = "heavy"
    n_tasks: int = 50
    algorithm: str = "qdaam"
    seed: int = 42


@app.post("/api/simulate")
def simulate(req: SimRequest):
    cache_key = f"{req.scenario}:{req.n_tasks}:{req.algorithm}:{req.seed}"
    if cache_key in _sim_cache:
        return _sim_cache[cache_key]

    from src.data.workload_generator import generate_workload, WorkloadSpec
    cfg = get_config()
    spec = WorkloadSpec(size=req.n_tasks, scenario=req.scenario, seed=req.seed)
    tasks, manifest = generate_workload(cfg, spec, write=False)
    task_dicts = [serialize_task(t) for t in tasks]

    payload = _run_ep(tasks, req.algorithm, req.seed)
    payload["tasks_input"] = task_dicts
    payload["manifest"] = {
        "source": manifest.get("source", "unknown"),
        "scenario": manifest.get("scenario", req.scenario),
        "arrival_span_s": manifest.get("offered_load", {}).get("arrival_span_s", 0),
        "total_mi": manifest.get("offered_load", {}).get("total_mi", 0),
    }

    _sim_cache[cache_key] = payload
    return payload


class CompareRequest(BaseModel):
    scenario: str = "heavy"
    n_tasks: int = 50
    algorithms: List[str] = ["fcfs", "round_robin", "least_loaded", "qdaam"]
    seed: int = 42


@app.post("/api/compare")
def compare(req: CompareRequest):
    alg_tuple = tuple(sorted(req.algorithms))
    cache_key = f"{req.scenario}:{req.n_tasks}:{alg_tuple}:{req.seed}"
    if cache_key in _cmp_cache:
        return _cmp_cache[cache_key]

    from src.data.workload_generator import generate_workload, WorkloadSpec
    cfg = get_config()
    spec = WorkloadSpec(size=req.n_tasks, scenario=req.scenario, seed=req.seed)
    tasks, _ = generate_workload(cfg, spec, write=False)

    results = {}
    for alg in req.algorithms:
        try:
            results[alg] = _run_ep(tasks, alg, req.seed)
        except Exception as e:
            results[alg] = {"algorithm": alg, "error": str(e), "stats": {}}

    out = {"algorithms": req.algorithms, "results": results}
    _cmp_cache[cache_key] = out
    return out


@app.get("/api/node-performance")
def node_performance(
    scenario: str = Query(default="heavy"),
    n_tasks: int = Query(default=50, ge=5, le=500),
    algorithm: str = Query(default="qdaam"),
    seed: int = Query(default=42),
):
    """Per-node detailed stats derived from a simulation result."""
    cache_key = f"{scenario}:{n_tasks}:{algorithm}:{seed}"
    if cache_key not in _sim_cache:
        # trigger the simulation
        from fastapi.testclient import TestClient  # not ideal but works for warm-up
        pass  # fall through — caller should /simulate first

    payload = _sim_cache.get(cache_key)
    if not payload:
        raise HTTPException(400, "Run /api/simulate with the same parameters first.")

    tasks   = payload.get("tasks", [])
    util    = payload.get("utilisation", [])

    # ── per-node aggregation ──────────────────────────────────────────────────
    from collections import defaultdict
    node_tasks: dict = defaultdict(list)
    for t in tasks:
        rid = t.get("resource_id") or "unassigned"
        node_tasks[rid].append(t)

    # utilisation timeline per node
    util_by_node: dict = defaultdict(list)
    for u in util:
        util_by_node[u["resource_id"]].append({"time": u["time"], "cpu": u["cpu_utilization"],
                                               "mem": u["memory_utilization"], "queue": u["queue_length"]})

    nodes_out = []
    for rid, t_list in node_tasks.items():
        finished  = [t for t in t_list if t.get("status") in ("completed","deadline_missed")]
        completed = [t for t in t_list if t.get("status") == "completed"]
        missed    = [t for t in t_list if t.get("status") == "deadline_missed"]
        failed    = [t for t in t_list if str(t.get("status","")).startswith("failed")]

        rts       = [t["response_s"] for t in finished if t.get("response_s")]
        waits     = [t["wait_s"]     for t in finished if t.get("wait_s") is not None]
        execs     = [t["exec_s"]     for t in finished if t.get("exec_s") is not None]
        energies  = [t["energy_j"]   for t in finished if t.get("energy_j") is not None]
        costs     = [t["cost"]       for t in finished if t.get("cost") is not None]
        mis       = [t["mi"]         for t in t_list   if t.get("mi") is not None]

        # CPU utilisation stats from samples
        cpu_samples = [u["cpu"] for u in util_by_node.get(rid, [])]
        dl_met_list = [bool(t.get("deadline_met")) for t in finished]

        # category breakdown
        cat_counts: dict = defaultdict(int)
        for t in t_list:
            cat_counts[t.get("category","unknown")] += 1

        nodes_out.append({
            "resource_id": rid,
            "type": "cloud" if rid.startswith("cloud") else ("edge" if rid.startswith("edge") else "other"),
            "n_assigned":  len(t_list),
            "n_completed": len(completed),
            "n_missed":    len(missed),
            "n_failed":    len(failed),
            "total_mi":    float(sum(mis)),
            "avg_response_s":  float(np.mean(rts))  if rts  else 0.0,
            "p95_response_s":  float(np.percentile(rts,95)) if len(rts)>1 else (rts[0] if rts else 0.0),
            "avg_wait_s":      float(np.mean(waits)) if waits else 0.0,
            "avg_exec_s":      float(np.mean(execs)) if execs else 0.0,
            "total_energy_j":  float(sum(energies)),
            "total_energy_wh": float(sum(energies)) / 3600.0,
            "total_cost":      float(sum(costs)),
            "deadline_satisfaction": float(np.mean(dl_met_list)) if dl_met_list else 0.0,
            "avg_cpu_util":    float(np.mean(cpu_samples)) if cpu_samples else 0.0,
            "max_cpu_util":    float(np.max(cpu_samples))  if cpu_samples else 0.0,
            "util_timeline":   util_by_node.get(rid, []),
            "category_breakdown": dict(cat_counts),
            "tasks": t_list,
        })

    # sort: cloud first, then edge, by n_assigned desc
    nodes_out.sort(key=lambda n: (0 if n["type"]=="cloud" else 1, -n["n_assigned"]))

    # overall system stats
    all_finished = [t for t in tasks if t.get("status") in ("completed","deadline_missed")]
    all_rts = [t["response_s"] for t in all_finished if t.get("response_s")]

    return {
        "algorithm": payload.get("algorithm","?"),
        "nodes": nodes_out,
        "system": {
            "n_nodes_used":  len([n for n in nodes_out if n["n_assigned"] > 0]),
            "n_cloud":       len([n for n in nodes_out if n["type"]=="cloud"]),
            "n_edge":        len([n for n in nodes_out if n["type"]=="edge"]),
            "total_tasks":   len(tasks),
            "total_mi":      float(sum(t.get("mi",0) for t in tasks if t.get("mi"))),
            "avg_response_s": float(np.mean(all_rts)) if all_rts else 0.0,
            "load_imbalance": payload.get("stats",{}).get("load_imbalance",0.0),
        },
    }


@app.get("/api/tasks")
def get_tasks(
    scenario: str = Query(default="heavy"),
    n_tasks: int = Query(default=50, ge=5, le=500),
    seed: int = Query(default=42),
):
    cache_key = f"{scenario}:{n_tasks}:{seed}"
    if cache_key in _task_cache:
        return _task_cache[cache_key]
    from src.data.workload_generator import generate_workload, WorkloadSpec
    cfg = get_config()
    spec = WorkloadSpec(size=n_tasks, scenario=scenario, seed=seed)
    tasks, _ = generate_workload(cfg, spec, write=False)
    out = [serialize_task(t) for t in tasks]
    _task_cache[cache_key] = out
    return out
