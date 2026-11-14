"""Simulation runner — cached bridge between the Streamlit UI and src/ backend.

All functions return plain dicts/lists (JSON-serialisable) so that
st.cache_data can hash and store them without issues with SimPy objects.
"""
from __future__ import annotations

import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st
from typing import Any, Dict, List, Optional, Tuple


# ── Config ────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def get_config():
    from src.config import load_config
    return load_config()


@st.cache_resource(show_spinner=False)
def get_resources():
    from src.infrastructure.resource_manager import build_resources
    cfg = get_config()
    rm = build_resources(cfg.resources, "cloud_dominant_8c_2e")
    return rm.summary()


# ── Serialisation helpers ─────────────────────────────────────────────────────

def _task_to_dict(task) -> Dict[str, Any]:
    return {
        "task_id": task.task_id,
        "job_id": task.job_id,
        "arrival_time": task.arrival_time,
        "mi": task.mi,
        "memory_mb": task.memory_mb,
        "input_mb": task.input_mb,
        "output_mb": task.output_mb,
        "deadline": task.deadline,
        "priority": task.priority,
        "category": task.category.value,
        "source_dataset": task.source_dataset,
        "source_record_id": task.source_record_id,
        "network_sensitivity": task.network_sensitivity,
        "cost_sensitivity": task.cost_sensitivity,
        "deadline_interval": task.deadline - task.arrival_time,
    }


def _record_to_dict(r, task_map: Dict[str, Any] = None) -> Dict[str, Any]:
    d = {
        "task_id": r.task_id,
        "job_id": r.job_id,
        "arrival_time": r.arrival_time,
        "resource_id": r.resource_id,
        "priority": r.priority,
        "category": r.category,
        "mi": r.mi,
        "memory_mb": r.memory_mb,
        "deadline": r.deadline,
        "dispatch_time": r.dispatch_time,
        "start_time": r.start_time,
        "completion_time": r.completion_time,
        "wait_s": r.wait_s,
        "network_s": r.network_s,
        "exec_s": r.exec_s,
        "response_s": r.response_s,
        "cost": r.cost,
        "energy_j": r.energy_j,
        "deadline_met": r.deadline_met,
        "status": r.status,
        "requeues": r.requeues,
        "predicted_response_s": r.predicted_response_s,
        "note": r.note,
        "utilisation_at_dispatch": r.utilisation_at_dispatch,
    }
    if task_map and r.task_id in task_map:
        t = task_map[r.task_id]
        d["input_mb"] = t["input_mb"]
        d["output_mb"] = t["output_mb"]
        d["source_dataset"] = t["source_dataset"]
        d["source_record_id"] = t["source_record_id"]
        d["network_sensitivity"] = t["network_sensitivity"]
        d["cost_sensitivity"] = t["cost_sensitivity"]
    return d


def _util_to_dict(s) -> Dict[str, Any]:
    return {
        "time": s.time,
        "resource_id": s.resource_id,
        "cpu_utilization": s.cpu_utilization,
        "memory_utilization": s.memory_utilization,
        "queue_length": s.queue_length,
        "in_service": s.in_service,
    }


def _decision_to_dict(d) -> Dict[str, Any]:
    return {
        "time": d.time,
        "n_tasks": d.n_tasks,
        "algorithm": d.algorithm,
        "overhead_ms": d.overhead_ms,
        "evaluations": d.evaluations,
        "objective_value": d.objective_value,
        "explanation": d.explanation,
        "context": dict(d.context),
    }


def _episode_to_payload(result, tasks_list) -> Dict[str, Any]:
    """Convert EpisodeResult + task list → fully serialisable dict."""
    from src.simulation.simulation_engine import aggregate_utilisation
    task_map = {t["task_id"]: t for t in tasks_list}
    records = [_record_to_dict(r, task_map) for r in result.task_records]
    util = [_util_to_dict(s) for s in result.utilisation]
    decisions = [_decision_to_dict(d) for d in result.decisions]
    agg_util = aggregate_utilisation(result)

    completed = [r for r in records if r["status"] == "completed"]
    finished = [r for r in records if r["status"] in ("completed", "deadline_missed")]
    failed = [r for r in records if r["status"].startswith("failed")]

    response_times = [r["response_s"] for r in finished if r["response_s"] > 0]
    costs = [r["cost"] for r in finished]
    energies = [r["energy_j"] for r in finished]
    deadline_mets = [r["deadline_met"] for r in finished]

    makespan = max((r["completion_time"] for r in finished), default=0)
    throughput = len(finished) / makespan if makespan > 0 else 0

    return {
        "algorithm": result.algorithm,
        "wall_clock_s": result.wall_clock_s,
        "simulated_seconds": result.simulated_seconds,
        "tasks": records,
        "utilisation": util,
        "decisions": decisions,
        "resource_summary": result.resource_summary,
        "stats": {
            "n_submitted": len(records),
            "n_completed": len(completed),
            "n_finished": len(finished),
            "n_failed": len(failed),
            "avg_response_s": float(np.mean(response_times)) if response_times else 0,
            "std_response_s": float(np.std(response_times)) if response_times else 0,
            "avg_cost": float(np.mean(costs)) if costs else 0,
            "total_cost": float(sum(costs)),
            "total_energy_j": float(sum(energies)),
            "total_energy_kwh": result.energy_kwh(),
            "deadline_satisfaction": float(np.mean(deadline_mets)) if deadline_mets else 0,
            "deadline_violation_rate": 1.0 - (float(np.mean(deadline_mets)) if deadline_mets else 0),
            "makespan": makespan,
            "throughput": throughput,
            "mean_cpu_utilization": agg_util["mean_cpu_utilization"],
            "max_cpu_utilization": agg_util["max_cpu_utilization"],
            "load_imbalance": agg_util["load_imbalance"],
            "mean_memory_utilization": agg_util["mean_memory_utilization"],
        },
    }


# ── Simulation runners ────────────────────────────────────────────────────────

SCENARIO_MAP = {
    "Light": "light",
    "Heavy": "heavy",
    "Spike": "spike",
    "Deadline-Critical": "deadline",
}

ALG_MAP = {
    "FCFS": "fcfs",
    "Round Robin": "round_robin",
    "Min-Min": "min_min",
    "Least Loaded": "least_loaded",
    "QDAAM": "qdaam",
}


@st.cache_data(show_spinner="Generating workload from Borg 2019 traces…")
def generate_tasks_cached(scenario_key: str, n_tasks: int, seed: int) -> List[Dict]:
    from src.data.workload_generator import generate_workload, WorkloadSpec
    cfg = get_config()
    spec = WorkloadSpec(size=n_tasks, scenario=scenario_key, seed=seed)
    tasks, _ = generate_workload(cfg, spec, write=False)
    return [_task_to_dict(t) for t in tasks]


@st.cache_data(show_spinner="Running simulation…")
def run_simulation_cached(
    scenario_key: str, n_tasks: int, algorithm_key: str, seed: int
) -> Dict[str, Any]:
    from src.data.workload_generator import generate_workload, WorkloadSpec
    from src.scheduler_factory import build_scheduler
    from src.simulation.simulation_engine import run_episode, EpisodeConfig

    cfg = get_config()
    spec = WorkloadSpec(size=n_tasks, scenario=scenario_key, seed=seed)
    tasks, _ = generate_workload(cfg, spec, write=False)
    task_dicts = [_task_to_dict(t) for t in tasks]

    ep_cfg = EpisodeConfig(
        horizon_seconds=7200,
        window_seconds=1.0,
        utilisation_sampling_interval_s=30,
        max_events=500_000,
    )
    result = run_episode(
        tasks,
        lambda: build_scheduler(algorithm_key, cfg, seed=seed),
        config=cfg,
        episode_config=ep_cfg,
        seed=seed,
    )
    payload = _episode_to_payload(result, task_dicts)
    payload["tasks_input"] = task_dicts
    return payload


@st.cache_data(show_spinner="Running algorithm comparison (this may take a minute)…")
def run_comparison_cached(
    scenario_key: str, n_tasks: int, algorithms_tuple: Tuple[str, ...], seed: int
) -> Dict[str, Any]:
    from src.data.workload_generator import generate_workload, WorkloadSpec
    from src.scheduler_factory import build_scheduler
    from src.simulation.simulation_engine import run_episode, EpisodeConfig

    cfg = get_config()
    spec = WorkloadSpec(size=n_tasks, scenario=scenario_key, seed=seed)
    tasks, _ = generate_workload(cfg, spec, write=False)
    task_dicts = [_task_to_dict(t) for t in tasks]

    ep_cfg = EpisodeConfig(
        horizon_seconds=7200,
        window_seconds=1.0,
        utilisation_sampling_interval_s=30,
        max_events=500_000,
    )

    results = {}
    for alg_display in algorithms_tuple:
        alg_key = ALG_MAP.get(alg_display, alg_display.lower())
        try:
            result = run_episode(
                tasks,
                lambda k=alg_key: build_scheduler(k, cfg, seed=seed),
                config=cfg,
                episode_config=ep_cfg,
                seed=seed,
            )
            payload = _episode_to_payload(result, task_dicts)
            payload["tasks_input"] = task_dicts
            results[alg_display] = payload
        except Exception as exc:
            results[alg_display] = {"error": str(exc), "algorithm": alg_display, "stats": {}}

    return results


# ── Dataset helpers ───────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_borg_sample(n: int = 200) -> pd.DataFrame:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "raw", "borg2019_instance_sample_kaggle_prepared.csv")
    return pd.read_csv(path, nrows=n)


@st.cache_data(show_spinner=False)
def borg_stats() -> Dict[str, Any]:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "data", "raw", "borg2019_instance_sample_kaggle_prepared.csv")
    df = pd.read_csv(path)
    return {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "n_failed": int(df["failed"].sum()),
        "priority_counts": df["priority"].value_counts().head(10).to_dict(),
        "runtime_mean": float(df["runtime_seconds"].mean()),
        "runtime_median": float(df["runtime_seconds"].median()),
        "memory_mean": float(df["req_memory"].mean()),
    }
