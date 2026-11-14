"""Canonical episode metrics.

This module is intentionally downstream of the simulator: reported values must come
from measured task records and engine aggregates, never from the scheduler surrogate.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import nan
from typing import Any, Mapping

import numpy as np

from src.simulation.simulation_engine import EpisodeResult, aggregate_utilisation


@dataclass(frozen=True)
class Metric:
    value: float
    unit: str
    label: str
    direction: str
    n: int

    def as_dict(self) -> dict[str, Any]:
        return {"value": self.value, "unit": self.unit, "label": self.label,
                "direction": self.direction, "n": self.n}


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else nan


def _metric(value: float, unit: str, label: str, direction: str, n: int) -> Metric:
    return Metric(float(value), unit, label, direction, int(n))


def compute_metrics(result: EpisodeResult, spec: Any = None) -> dict[str, Metric]:
    """Compute the frozen 19-metric evaluation contract for one episode.

    ``spec`` is accepted for compatibility with experiment runners and may provide
    workload metadata; metric values themselves are derived only from ``result``.
    Empty populations produce NaN rather than an artificial zero or infinity.
    """
    records = list(result.task_records)
    submitted = len(records)
    completed = [r for r in records if r.status == "completed"]
    finished = [r for r in records if r.status in {"completed", "deadline_missed"}]
    decisions = list(result.decisions)
    util = aggregate_utilisation(result)
    response = [r.response_s for r in finished]
    execution = [r.exec_s for r in finished]
    wait = [r.wait_s for r in finished]
    network = [r.network_s for r in finished]
    makespan = max((r.completion_time for r in finished), default=nan)
    throughput = len(finished) / makespan if finished and makespan > 0 else nan
    miss_rate = (sum(not r.deadline_met for r in finished) / len(finished)
                 if finished else nan)
    avg_evals = _mean([float(d.evaluations) for d in decisions])
    convergence = [float(v) for d in decisions for v in d.trace.get("best_fitness", [])]
    values = {
        "mean_response_time": (_mean(response), "s", "Mean response time", "minimise"),
        "mean_execution_time": (_mean(execution), "s", "Mean execution time", "minimise"),
        "mean_wait_time": (_mean(wait), "s", "Mean queue/wait time", "minimise"),
        "mean_network_delay": (_mean(network), "s", "Mean network delay", "minimise"),
        "makespan": (makespan, "s", "Makespan", "minimise"),
        "total_cost": (result.total_cost(), "CU", "Total cost", "minimise"),
        "average_cost": (_mean([r.cost for r in finished]), "CU/task", "Average cost", "minimise"),
        "total_energy": (result.energy_kwh(), "kWh", "Total energy", "minimise"),
        "mean_cpu_utilization": (util["mean_cpu_utilization"], "ratio", "Mean CPU utilisation", "maximise"),
        "max_cpu_utilization": (util["max_cpu_utilization"], "ratio", "Mean peak CPU utilisation", "minimise"),
        "mean_memory_utilization": (util["mean_memory_utilization"], "ratio", "Mean memory utilisation", "maximise"),
        "load_imbalance": (util["load_imbalance"], "ratio", "Load imbalance", "minimise"),
        "deadline_violation_rate": (miss_rate, "ratio", "Deadline violation rate", "minimise"),
        "satisfaction_rate": (1.0 - miss_rate if finished else nan, "ratio", "Deadline satisfaction rate", "maximise"),
        "throughput": (throughput, "tasks/s", "Throughput", "maximise"),
        "success_rate": (len(completed) / submitted if submitted else nan, "ratio", "Success rate", "maximise"),
        "scheduling_overhead": (result.wall_clock_s, "s", "Episode wall-clock overhead", "minimise"),
        "overloaded_resource_time": (util["overloaded_resource_s"], "resource-s", "Overloaded resource time", "minimise"),
        "convergence_best_fitness": (_mean(convergence), "objective", "Mean convergence best fitness", "minimise"),
    }
    # The protocol's 19th metric is objective value; use the mean decision value.
    values["objective_value"] = (_mean([float(d.objective_value) for d in decisions]),
                                  "objective", "Mean objective value", "minimise")
    return {name: _metric(value, unit, label, direction, len(finished) if name not in
                           {"scheduling_overhead", "overloaded_resource_time"} else submitted)
            for name, (value, unit, label, direction) in values.items()}
