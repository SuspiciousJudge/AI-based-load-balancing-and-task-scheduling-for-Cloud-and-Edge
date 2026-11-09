"""Predictive estimators shared by the simulator and every scheduler.

A scheduler may not inspect the future, so it evaluates candidate assignments with the
same closed-form estimators (``docs/mathematical_model.md`` §3–8). Keeping them in one
module guarantees that QDAAM and the baselines optimise exactly the same surrogate, and
that the surrogate is a documented approximation of the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional

from src.infrastructure.cost_model import CostModel
from src.infrastructure.energy_model import PowerModel
from src.infrastructure.network_model import NetworkSpec, network_time
from src.models.task import Resource, Task


@dataclass(frozen=True)
class EstimatorConfig:
    """Knobs that change the prediction but not the model."""

    #: Fraction of the node's MIPS a task receives when it shares a core pool.
    concurrency_floor: float = 0.0
    #: Whether to include the network term in the predicted response time.
    include_network: bool = True
    #: Minimum predicted execution time to avoid division by zero.
    min_exec_s: float = 1e-6


def effective_mips(resource: Resource, concurrent_tasks: int) -> float:
    """Effective per-task capacity (MI/s) with fair core sharing.

    A task that gets a whole core receives ``MIPS_j / C_j``. When more tasks than cores
    are admitted (which the repair operator normally prevents), the share degrades as
    ``MIPS_j / n`` so the simulator can never exceed physical capacity, mirroring
    ``docs/mathematical_model.md`` §3.
    """
    cores = max(1, resource.cpu_cores)
    concurrent = max(1, int(concurrent_tasks))
    if concurrent <= cores:
        return resource.cpu_capacity_mips / cores
    return resource.cpu_capacity_mips / concurrent


def execution_time(mi: float, resource: Resource, concurrent_tasks: int = 1) -> float:
    """Predicted execution time (s) of ``mi`` on ``resource``."""
    mips = effective_mips(resource, concurrent_tasks)
    if mips <= 0:
        return float("inf")
    return max(1e-6, float(mi) / mips)


def network_time_for(
    task: Task, resource: Resource, spec: NetworkSpec
) -> Dict[str, float]:
    """Network components for a task/resource pair."""
    return network_time(
        input_mb=task.input_mb,
        output_mb=task.output_mb,
        node_bandwidth_mbps=resource.bandwidth_mbps,
        resource_type=resource.resource_type.value,
        spec=spec,
    )


def predict_task_on_resource(
    task: Task,
    resource: Resource,
    *,
    wait_seconds: float,
    concurrent_tasks: int,
    network: NetworkSpec,
    config: EstimatorConfig = EstimatorConfig(),
) -> Dict[str, float]:
    """Predict wait/exec/network/response/cost/energy for one task-resource pair."""
    exec_s = execution_time(task.mi, resource, concurrent_tasks)
    net = network_time_for(task, resource, network) if config.include_network else {
        "upload_s": 0.0, "download_s": 0.0, "propagation_s": 0.0, "total_s": 0.0
    }
    wait_s = max(0.0, float(wait_seconds))
    response = wait_s + net["total_s"] + exec_s
    cost = CostModel(resource.processing_cost_per_second).cost_of(exec_s)
    utilisation = resource.cpu_utilization
    energy = PowerModel(resource.idle_power_watts, resource.maximum_power_watts).power_at(
        utilisation
    ) * exec_s
    return {
        "wait_s": wait_s,
        "exec_s": exec_s,
        "network_s": net["total_s"],
        "response_s": response,
        "cost": cost,
        "energy_j": energy,
        "effective_mips": effective_mips(resource, concurrent_tasks),
    }


def utilisation_stats(resources: Iterable[Resource]) -> Dict[str, float]:
    """Mean/p95/max CPU utilisation and load-imbalance index (§9)."""
    values: List[float] = [r.cpu_utilization for r in resources if r.is_available]
    if not values:
        return {
            "mean_cpu": 0.0, "max_cpu": 0.0, "std_cpu": 0.0, "load_imbalance": 0.0,
            "mean_memory": 0.0, "max_memory": 0.0, "overloaded": 0.0,
        }
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / n
    ordered = sorted(values)
    p95 = ordered[min(n - 1, int(round(0.95 * (n - 1))))]
    mem = [r.memory_utilization for r in resources if r.is_available]
    return {
        "mean_cpu": mean,
        "max_cpu": max(values),
        "p95_cpu": p95,
        "std_cpu": variance ** 0.5,
        "load_imbalance": variance ** 0.5,
        "mean_memory": sum(mem) / len(mem) if mem else 0.0,
        "max_memory": max(mem) if mem else 0.0,
        "overloaded": float(sum(1 for v in values if v > 0.9)),
    }
