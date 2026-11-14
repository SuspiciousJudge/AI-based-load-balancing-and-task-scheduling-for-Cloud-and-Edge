"""Fast surrogate evaluator shared by every scheduler.

A scheduler never runs the SimPy engine: it evaluates candidate assignments with the
closed-form model in ``docs/mathematical_model.md`` §3–9. This module is the single
implementation of that surrogate, so QDAAM, GA, PSO and the heuristics all optimise
exactly the same thing and remain comparable.

Model
-----
For an assignment ``x`` (one resource index per task in the window):

* each resource is a set of ``C_j`` lanes (cores), each with a free time;
* a task starts on the earliest-free lane, but only after its payload transfer;
* execution time is ``MI_i / per_core_mips_j`` (a task always gets a full core, because
  the repair operator never overbooks a resource);
* memory is reserved on dispatch and is a hard constraint;
* the load-imbalance surrogate uses predicted work seconds per resource rather than a
  time series, which is the only quantity available at decision time.

All arrays are shaped ``(n_candidates, ...)`` so a whole population is evaluated in one
call, which keeps the search budget meaningful on a small machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.infrastructure.network_model import NetworkSpec
from src.models.task import Resource, Task
from src.simulation.state import ResourceState, SystemState


@dataclass(frozen=True)
class ProblemTensors:
    """Immutable numeric description of one scheduling instance."""

    # tasks (N,)
    mi: np.ndarray
    memory_mb: np.ndarray
    deadline: np.ndarray
    dispatch_time: float
    priority: np.ndarray
    # resources (M,)
    resource_ids: List[str]
    per_core_mips: np.ndarray
    cores: np.ndarray
    capacity_mips: np.ndarray
    memory_capacity_mb: np.ndarray
    memory_allocated_mb: np.ndarray
    allocated_mips: np.ndarray
    available: np.ndarray
    queue_capacity_tasks: np.ndarray
    queue_length: np.ndarray
    work_ahead_mi: np.ndarray
    cost_rate: np.ndarray
    idle_watts: np.ndarray
    max_watts: np.ndarray
    resource_type: List[str]
    # per-task context features (N,) — documented category sensitivities
    network_sensitivity: np.ndarray
    cost_sensitivity: np.ndarray
    # precomputed task × resource matrices (N, M)
    exec_s: np.ndarray
    network_s: np.ndarray
    cost: np.ndarray
    energy_j: np.ndarray

    @property
    def n_tasks(self) -> int:
        return int(self.mi.shape[0])

    @property
    def n_resources(self) -> int:
        return int(self.per_core_mips.shape[0])

    @property
    def utilization(self) -> np.ndarray:
        """Current CPU utilisation per resource, in [0, 1]."""
        return np.clip(self.allocated_mips / np.maximum(1e-9, self.capacity_mips), 0.0, 1.0)

    @property
    def memory_utilization(self) -> np.ndarray:
        """Current memory utilisation per resource, in [0, 1]."""
        return np.clip(self.memory_allocated_mb / np.maximum(1e-9, self.memory_capacity_mb), 0.0, 1.0)


def _power_at(idle: np.ndarray, peak: np.ndarray, utilisation: np.ndarray) -> np.ndarray:
    u = np.clip(utilisation, 0.0, 1.0)
    return idle + (peak - idle) * u


def build_problem(
    tasks: Sequence[Task],
    state: SystemState,
    network: NetworkSpec,
    *,
    dispatch_time: Optional[float] = None,
) -> ProblemTensors:
    """Convert a task batch + system snapshot into numeric tensors."""
    if not tasks:
        raise ValueError("cannot build a problem without tasks")
    resource_states: List[ResourceState] = list(state.resources.values())
    if not resource_states:
        raise ValueError("the system state has no resources")

    n = len(tasks)
    m = len(resource_states)
    mi = np.array([t.mi for t in tasks], dtype=float)
    memory = np.array([t.memory_mb for t in tasks], dtype=float)
    deadline = np.array([t.deadline for t in tasks], dtype=float)
    priority = np.array([t.priority for t in tasks], dtype=float)
    network_sensitivity = np.array([t.network_sensitivity for t in tasks], dtype=float)
    cost_sensitivity = np.array([t.cost_sensitivity for t in tasks], dtype=float)
    input_mbits = np.array([t.input_mb * 8.0 for t in tasks], dtype=float)
    output_mbits = np.array([t.output_mb * 8.0 for t in tasks], dtype=float)

    per_core = np.array([r.per_core_mips for r in resource_states], dtype=float)
    cores = np.array([max(1, r.cpu_cores) for r in resource_states], dtype=float)
    capacity = np.array([r.cpu_capacity_mips for r in resource_states], dtype=float)
    mem_cap = np.array([r.memory_capacity_mb for r in resource_states], dtype=float)
    mem_alloc = np.array([r.allocated_memory_mb for r in resource_states], dtype=float)
    alloc_mips = np.array([r.allocated_mips for r in resource_states], dtype=float)
    available = np.array([bool(r.is_available) for r in resource_states])
    queue_cap = np.array([max(1, r.queue_capacity_tasks) for r in resource_states], dtype=float)
    queue_len = np.array([r.queue_length for r in resource_states], dtype=float)
    work_ahead = np.array([r.backlog_seconds * r.per_core_mips for r in resource_states], dtype=float)
    cost_rate = np.array([r.processing_cost_per_second for r in resource_states], dtype=float)
    idle = np.array([r.idle_power_watts for r in resource_states], dtype=float)
    peak = np.array([r.maximum_power_watts for r in resource_states], dtype=float)
    bandwidth = np.array([r.bandwidth_mbps for r in resource_states], dtype=float)
    latency = np.array([r.network_latency_ms / 1000.0 for r in resource_states], dtype=float)
    rtype = [r.resource_type for r in resource_states]

    up_bw = np.maximum(1e-9, np.minimum(network.client_uplink_mbps, bandwidth))
    down_bw = np.maximum(1e-9, np.minimum(network.client_downlink_mbps, bandwidth))
    entry_latency = np.where(
        np.array([t == "cloud" for t in rtype]), network.cloud_entry_latency_s,
        network.edge_entry_latency_s,
    )
    upload = input_mbits[:, None] / up_bw[None, :]
    download = output_mbits[:, None] / down_bw[None, :]
    propagation = 2.0 * entry_latency[None, :]
    network_s = upload + download + propagation
    exec_s = mi[:, None] / np.maximum(1e-9, per_core[None, :])
    cost = exec_s * cost_rate[None, :]
    # per-task energy share: the node draw at "one task per core" divided by the core count
    node_util = 1.0 / np.maximum(1.0, cores)
    energy = exec_s * _power_at(idle[None, :], peak[None, :], node_util[None, :]) / np.maximum(
        1.0, cores[None, :]
    )

    return ProblemTensors(
        mi=mi,
        memory_mb=memory,
        deadline=deadline,
        dispatch_time=float(dispatch_time if dispatch_time is not None else state.time),
        priority=priority,
        resource_ids=[r.resource_id for r in resource_states],
        per_core_mips=per_core,
        cores=cores,
        capacity_mips=capacity,
        memory_capacity_mb=mem_cap,
        memory_allocated_mb=mem_alloc,
        allocated_mips=alloc_mips,
        available=available,
        queue_capacity_tasks=queue_cap,
        queue_length=queue_len,
        work_ahead_mi=work_ahead,
        cost_rate=cost_rate,
        idle_watts=idle,
        max_watts=peak,
        resource_type=rtype,
        network_sensitivity=network_sensitivity,
        cost_sensitivity=cost_sensitivity,
        exec_s=exec_s,
        network_s=network_s,
        cost=cost,
        energy_j=energy,
    )


@dataclass
class Evaluation:
    """Per-candidate metrics produced by :func:`evaluate`."""

    response_time: np.ndarray        # (P,) mean per task
    cost: np.ndarray                 # (P,) mean per task
    energy: np.ndarray               # (P,) mean per task
    sla_violation: np.ndarray        # (P,) fraction
    load_imbalance: np.ndarray       # (P,)
    max_utilisation: np.ndarray      # (P,)
    makespan: np.ndarray             # (P,)
    overflow_memory: np.ndarray      # (P,) relative memory over capacity (scale free)
    unavailable: np.ndarray          # (P,) count of assignments to unavailable resources
    queue_overflow: np.ndarray       # (P,) count of assignments exceeding queue capacity
    per_task_response: np.ndarray    # (P, N)
    per_task_completion: np.ndarray  # (P, N)
    per_task_wait: np.ndarray        # (P, N)
    per_task_exec: np.ndarray        # (P, N)
    per_task_network: np.ndarray     # (P, N)
    per_task_cost: np.ndarray        # (P, N)
    per_task_energy: np.ndarray      # (P, N)
    per_task_deadline_met: np.ndarray  # (P, N) bool

    def as_metrics(self) -> Dict[str, np.ndarray]:
        """The five scalar objectives (all minimised)."""
        return {
            "response_time": self.response_time,
            "cost": self.cost,
            "energy": self.energy,
            "sla": self.sla_violation,
            "load_imbalance": self.load_imbalance,
        }


def evaluate(problem: ProblemTensors, assignments: np.ndarray, *, work_ahead_weight: float = 1.0) -> Evaluation:
    """Evaluate ``assignments`` of shape ``(P, N)`` (or ``(N,)`` for a single candidate)."""
    x = np.asarray(assignments, dtype=int)
    single = x.ndim == 1
    if single:
        x = x[None, :]
    if x.shape[1] != problem.n_tasks:
        raise ValueError(
            f"assignment width {x.shape[1]} does not match {problem.n_tasks} tasks"
        )
    if x.min() < 0 or x.max() >= problem.n_resources:
        raise ValueError("assignment contains an out-of-range resource index")

    p_count = x.shape[0]
    n = problem.n_tasks
    m = problem.n_resources
    max_cores = int(problem.cores.max())

    rows = np.arange(p_count)
    lane_free = np.full((p_count, m, max_cores), np.inf)
    # Account for existing backlog: tasks already in queue will delay new arrivals.
    # backlog_s = work_ahead_mi / per_core_mips gives seconds of work per lane.
    backlog_s = problem.work_ahead_mi / np.maximum(1e-9, problem.per_core_mips)
    for j in range(m):
        core_count = int(problem.cores[j])
        # Distribute backlog evenly across lanes; each lane is busy until dispatch_time + backlog/cores.
        lane_busy_until = problem.dispatch_time + backlog_s[j] / max(1, core_count)
        lane_free[:, j, :core_count] = lane_busy_until
    memory_used = np.repeat(problem.memory_allocated_mb[None, :], p_count, axis=0)
    work_assigned = np.zeros((p_count, m))

    response = np.zeros((p_count, n))
    wait = np.zeros((p_count, n))
    exec_time = np.zeros((p_count, n))
    network = np.zeros((p_count, n))
    cost = np.zeros((p_count, n))
    energy = np.zeros((p_count, n))
    completion = np.zeros((p_count, n))
    deadline_met = np.zeros((p_count, n), dtype=bool)
    unavailable = np.zeros(p_count)
    queue_overflow = np.zeros(p_count)
    overflow_memory = np.zeros(p_count)

    for i in range(n):
        j = x[:, i]
        is_avail = problem.available[j]
        unavailable += (~is_avail).astype(float)

        lanes = lane_free[rows, j]                     # (P, C)
        lane_start = lanes.min(axis=1)
        start_core = np.maximum(problem.dispatch_time, lane_start)
        net = problem.network_s[i, j]
        exec_i = problem.exec_s[i, j]
        start_exec = start_core + net
        finish = start_exec + exec_i

        # occupy the lane that becomes free first
        lane_index = lanes.argmin(axis=1)
        lane_free[rows, j, lane_index] = finish

        memory_used[rows, j] += problem.memory_mb[i]
        work_assigned[rows, j] += problem.mi[i]
        # Relative violation keeps the penalty scale free (see PenaltyConfig).
        over = np.maximum(0.0, memory_used[rows, j] - problem.memory_capacity_mb[j])
        overflow_memory += over / np.maximum(1e-9, problem.memory_capacity_mb[j])
        queue_overflow += (problem.queue_length[j] >= problem.queue_capacity_tasks[j]).astype(float)

        network[:, i] = net
        exec_time[:, i] = exec_i
        wait[:, i] = np.maximum(0.0, start_exec - problem.dispatch_time)
        response[:, i] = start_exec + exec_i - problem.dispatch_time
        completion[:, i] = finish
        cost[:, i] = problem.cost[i, j]
        energy[:, i] = problem.energy_j[i, j]
        deadline_met[:, i] = finish <= problem.deadline[i]

    # ---- load imbalance surrogate --------------------------------------
    # Load is expressed in single-core seconds, matching the wait model of
    # docs/mathematical_model.md §5: work ahead of a queue is MI / MIPS_eff with
    # MIPS_eff = MIPS_j / max(1, C_j). Dividing by the *total* node MIPS instead
    # would ignore lane parallelism and under-predict the load of a busy node.
    effective_mips = np.maximum(1e-9, problem.per_core_mips)
    load_seconds = (
        problem.work_ahead_mi[None, :] * work_ahead_weight + work_assigned
    ) / effective_mips[None, :]
    usable = problem.available[None, :].repeat(p_count, axis=0)
    masked = np.where(usable, load_seconds, 0.0)
    peak_load = masked.max(axis=1, keepdims=True)
    relative = np.where(peak_load > 0, masked / np.maximum(1e-9, peak_load), 0.0)
    mean_rel = relative.mean(axis=1, keepdims=True)
    load_imbalance = np.sqrt(((relative - mean_rel) ** 2).mean(axis=1))
    max_utilisation = relative.max(axis=1)
    makespan = completion.max(axis=1)

    result = Evaluation(
        response_time=response.mean(axis=1),
        cost=cost.mean(axis=1),
        energy=energy.mean(axis=1),
        sla_violation=1.0 - deadline_met.mean(axis=1),
        load_imbalance=load_imbalance,
        max_utilisation=max_utilisation,
        makespan=makespan,
        overflow_memory=overflow_memory,
        unavailable=unavailable,
        queue_overflow=queue_overflow,
        per_task_response=response,
        per_task_completion=completion,
        per_task_wait=wait,
        per_task_exec=exec_time,
        per_task_network=network,
        per_task_cost=cost,
        per_task_energy=energy,
        per_task_deadline_met=deadline_met,
    )
    if single:
        return _squeeze_single(result)
    return result


def _squeeze_single(ev: Evaluation) -> Evaluation:
    """Drop the candidate axis for single-candidate evaluations."""
    def squeeze(value):
        return value[0] if hasattr(value, "shape") and value.ndim >= 1 and value.shape[0] == 1 else value

    return Evaluation(
        response_time=squeeze(ev.response_time),
        cost=squeeze(ev.cost),
        energy=squeeze(ev.energy),
        sla_violation=squeeze(ev.sla_violation),
        load_imbalance=squeeze(ev.load_imbalance),
        max_utilisation=squeeze(ev.max_utilisation),
        makespan=squeeze(ev.makespan),
        overflow_memory=squeeze(ev.overflow_memory),
        unavailable=squeeze(ev.unavailable),
        queue_overflow=squeeze(ev.queue_overflow),
        per_task_response=ev.per_task_response[0],
        per_task_completion=ev.per_task_completion[0],
        per_task_wait=ev.per_task_wait[0],
        per_task_exec=ev.per_task_exec[0],
        per_task_network=ev.per_task_network[0],
        per_task_cost=ev.per_task_cost[0],
        per_task_energy=ev.per_task_energy[0],
        per_task_deadline_met=ev.per_task_deadline_met[0],
    )


def feasibility_matrix(problem: ProblemTensors) -> np.ndarray:
    """``(N, M)`` boolean mask of assignments that are individually feasible."""
    memory_ok = (problem.memory_mb[:, None] + problem.memory_allocated_mb[None, :]
                 <= problem.memory_capacity_mb[None, :] + 1e-9)
    available = problem.available[None, :].repeat(problem.n_tasks, axis=0)
    queue_ok = (problem.queue_length[None, :] < problem.queue_capacity_tasks[None, :]).repeat(
        problem.n_tasks, axis=0
    )
    return memory_ok & available & queue_ok


def cheapest_feasible(problem: ProblemTensors) -> np.ndarray:
    """Best individually-feasible resource per task (predicted completion time)."""
    completion = problem.dispatch_time + problem.network_s + problem.exec_s
    mask = feasibility_matrix(problem)
    completion = np.where(mask, completion, np.inf)
    best = completion.argmin(axis=1)
    # tasks with no individually feasible resource fall back to the least loaded one
    no_option = ~np.isfinite(completion[np.arange(problem.n_tasks), best])
    if no_option.any():
        fallback = np.argmin(problem.work_ahead_mi)
        best[no_option] = fallback
    return best
