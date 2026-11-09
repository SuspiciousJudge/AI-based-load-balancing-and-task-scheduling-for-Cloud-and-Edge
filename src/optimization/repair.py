"""Constraint repair for candidate schedules.

Every candidate produced by a search operator passes through :func:`repair` before it can
be scored or selected, so an infeasible assignment can never become the returned
schedule (``docs/algorithm_design.md`` §5.3).

Repair works greedily in a documented priority order:

1. higher priority class first, then earliest deadline, then largest work;
2. a task keeps its assigned resource if that resource is available, has memory
   headroom and queue capacity;
3. otherwise it is moved to the feasible resource with the smallest predicted
   completion time, breaking ties by current load;
4. if no resource is feasible the task is left on the least-loaded resource and
   reported as ``unassigned`` — it is **never dropped**.

The routine is vectorised where possible but keeps per-task bookkeeping so the repair
log can explain every move (used by the decision trace and the dashboard).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.optimization.problem import ProblemTensors, feasibility_matrix


@dataclass
class RepairRecord:
    """One task moved (or left infeasible) by repair."""

    task_index: int
    from_resource: int
    to_resource: int
    reason: str


@dataclass
class RepairResult:
    """Repaired assignment plus an explanation of what changed."""

    assignment: np.ndarray
    records: List[RepairRecord] = field(default_factory=list)
    unassigned: List[int] = field(default_factory=list)
    n_changed: int = 0

    def log(self, limit: int = 10) -> List[Dict[str, object]]:
        """Compact log for traces/dashboards."""
        return [
            {
                "task_index": r.task_index,
                "from": r.from_resource,
                "to": r.to_resource,
                "reason": r.reason,
            }
            for r in self.records[:limit]
        ]


def dispatch_order(problem: ProblemTensors) -> np.ndarray:
    """Task indices in repair order: priority desc, deadline asc, work desc."""
    order = sorted(
        range(problem.n_tasks),
        key=lambda i: (-problem.priority[i], problem.deadline[i], -problem.mi[i]),
    )
    return np.asarray(order, dtype=int)


def repair(
    problem: ProblemTensors,
    assignment: Sequence[int],
    *,
    rng: Optional[np.random.Generator] = None,
    record_limit: int = 200,
    load_balance_bias: float = 0.05,
    feasible: "np.ndarray | None" = None,
) -> RepairResult:
    """Return a feasible-as-possible version of ``assignment``.

    Parameters
    ----------
    problem:
        The scheduling instance.
    assignment:
        Resource index per task (length ``N``).
    feasible:
        Optional precomputed :func:`feasibility_matrix` (QDAAM passes the one it already
        built for its operators, which avoids recomputing an ``(N, M)`` mask per child).
    load_balance_bias:
        Weight of the current load term when ranking alternative resources. 0 means
        "pure earliest completion", larger values spread work more evenly.
    """
    x = np.array(assignment, dtype=int, copy=True)
    if x.shape[0] != problem.n_tasks:
        raise ValueError("assignment length must match the number of tasks")

    feasible_mask = feasibility_matrix(problem) if feasible is None else feasible
    completion = problem.dispatch_time + problem.network_s + problem.exec_s
    records: List[RepairRecord] = []
    unassigned: List[int] = []
    n_changed = 0

    memory_used = problem.memory_allocated_mb.astype(float).copy()
    queued = problem.queue_length.astype(float).copy()
    cores_free = problem.cores.astype(float).copy()

    def can_place(i: int, j: int) -> bool:
        if not problem.available[j]:
            return False
        if memory_used[j] + problem.memory_mb[i] > problem.memory_capacity_mb[j] + 1e-9:
            return False
        if queued[j] >= problem.queue_capacity_tasks[j]:
            return False
        return True

    for i in dispatch_order(problem):
        j = int(x[i])
        if can_place(i, j):
            memory_used[j] += problem.memory_mb[i]
            queued[j] += 1.0 if cores_free[j] <= 0 else 0.0
            cores_free[j] = max(0.0, cores_free[j] - 1.0)
            continue

        reason = (
            "resource unavailable" if not problem.available[j]
            else "memory capacity" if memory_used[j] + problem.memory_mb[i] > problem.memory_capacity_mb[j]
            else "queue capacity"
        )
        alternatives = np.where(feasible_mask[i])[0]
        alternatives = np.array(
            [a for a in alternatives if can_place(i, int(a))], dtype=int
        )
        if alternatives.size == 0:
            # No feasible resource for this task: keep it on the least loaded resource,
            # record it, and let the penalty reflect the violation.
            fallback = int(np.argmin(problem.work_ahead_mi))
            x[i] = fallback
            unassigned.append(i)
            memory_used[fallback] += problem.memory_mb[i]
            records.append(RepairRecord(i, j, fallback, reason + " (no feasible alternative)"))
            n_changed += 1
            continue

        load_term = problem.work_ahead_mi[alternatives] / np.maximum(
            1e-9, problem.capacity_mips[alternatives]
        )
        rank = completion[i, alternatives] + load_balance_bias * load_term
        target = int(alternatives[int(np.argmin(rank))])
        x[i] = target
        memory_used[target] += problem.memory_mb[i]
        queued[target] += 1.0 if cores_free[target] <= 0 else 0.0
        cores_free[target] = max(0.0, cores_free[target] - 1.0)
        if len(records) < record_limit:
            records.append(RepairRecord(i, j, target, reason))
        n_changed += 1

    return RepairResult(
        assignment=x,
        records=records,
        unassigned=unassigned,
        n_changed=n_changed,
    )


def repair_population(
    problem: ProblemTensors,
    population: np.ndarray,
    *,
    load_balance_bias: float = 0.05,
    feasible: "np.ndarray | None" = None,
) -> Tuple[np.ndarray, List[RepairResult]]:
    """Repair every candidate in ``population`` (shape ``(P, N)``)."""
    repaired = np.empty_like(population, dtype=int)
    results: List[RepairResult] = []
    for index, candidate in enumerate(population):
        result = repair(problem, candidate, load_balance_bias=load_balance_bias)
        repaired[index] = result.assignment
        results.append(result)
    return repaired, results


def is_feasible(problem: ProblemTensors, assignment: Sequence[int]) -> bool:
    """True when the assignment respects memory, availability and queue capacity."""
    memory_used = problem.memory_allocated_mb.astype(float).copy()
    queued = problem.queue_length.astype(float).copy()
    cores_free = problem.cores.astype(float).copy()
    for i in dispatch_order(problem):
        j = int(assignment[i])
        if not problem.available[j]:
            return False
        if memory_used[j] + problem.memory_mb[i] > problem.memory_capacity_mb[j] + 1e-9:
            return False
        if queued[j] >= problem.queue_capacity_tasks[j]:
            return False
        memory_used[j] += problem.memory_mb[i]
        if cores_free[j] <= 0:
            queued[j] += 1.0
        cores_free[j] = max(0.0, cores_free[j] - 1.0)
    return True


def violation_amount(problem: ProblemTensors, assignment: Sequence[int]) -> float:
    """Total capacity violation (used by tests and by the penalty term)."""
    x = np.asarray(assignment, dtype=int)
    memory_used = problem.memory_allocated_mb.astype(float).copy()
    np.add.at(memory_used, x, problem.memory_mb)
    overflow = np.maximum(0.0, memory_used - problem.memory_capacity_mb)
    relative = overflow / np.maximum(1e-9, problem.memory_capacity_mb)
    return float(np.sum(relative ** 2))
