"""First Come First Served.

Classic queue discipline: tasks are placed in arrival order and each one goes to the
first resource that can currently accept it, in resource-id order. If no resource can
take the task, it is placed on the least-loaded resource and reported as unassigned so
the simulator can retry it.

No objective is optimised and no weight is involved — this is the reference for "no
intelligence at all", not a weakened straw man: it uses the same feasibility rules,
the same repair and the same network/cost/energy model as every other algorithm.
"""
from __future__ import annotations

from typing import List

import numpy as np

from src.baselines.common import GreedyScheduler
from src.optimization.problem import ProblemTensors


class FCFSScheduler(GreedyScheduler):
    """Arrival-order, first-feasible-resource scheduler."""

    name = "fcfs"

    def order_tasks(self, problem: ProblemTensors) -> List[int]:
        # Arrival order is preserved by the caller (tasks are passed in arrival order);
        # within a window we keep that order rather than re-sorting by priority.
        return list(range(problem.n_tasks))

    def choose(self, problem: ProblemTensors, task_index: int, taken: np.ndarray) -> int:
        for j in range(problem.n_resources):
            if not problem.available[j]:
                continue
            if problem.queue_length[j] >= problem.queue_capacity_tasks[j]:
                continue
            if problem.memory_mb[task_index] > (
                problem.memory_capacity_mb[j] - problem.memory_allocated_mb[j]
            ):
                continue
            return int(j)
        return int(np.argmin(problem.work_ahead_mi))
