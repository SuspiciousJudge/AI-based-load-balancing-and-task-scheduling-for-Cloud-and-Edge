"""Round Robin.

Tasks of a window are distributed cyclically over the resources. The pointer advances
across windows (state is kept on the scheduler), which is what distinguishes Round Robin
from a per-window re-starting rotation. Infeasible targets are skipped to the next
resource in the cycle, exactly as a real load balancer would.
"""
from __future__ import annotations

import numpy as np

from src.baselines.common import GreedyScheduler
from src.optimization.problem import ProblemTensors


class RoundRobinScheduler(GreedyScheduler):
    """Cyclic resource allocation."""

    name = "round_robin"

    def __init__(self, settings) -> None:
        super().__init__(settings)
        self._pointer = 0

    def choose(self, problem: ProblemTensors, task_index: int, taken: np.ndarray) -> int:
        n = problem.n_resources
        for offset in range(n):
            j = (self._pointer + offset) % n
            if not problem.available[j]:
                continue
            if problem.queue_length[j] >= problem.queue_capacity_tasks[j]:
                continue
            if problem.memory_mb[task_index] > (
                problem.memory_capacity_mb[j] - problem.memory_allocated_mb[j]
            ):
                continue
            self._pointer = (j + 1) % n
            return int(j)
        return int(np.argmin(problem.work_ahead_mi))

    def reset(self) -> None:
        self._pointer = 0
