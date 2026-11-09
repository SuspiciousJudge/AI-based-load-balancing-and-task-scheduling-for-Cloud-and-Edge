"""Least Loaded.

For each task (in arrival order) choose the feasible resource with the smallest predicted
completion time ``WT + NT + ET``. This is the strongest of the constructive heuristics in
a queueing system because it uses the same predictor as the metaheuristics — it simply
optimises greedily, one task at a time, without looking at the batch.
"""
from __future__ import annotations

import numpy as np

from src.baselines.common import GreedyScheduler
from src.optimization.problem import ProblemTensors, feasibility_matrix


class LeastLoadedScheduler(GreedyScheduler):
    """Greedy earliest-completion placement (queue-aware)."""

    name = "least_loaded"

    def __init__(self, settings, *, cost_bias: float = 0.0) -> None:
        super().__init__(settings)
        self.cost_bias = cost_bias

    def choose(self, problem: ProblemTensors, task_index: int, taken: np.ndarray) -> int:
        feasible = feasibility_matrix(problem)[task_index]
        completion = problem.network_s[task_index] + problem.exec_s[task_index]
        queue_term = problem.work_ahead_mi / np.maximum(1e-9, problem.capacity_mips)
        score = completion + queue_term
        if self.cost_bias:
            score = score + self.cost_bias * problem.cost[task_index]
        score = np.where(feasible, score, np.inf)
        if not np.isfinite(score).any():
            return int(np.argmin(problem.work_ahead_mi))
        return int(np.argmin(score))
