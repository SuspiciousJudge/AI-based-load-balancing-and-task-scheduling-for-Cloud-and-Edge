"""Deadline-urgency model (``docs/mathematical_model.md`` §10.1).

    slack_i(t) = D_i - t - R_min_i
    u_i(t)     = 1 - clip( slack_i / (rho * D_i_interval + eps), 0, 1 )

so urgency rises as the remaining slack shrinks relative to the task's own deadline
interval. Tasks whose deadline has effectively passed get ``u = 1``. The model is used

* as a context feature for the adaptive weights,
* to order repair and initialisation,
* and (in the ``no_urgency`` ablation) pinned to zero.

Zero/negative deadline intervals are handled explicitly instead of producing NaNs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.optimization.problem import ProblemTensors


@dataclass(frozen=True)
class UrgencyConfig:
    """Configuration of the urgency model."""

    horizon_ratio: float = 0.5
    min_urgency: float = 0.0
    max_urgency: float = 1.0
    epsilon: float = 1e-6
    disabled: bool = False

    def validate(self) -> None:
        if self.horizon_ratio <= 0:
            raise ValueError("horizon_ratio must be positive")
        if not (0.0 <= self.min_urgency <= self.max_urgency <= 1.0):
            raise ValueError("urgency bounds must satisfy 0 <= min <= max <= 1")


def compute_urgency(
    problem: ProblemTensors, config: UrgencyConfig = UrgencyConfig()
) -> np.ndarray:
    """Urgency in ``[0, 1]`` for every task of the instance."""
    config.validate()
    if config.disabled:
        return np.zeros(problem.n_tasks, dtype=float)

    interval = np.maximum(problem.deadline - problem.dispatch_time, 0.0)
    # Best achievable response time: the fastest predicted completion plus transfer.
    best_response = np.min(problem.network_s + problem.exec_s, axis=1)
    slack = problem.deadline - problem.dispatch_time - best_response
    horizon = config.horizon_ratio * interval + config.epsilon
    raw = 1.0 - np.clip(slack / horizon, 0.0, 1.0)
    # A task already past its deadline is maximally urgent; this also covers
    # zero-length intervals without dividing by zero.
    raw = np.where(interval <= config.epsilon, 1.0, raw)
    return np.clip(raw, config.min_urgency, config.max_urgency)


def urgency_from_tasks(
    tasks: Sequence, now: float, best_response: Sequence[float],
    config: UrgencyConfig = UrgencyConfig(),
) -> np.ndarray:
    """Convenience wrapper for callers that only have task objects."""
    if config.disabled:
        return np.zeros(len(tasks), dtype=float)
    values = []
    for task, response in zip(tasks, best_response):
        interval = max(0.0, task.deadline - now)
        slack = task.deadline - now - response
        if interval <= config.epsilon:
            values.append(1.0)
            continue
        horizon = config.horizon_ratio * interval + config.epsilon
        values.append(1.0 - float(np.clip(slack / horizon, 0.0, 1.0)))
    return np.clip(np.asarray(values, dtype=float), config.min_urgency, config.max_urgency)


def slack_ratio(problem: ProblemTensors) -> np.ndarray:
    """Remaining slack as a fraction of the deadline interval (diagnostics)."""
    interval = np.maximum(problem.deadline - problem.dispatch_time, 1e-9)
    best_response = np.min(problem.network_s + problem.exec_s, axis=1)
    slack = problem.deadline - problem.dispatch_time - best_response
    return np.clip(slack / interval, -5.0, 5.0)
