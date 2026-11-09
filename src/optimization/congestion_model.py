"""Queue-aware congestion indicators (``docs/mathematical_model.md`` §11).

    G_j(t) = alpha * U_j(t) + (1 - alpha) * min(1, |Q_j(t)| / Q_ref)
    C(t)   = mean_j G_j(t)

Congestion is used in three places: as a context feature for the adaptive weights, as
the target selector of the congestion-aware mutation operator, and as an input to the
adaptive exploration probability.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.optimization.problem import ProblemTensors


@dataclass(frozen=True)
class CongestionConfig:
    """Configuration of the congestion model."""

    alpha_cpu: float = 0.6
    queue_reference_tasks: float = 32.0
    ema_decay: float = 0.7

    def validate(self) -> None:
        if not (0.0 <= self.alpha_cpu <= 1.0):
            raise ValueError("alpha_cpu must be in [0, 1]")
        if self.queue_reference_tasks <= 0:
            raise ValueError("queue_reference_tasks must be positive")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError("ema_decay must be in [0, 1)")


def congestion_vector(
    problem: ProblemTensors, config: CongestionConfig = CongestionConfig()
) -> np.ndarray:
    """Per-resource congestion ``G_j`` in ``[0, 1]``."""
    config.validate()
    utilisation = problem.utilization
    queue_term = np.clip(problem.queue_length / config.queue_reference_tasks, 0.0, 1.0)
    values = config.alpha_cpu * utilisation + (1.0 - config.alpha_cpu) * queue_term
    return np.clip(values, 0.0, 1.0)


def system_congestion(
    problem: ProblemTensors, config: CongestionConfig = CongestionConfig()
) -> Dict[str, float]:
    """Mean and maximum congestion of the platform at decision time."""
    values = congestion_vector(problem, config)
    if values.size == 0:
        return {"mean": 0.0, "max": 0.0}
    usable = problem.available
    considered = values[usable] if usable.any() else values
    return {"mean": float(considered.mean()), "max": float(considered.max())}


def congestion_from_state(state, config: CongestionConfig = CongestionConfig()) -> Dict[str, float]:
    """Congestion computed directly from a ``SystemState`` (no tensors needed)."""
    values: List[float] = []
    for resource in state.resources.values():
        if not resource.is_available:
            continue
        queue_term = min(1.0, resource.queue_length / config.queue_reference_tasks)
        values.append(config.alpha_cpu * resource.cpu_utilization + (1.0 - config.alpha_cpu) * queue_term)
    if not values:
        return {"mean": 0.0, "max": 0.0}
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "max": float(array.max())}


class CongestionTracker:
    """Exponentially smoothed congestion history (diagnostics + adaptive search)."""

    def __init__(self, decay: float = 0.7) -> None:
        self.decay = decay
        self.value = 0.0
        self.history: List[float] = []

    def update(self, current: float) -> float:
        """Fold a new measurement into the smoothed value."""
        self.value = self.decay * self.value + (1.0 - self.decay) * float(current)
        self.history.append(self.value)
        return self.value

    def path(self) -> np.ndarray:
        """The smoothed series as an array."""
        return np.asarray(self.history, dtype=float)
