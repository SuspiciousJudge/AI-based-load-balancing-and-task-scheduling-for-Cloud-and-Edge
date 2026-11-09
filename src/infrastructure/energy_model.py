"""Linear host power model and energy accounting.

``docs/mathematical_model.md`` §8 (after Beloglazov et al., 2012):

    P_j(u) = P_idle_j + (P_max_j - P_idle_j) * u,     u in [0, 1]
    E_ij   = integral over the task's lifetime of P_j(u_j(t)) dt

The simulator integrates this over piecewise-constant utilisation intervals, so the
result is exact for the model rather than an average-utilisation estimate. Energy is
reported in joules; 1 kWh = 3.6e6 J.

These are model outputs for a *simulated* provider: they are not measured wattage of
any real machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

JOULES_PER_KWH = 3.6e6


@dataclass(frozen=True)
class PowerModel:
    """Idle/maximum power pair for one resource."""

    idle_watts: float
    max_watts: float

    def power_at(self, utilization: float) -> float:
        """Instantaneous power draw in watts for a utilisation in [0, 1]."""
        u = min(1.0, max(0.0, float(utilization)))
        return self.idle_watts + (self.max_watts - self.idle_watts) * u

    def validate(self) -> None:
        if self.idle_watts < 0:
            raise ValueError("idle_watts must be non-negative")
        if self.max_watts < self.idle_watts:
            raise ValueError(
                f"maximum power ({self.max_watts}) must be >= idle power ({self.idle_watts})"
            )


def integrate_energy(intervals: List[Tuple[float, float]], model: PowerModel) -> float:
    """Sum ``P(u) * dt`` over ``(utilization, duration_seconds)`` intervals.

    Parameters
    ----------
    intervals:
        Sequence of ``(utilisation, duration_seconds)``.
    model:
        Power model of the resource.
    """
    total = 0.0
    for utilization, duration in intervals:
        if duration < 0:
            raise ValueError(f"negative duration in energy integration: {duration}")
        total += model.power_at(utilization) * duration
    return total


def energy_for_task(
    model: PowerModel, *, utilization: float, execution_seconds: float
) -> float:
    """Energy attributable to one task occupying its share of the node (joules)."""
    if execution_seconds < 0:
        raise ValueError("execution_seconds must be non-negative")
    return model.power_at(utilization) * execution_seconds


def joules_to_kwh(joules: float) -> float:
    """Convert joules to kilowatt-hours."""
    return float(joules) / JOULES_PER_KWH


def energy_attribution_fraction(node_utilization: float, task_share: float) -> float:
    """Fraction of a node's power draw attributed to one task.

    Power is *not* linear in the number of tasks, so charging a task the entire node
    power while it shares the node would double count. The task is charged
    ``task_share * P(u)`` where ``task_share`` is its fraction of the node's
    allocated MIPS. The sum over tasks of these charges equals the node draw exactly
    when the node is fully busy with respect to allocated MIPS, and never exceeds it.
    """
    return min(1.0, max(0.0, task_share)) * (1.0 if node_utilization >= 0 else 0.0)
