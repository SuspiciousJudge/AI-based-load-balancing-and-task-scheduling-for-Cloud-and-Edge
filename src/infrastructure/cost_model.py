"""Processing-cost model.

``docs/mathematical_model.md`` §7::

    Cost_ij = ET_ij * CR_j        [cost units, CU]

``CR_j`` is a simulated on-demand rate in CU per second. Data-transfer charges are
deliberately **not** modelled (there is no defensible transfer price without inventing
provider billing), which is recorded as a limitation.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Per-resource processing rate."""

    rate_per_second: float

    def cost_of(self, execution_seconds: float) -> float:
        """Processing cost of an execution of the given duration."""
        if execution_seconds < 0:
            raise ValueError("execution_seconds must be non-negative")
        return self.rate_per_second * execution_seconds

    def validate(self) -> None:
        if self.rate_per_second < 0:
            raise ValueError("processing cost rate must be non-negative")


def total_cost(per_task_costs: list[float]) -> float:
    """Sum of per-task costs."""
    return float(sum(per_task_costs))


def cost_per_task(total: float, n_tasks: int) -> float:
    """Average cost, defined as 0.0 for an empty set instead of raising."""
    if n_tasks <= 0:
        return 0.0
    return total / n_tasks
