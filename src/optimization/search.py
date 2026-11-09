"""Search-budget accounting shared by every metaheuristic.

Two limits are enforced together so that no algorithm is advantaged by extra work:

* ``max_evaluations`` — the number of fitness evaluations, which is machine independent
  and therefore the fair currency for comparing algorithms;
* ``wall_clock_budget_ms`` — a hard guard so an online scheduler cannot stall.

The budget is also *scaled down for small windows* (``min_generations`` applies), and the
number of generations actually used is recorded in the decision trace.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional


class BudgetExhausted(RuntimeError):
    """Raised internally when a search must stop."""


@dataclass
class SearchBudget:
    """Counts evaluations and elapsed time for one scheduling decision."""

    max_evaluations: int = 1200
    wall_clock_budget_ms: float = 400.0
    population_size: int = 20
    generations: int = 25
    min_generations: int = 8

    evaluations: int = 0
    generations_run: int = 0
    exhausted: bool = False
    _start: float = field(default_factory=time.perf_counter)

    # ---- accounting ------------------------------------------------------
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0

    def charge(self, n: int = 1) -> None:
        """Record ``n`` evaluations."""
        self.evaluations += n

    def can_evaluate(self, n: int = 1) -> bool:
        """Whether ``n`` more evaluations fit in both limits."""
        if self.evaluations + n > self.max_evaluations:
            self.exhausted = True
            return False
        if self.elapsed_ms() > self.wall_clock_budget_ms:
            self.exhausted = True
            return False
        return True

    def planned_generations(self, n_tasks: int) -> int:
        """Generation count for this window.

        Small windows keep the full generations (a 1-task decision is cheap), long
        windows are capped by the evaluation budget so that the per-decision cost stays
        bounded. The rule is identical for every algorithm.
        """
        if n_tasks <= 0:
            return 0
        affordable = max(1, self.max_evaluations // max(1, self.population_size))
        generations = min(self.generations, affordable)
        if n_tasks <= 2:
            generations = max(generations, min(self.min_generations, affordable))
        return generations

    def as_dict(self) -> dict:
        return {
            "evaluations": self.evaluations,
            "max_evaluations": self.max_evaluations,
            "generations_run": self.generations_run,
            "generations_planned": self.generations,
            "elapsed_ms": self.elapsed_ms(),
            "wall_clock_budget_ms": self.wall_clock_budget_ms,
            "exhausted": self.exhausted,
        }


def tournament_select(fitness, k: int, rng, *, minimise: bool = True):
    """Index of the winner of a k-tournament over ``fitness``."""
    import numpy as np

    values = np.asarray(fitness, dtype=float)
    n = values.shape[0]
    if n == 0:
        raise ValueError("cannot select from an empty population")
    contenders = rng.integers(0, n, size=max(1, int(k)))
    return int(contenders[np.argmin(values[contenders])] if minimise else np.argmax(values[contenders]))


def elite_indices(fitness, count: int, *, minimise: bool = True) -> List[int]:
    """Indices of the best ``count`` candidates (elitism)."""
    import numpy as np

    values = np.asarray(fitness, dtype=float)
    order = np.argsort(values) if minimise else np.argsort(-values)
    return [int(i) for i in order[: max(0, min(count, values.shape[0]))]]
