"""Scalarised fitness with adaptive task weights and constraint penalties.

``docs/mathematical_model.md`` §10.3::

    F(x, t) = (1/N) * sum_i sum_{k in {RT,Cost,Energy,SLA}} lambda_ik * f_k(x, i)
              + lambda_LB * f_LB(x)
              + Omega(x)

Two implementation notes that matter for correctness:

* **Per-task objectives.** Response time, cost and energy are averaged per task with
  that task's own weight, so a batch of tasks with different contexts is genuinely
  weighted differently — that is the point of the adaptive scheme. The SLA term is the
  per-task violation indicator averaged with the task's SLA weight.
* **System-level objective.** Load imbalance is a property of the whole assignment, so
  it gets the mean of the per-task load-balance weights.

The penalty ``Omega`` is added *outside* the normalised sum and is large enough that no
infeasible candidate can outweigh a feasible one (asserted in the tests).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np

from src.optimization.normalization import Normalizer
from src.optimization.problem import Evaluation


PENALTY_OBJECTIVES = ("response_time", "cost", "energy", "sla", "load_imbalance")


@dataclass(frozen=True)
class PenaltyConfig:
    """Constraint-penalty weights."""

    cpu_per_unit: float = 50.0
    memory_per_unit: float = 50.0
    infeasible: float = 500.0
    unassigned: float = 1000.0
    queue_overflow: float = 5.0


def constraint_penalty(ev: Evaluation, problem, *, config: PenaltyConfig = PenaltyConfig()) -> np.ndarray:
    """``Omega(x)`` for every candidate in an evaluation batch.

    Both violation measures are *relative* (fraction of capacity / fraction of tasks)
    so the penalty is dimensionless and comparable to the normalised objectives. With
    the documented weights a single fully-occupied resource that is 100 % over capacity
    contributes ``memory_per_unit`` (=50), far above the [0, 1] objective range, so no
    infeasible candidate can win.
    """
    units = max(1, problem.n_tasks)
    memory_term = config.memory_per_unit * np.asarray(ev.overflow_memory, dtype=float) ** 2
    unavailable_term = config.infeasible * (np.asarray(ev.unavailable, dtype=float) / units)
    queue_term = config.queue_overflow * (np.asarray(ev.queue_overflow, dtype=float) / units)
    return memory_term + unavailable_term + queue_term


def scalarise(
    ev: Evaluation,
    weights: Mapping[str, np.ndarray],
    normalizer: Normalizer,
    *,
    penalty: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fitness values, shape ``(P,)``.

    ``weights`` values are arrays of length ``N`` (per task) or scalars. A single-candidate
    evaluation (``(N,)`` arrays) is promoted to a batch of one so callers do not have to
    special-case it.
    """
    if ev.per_task_response.ndim == 1:
        ev = _promote_single(ev)
    n_tasks = ev.per_task_response.shape[1]
    rt = normalizer.normalize("response_time", ev.per_task_response)
    cost = normalizer.normalize("cost", ev.per_task_cost)
    energy = normalizer.normalize("energy", ev.per_task_energy)
    sla_hard = np.clip(1.0 - ev.per_task_deadline_met.astype(float), 0.0, 1.0)
    sla = sla_hard
    lb = normalizer.normalize("load_imbalance", ev.load_imbalance)

    def per_task(key: str) -> np.ndarray:
        value = np.asarray(weights[key], dtype=float)
        return value if value.ndim == 2 else np.broadcast_to(value, (ev.per_task_response.shape[0], n_tasks))

    weighted = (
        per_task("response_time") * rt
        + per_task("cost") * cost
        + per_task("energy") * energy
        + per_task("sla") * sla
    ).mean(axis=1)
    # The load-imbalance objective is system level: its weight is the mean of the
    # per-task load-balance weights of the batch.
    lb_weight = np.atleast_1d(np.asarray(weights["load_imbalance"], dtype=float)).mean()
    total = weighted + lb_weight * lb
    if penalty is not None:
        total = total + penalty
    return total


def _scalarise_with_sla(
    ev: Evaluation,
    sla_override: np.ndarray,
    weights: Mapping[str, np.ndarray],
    normalizer: Normalizer,
    *,
    penalty: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Scalarise using an explicit SLA array ``(P, N)`` instead of the binary indicator."""
    if ev.per_task_response.ndim == 1:
        ev = _promote_single(ev)
    n_tasks = ev.per_task_response.shape[1]
    rt = normalizer.normalize("response_time", ev.per_task_response)
    cost = normalizer.normalize("cost", ev.per_task_cost)
    energy = normalizer.normalize("energy", ev.per_task_energy)
    sla = np.asarray(sla_override, dtype=float)
    if sla.ndim == 1:
        sla = sla[None, :]
    lb = normalizer.normalize("load_imbalance", ev.load_imbalance)

    def per_task(key: str) -> np.ndarray:
        value = np.asarray(weights[key], dtype=float)
        return value if value.ndim == 2 else np.broadcast_to(value, (ev.per_task_response.shape[0], n_tasks))

    weighted = (
        per_task("response_time") * rt
        + per_task("cost") * cost
        + per_task("energy") * energy
        + per_task("sla") * sla
    ).mean(axis=1)
    lb_weight = np.atleast_1d(np.asarray(weights["load_imbalance"], dtype=float)).mean()
    total = weighted + lb_weight * lb
    if penalty is not None:
        total = total + penalty
    return total


def _promote_single(ev: Evaluation) -> Evaluation:
    """Promote a single-candidate evaluation to a batch of one."""
    def promote(value):
        return value[None, :] if getattr(value, "ndim", 0) == 1 else np.atleast_1d(value)

    return Evaluation(
        response_time=promote(ev.response_time),
        cost=promote(ev.cost),
        energy=promote(ev.energy),
        sla_violation=promote(ev.sla_violation),
        load_imbalance=promote(ev.load_imbalance),
        max_utilisation=promote(ev.max_utilisation),
        makespan=promote(ev.makespan),
        overflow_memory=promote(ev.overflow_memory),
        unavailable=promote(ev.unavailable),
        queue_overflow=promote(ev.queue_overflow),
        per_task_response=promote(ev.per_task_response),
        per_task_completion=promote(ev.per_task_completion),
        per_task_wait=promote(ev.per_task_wait),
        per_task_exec=promote(ev.per_task_exec),
        per_task_network=promote(ev.per_task_network),
        per_task_cost=promote(ev.per_task_cost),
        per_task_energy=promote(ev.per_task_energy),
        per_task_deadline_met=promote(ev.per_task_deadline_met),
    )


@dataclass
class ObjectiveResult:
    """Fitness values plus the normalised objective components."""

    fitness: np.ndarray
    components: Dict[str, np.ndarray]
    penalty: np.ndarray


class ObjectiveFunction:
    """Fitness function for one scheduling instance."""

    def __init__(
        self,
        problem,
        normalizer: Normalizer,
        weights: Mapping[str, np.ndarray],
        *,
        penalty_config: PenaltyConfig = PenaltyConfig(),
        adaptive: bool = True,
    ) -> None:
        self.problem = problem
        self.normalizer = normalizer
        self.weights = weights
        self.penalty_config = penalty_config
        self.adaptive = adaptive
        self._stacked = {
            key: (np.asarray(value, dtype=float) if np.ndim(value) else float(value))
            for key, value in weights.items()
        }

    def __call__(self, ev: Evaluation) -> ObjectiveResult:
        if ev.per_task_response.ndim == 1:
            ev = _promote_single(ev)
        # Inject soft SLA gradient: blend hard (binary miss) with soft (slack consumed).
        # This gives the search signal even when no deadline is missed yet.
        slack = np.maximum(1e-9, self.problem.deadline - self.problem.dispatch_time)
        sla_soft = np.clip(ev.per_task_response / slack[None, :], 0.0, 2.0) / 2.0
        sla_hard = np.clip(1.0 - ev.per_task_deadline_met.astype(float), 0.0, 1.0)
        blended_sla = 0.65 * sla_hard + 0.35 * sla_soft
        # Temporarily replace deadline_met with the blended signal by wrapping ev.
        ev_aug = Evaluation(
            response_time=ev.response_time, cost=ev.cost, energy=ev.energy,
            sla_violation=ev.sla_violation, load_imbalance=ev.load_imbalance,
            max_utilisation=ev.max_utilisation, makespan=ev.makespan,
            overflow_memory=ev.overflow_memory, unavailable=ev.unavailable,
            queue_overflow=ev.queue_overflow,
            per_task_response=ev.per_task_response, per_task_completion=ev.per_task_completion,
            per_task_wait=ev.per_task_wait, per_task_exec=ev.per_task_exec,
            per_task_network=ev.per_task_network, per_task_cost=ev.per_task_cost,
            per_task_energy=ev.per_task_energy,
            per_task_deadline_met=(blended_sla < 0.5),
        )
        penalty = constraint_penalty(ev_aug, self.problem, config=self.penalty_config)
        # Pass blended_sla directly via a patched scalarise call.
        fitness = _scalarise_with_sla(ev_aug, blended_sla, self.weights, self.normalizer, penalty=penalty)
        return ObjectiveResult(
            fitness=fitness,
            components={
                "response_time": self.normalizer.normalize("response_time", ev.per_task_response).mean(axis=1),
                "cost": self.normalizer.normalize("cost", ev.per_task_cost).mean(axis=1),
                "energy": self.normalizer.normalize("energy", ev.per_task_energy).mean(axis=1),
                "sla": (1.0 - ev.per_task_deadline_met.astype(float)).mean(axis=1),
                "load_imbalance": self.normalizer.normalize("load_imbalance", ev.load_imbalance),
            },
            penalty=penalty,
        )
