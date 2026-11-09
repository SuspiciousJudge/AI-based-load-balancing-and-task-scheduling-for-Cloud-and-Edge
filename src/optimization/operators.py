"""Variation operators of QDAAM (``docs/algorithm_design.md`` §5.2).

All three operators work on an integer chromosome ``x`` with ``x[i]`` the resource index of
task ``i`` and return a **new** array; each one is feasibility-aware (it only proposes
resources that can host the task) and every candidate is passed through ``repair`` as a
safety net by the caller.

======================  ==========================================================
``local_reassignment``  one task moves to a different feasible resource sampled from
                        the three best by predicted completion time — exploitation.
``congestion_mutation`` the most congested resource loses a task to the resource that
                        minimises ``G_j + normalised predicted CT`` subject to the
                        task's deadline slack — relieves queue spikes.
``random_exploration``  ``max(1, ceil(0.1 N))`` tasks are reassigned uniformly over
                        feasible resources — escapes local optima.
======================  ==========================================================

The congestion operator is the one that makes QDAAM *congestion aware*; the
``no_congestion`` ablation swaps it for a second local reassignment, which is the only
difference between the two variants.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from src.optimization.congestion_model import CongestionConfig, congestion_vector
from src.optimization.problem import ProblemTensors, feasibility_matrix

OPERATOR_LOCAL = "local_reassignment"
OPERATOR_CONGESTION = "congestion_mutation"
OPERATOR_RANDOM = "random_exploration"


@dataclass(frozen=True)
class OperatorContext:
    """Everything an operator needs, precomputed once per decision."""

    problem: ProblemTensors
    feasible: np.ndarray          # (N, M) feasibility mask
    congestion: np.ndarray        # (M,) G_j
    predicted_ct: np.ndarray      # (N, M) dispatch + network + exec (s)
    #: Predicted completion time of each task, used for deadline-slack checks.
    deadline: np.ndarray          # (N,)
    enabled: Dict[str, bool]

    @classmethod
    def build(
        cls,
        problem: ProblemTensors,
        congestion_config: Optional[CongestionConfig] = None,
        *,
        enabled: Optional[Dict[str, bool]] = None,
    ) -> "OperatorContext":
        mask = feasibility_matrix(problem)
        congestion = congestion_vector(problem, congestion_config or CongestionConfig())
        predicted_ct = problem.dispatch_time + problem.network_s + problem.exec_s
        return cls(
            problem=problem,
            feasible=mask,
            congestion=congestion,
            predicted_ct=predicted_ct,
            deadline=problem.deadline,
            enabled=dict(enabled or {}),
        )

    def is_enabled(self, operator: str) -> bool:
        return bool(self.enabled.get(operator, True))


# --------------------------------------------------------------------------- local search
def local_reassignment(
    context: OperatorContext, assignment: np.ndarray, rng: np.random.Generator, *, k: int = 3
) -> np.ndarray:
    """Move one task to a different resource among the ``k`` best feasible ones."""
    problem = context.problem
    child = assignment.copy()
    if problem.n_tasks == 0:
        return child
    i = int(rng.integers(0, problem.n_tasks))
    options = np.where(context.feasible[i])[0]
    if options.size == 0:
        return child
    order = options[np.argsort(context.predicted_ct[i, options])]
    order = order[order != assignment[i]]
    if order.size == 0:
        return child
    pick = order[: min(k, order.size)]
    child[i] = int(pick[int(rng.integers(0, pick.size))])
    return child


# ---------------------------------------------------------------------- congestion aware
def congestion_mutation(
    context: OperatorContext, assignment: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Relieve the most congested resource subject to the task's deadline slack."""
    problem = context.problem
    child = assignment.copy()
    if problem.n_tasks == 0:
        return child

    available = np.where(problem.available)[0]
    if available.size == 0:
        return child
    congestion = context.congestion.copy()
    congestion[~problem.available] = -np.inf
    crowded = int(np.argmax(congestion))

    on_crowded = np.where(assignment == crowded)[0]
    if on_crowded.size == 0:
        # Nothing to relieve on the worst node: fall back to a local move.
        return local_reassignment(context, assignment, rng)

    i = int(on_crowded[int(rng.integers(0, on_crowded.size))])
    options = np.where(context.feasible[i] & (np.arange(problem.n_resources) != crowded))[0]
    if options.size == 0:
        return child

    # Rank by congestion plus normalised predicted completion time; prefer moves that
    # keep the task inside its deadline when such a move exists.
    ct = context.predicted_ct[i, options]
    span = float(np.ptp(context.predicted_ct[i, np.where(context.feasible[i])[0]]) or 1.0)
    score = context.congestion[options] + (ct - ct.min()) / max(1e-9, span)
    within_deadline = context.problem.dispatch_time + ct <= context.deadline[i]
    if within_deadline.any():
        candidates = options[within_deadline]
        scores = score[within_deadline]
    else:
        candidates, scores = options, score
    order = candidates[np.argsort(scores)]
    target = int(order[0])

    if congestion[target] >= congestion[crowded] - 1e-9:
        # No improvement available: try swapping with a task on a calmer node.
        calm = np.where(
            (assignment != crowded)
            & problem.available[assignment]
            & (congestion[assignment] < congestion[crowded])
        )[0]
        if calm.size and context.feasible[i, assignment[int(calm[0])]]:
            j = int(calm[int(rng.integers(0, calm.size))])
            if context.feasible[j, crowded]:
                child[i], child[j] = int(assignment[j]), int(assignment[i])
                return child
        target = int(order[min(1, order.size - 1)])

    child[i] = target
    return child


# --------------------------------------------------------------------------- exploration
def random_exploration(
    context: OperatorContext, assignment: np.ndarray, rng: np.random.Generator, *, fraction: float = 0.1
) -> np.ndarray:
    """Reassign ``max(1, ceil(fraction * N))`` tasks uniformly over feasible resources."""
    problem = context.problem
    child = assignment.copy()
    if problem.n_tasks == 0:
        return child
    size = max(1, int(np.ceil(fraction * problem.n_tasks)))
    size = min(size, problem.n_tasks)
    indices = rng.choice(problem.n_tasks, size=size, replace=False)
    for i in np.atleast_1d(indices):
        options = np.where(context.feasible[int(i)])[0]
        if options.size == 0:
            continue
        child[int(i)] = int(options[int(rng.integers(0, options.size))])
    return child


OPERATORS = {
    OPERATOR_LOCAL: local_reassignment,
    OPERATOR_CONGESTION: congestion_mutation,
    OPERATOR_RANDOM: random_exploration,
}


#: Operato r-selector names accepted by :func:`apply_operator`.
ALIASES = {
    OPERATOR_LOCAL: OPERATOR_LOCAL,
    OPERATOR_CONGESTION: OPERATOR_CONGESTION,
    OPERATOR_RANDOM: OPERATOR_RANDOM,
    "random": OPERATOR_RANDOM,
    "congestion": OPERATOR_CONGESTION,
    "local": OPERATOR_LOCAL,
}

OPERATOR_NAMES = (
    OPERATOR_LOCAL,
    OPERATOR_CONGESTION,
    OPERATOR_RANDOM,
)


def apply_operator(
    name: str, context: OperatorContext, assignment: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Dispatch to the named operator (``no_congestion`` falls back to local search)."""
    name = ALIASES.get(str(name).strip().lower(), str(name))
    if name == OPERATOR_CONGESTION and not context.is_enabled(OPERATOR_CONGESTION):
        name = OPERATOR_LOCAL
    if name not in OPERATORS:
        raise KeyError(f"unknown operator '{name}'")
    return OPERATORS[name](context, assignment, rng)
