"""Intelligent initialisation and elitist survival for QDAAM.

``docs/algorithm_design.md`` §5.1 specifies four deterministic seeding heuristics plus a
random filler. They are *heuristics*, not objectives — each produces a full assignment that
is then repaired and scored like any other candidate, so a bad heuristic can never make the
initial population worse than a random one.

======================  ==================================================================
``least_loaded``        ``argmin_j (U_j + |Q_j|/Q_ref)``
``earliest_finish``     ``argmin_j (WT_ij + ET_ij)``
``deadline_aware``      earliest finish among resources meeting ``CT_ij <= D_i``, else
                        earliest finish
``random_feasible``     uniform over currently feasible resources
======================  ==================================================================

The ``no_intelligent_init`` ablation keeps the same population size and only the random
filler, so the comparison isolates *initialisation quality*, not population size.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from src.optimization.congestion_model import CongestionConfig, congestion_vector
from src.optimization.problem import ProblemTensors, feasibility_matrix

STRATEGY_LEAST_LOADED = "least_loaded"
STRATEGY_EARLIEST_FINISH = "earliest_finish"
STRATEGY_DEADLINE_AWARE = "deadline_aware"
STRATEGY_RANDOM = "random_feasible"

ALL_STRATEGIES = (
    STRATEGY_LEAST_LOADED,
    STRATEGY_EARLIEST_FINISH,
    STRATEGY_DEADLINE_AWARE,
    STRATEGY_RANDOM,
)

#: Config aliases accepted in ``ablations.no_intelligent_init.init_strategies``.
ALIASES = {
    "random": STRATEGY_RANDOM,
    "random_feasible": STRATEGY_RANDOM,
    "least_loaded": STRATEGY_LEAST_LOADED,
    "earliest_finish": STRATEGY_EARLIEST_FINISH,
    "earliest_finish_time": STRATEGY_EARLIEST_FINISH,
    "deadline_aware": STRATEGY_DEADLINE_AWARE,
}


def canonical_strategy(name: str) -> str:
    """Resolve a configured strategy name (accOption aliases) to its canonical form."""
    key = str(name).strip().lower()
    if key not in ALIASES:
        raise KeyError(f"unknown initialisation strategy '{name}'; known: {sorted(ALIASES)}")
    return ALIASES[key]


def least_loaded_seed(
    problem: ProblemTensors, congestion: Optional[np.ndarray] = None, *, capacity: Optional[str] = None
) -> np.ndarray:
    """Greedy least-loaded seeding, updating the load as tasks are placed."""
    congestion = (
        congestion if congestion is not None else congestion_vector(problem, CongestionConfig())
    )
    load = problem.work_ahead_mi / np.maximum(1e-9, problem.capacity_mips)
    assignment = np.zeros(problem.n_tasks, dtype=int)
    for i in range(problem.n_tasks):
        score = load + congestion
        score = np.where(problem.available, score, np.inf)
        j = int(np.argmin(score))
        if not np.isfinite(score[j]):  # pragma: no cover - all resources unavailable
            j = int(np.argmin(load))
        assignment[i] = j
        load[j] += problem.mi[i] / max(1.0, problem.capacity_mips[j])
    return assignment


def earliest_finish_seed(problem: ProblemTensors) -> np.ndarray:
    """``argmin_j (WT_ij + ET_ij)`` — the Min-Min style greedy seed."""
    ct = problem.dispatch_time + problem.network_s + problem.exec_s
    ct = np.where(problem.available[None, :], ct, np.inf)
    best = ct.argmin(axis=1)
    no_option = ~np.isfinite(ct[np.arange(problem.n_tasks), best])
    if no_option.any():  # pragma: no cover - defends against an empty platform
        best[no_option] = 0
    return best.astype(int)


def deadline_aware_seed(problem: ProblemTensors) -> np.ndarray:
    """Earliest finish among resources that still meet the deadline."""
    ct = problem.dispatch_time + problem.network_s + problem.exec_s
    ct = np.where(problem.available[None, :], ct, np.inf)
    meets = ct <= problem.deadline[:, None]
    # Where nothing meets the deadline, fall back to the earliest finish.
    masked = np.where(meets, ct, np.inf)
    fallback = masked.min(axis=1)
    best_deadline = masked.argmin(axis=1)
    best_any = ct.argmin(axis=1)
    use_any = ~np.isfinite(fallback)
    result = np.where(use_any, best_any, best_deadline)
    result = np.where(np.isfinite(ct[np.arange(problem.n_tasks), result]), result, 0)
    return result.astype(int)


def random_feasible_seed(problem: ProblemTensors, rng: np.random.Generator) -> np.ndarray:
    """Uniform over the resources that can host each task on its own."""
    mask = feasibility_matrix(problem)
    assignment = np.zeros(problem.n_tasks, dtype=int)
    for i in range(problem.n_tasks):
        options = np.where(mask[i])[0]
        if options.size == 0:
            options = np.where(problem.available)[0]
        assignment[i] = int(options[int(rng.integers(0, options.size))])
    return assignment


def seed(
    strategy: str, problem: ProblemTensors, rng: np.random.Generator
) -> np.ndarray:
    """Build one seeded candidate for the named strategy (aliases accepted)."""
    strategy = canonical_strategy(strategy)
    if strategy == STRATEGY_LEAST_LOADED:
        return least_loaded_seed(problem)
    if strategy == STRATEGY_EARLIEST_FINISH:
        return earliest_finish_seed(problem)
    if strategy == STRATEGY_DEADLINE_AWARE:
        return deadline_aware_seed(problem)
    if strategy == STRATEGY_RANDOM:
        return random_feasible_seed(problem, rng)
    raise KeyError(f"unknown initialisation strategy '{strategy}'")


def initial_population(
    problem: ProblemTensors,
    size: int,
    rng: np.random.Generator,
    *,
    strategies: Sequence[str] = ALL_STRATEGIES,
    random_fill: int = 0,
) -> np.ndarray:
    """Population of ``size`` candidates, cycling through ``strategies``.

    ``random_fill`` extra random candidates are appended (they are part of the population,
    so the total size is honoured by the caller when it charges the budget). With
    ``strategies=(STRATEGY_RANDOM,)`` this degenerates to the ``no_intelligent_init``
    ablation.
    """
    size = max(1, int(size))
    strategies = tuple(strategies) or (STRATEGY_RANDOM,)
    rows: List[np.ndarray] = []
    for index in range(size):
        strategy = strategies[index % len(strategies)]
        rows.append(seed(strategy, problem, rng).copy())
    for _ in range(max(0, int(random_fill))):
        rows.append(random_feasible_seed(problem, rng))
    return np.stack(rows)


def strategy_names(strategies: Sequence[str]) -> Dict[str, str]:
    """Human-readable label used in decision traces."""
    return {f"init_{s}": s for s in strategies}
