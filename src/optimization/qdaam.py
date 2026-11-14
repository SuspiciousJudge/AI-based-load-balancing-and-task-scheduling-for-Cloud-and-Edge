"""QDAAM — Queue- and Deadline-Aware Adaptive Metaheuristic.

The orchestration layer: it owns the main loop of ``docs/algorithm_design.md`` §4 and
nothing else. Every numerical component lives in its own module
(``adaptive_weights``, ``adaptive_search``, ``operators``, ``population``, ``repair``), so
each mechanism can be disabled independently for the ablation study.

Main loop (per scheduling window)::

    Z    <- context(i, state)                    # 5 features per task
    Lam  <- adaptive_weights(Z)                  # rows positive, sum to 1
    P0   <- intelligent_init(tasks, state)       # 4 strategies + random
    P    <- repair_all(P0) ; score with F(., Lam)
    for g in 1..G while budget allows:
        E    <- exploration(stagnation, volatility, congestion)
        for each offspring:
            op    <- operator_selector.sample()  (E overrides with random_exploration)
            child <- op(parents) ; repair ; score
            selector.update(op, relative_gain)
        P   <- elitist survival of P + children
        stag <- 0 if best improved else stag + 1
    return best(P)

The invariants promised by the design doc are tested in ``tests/test_qdaam.py``:
elites are never lost, only repaired candidates can become ``best``, the budget is
respected, infeasible candidates cannot beat feasible ones, and a fixed seed reproduces
the decision exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.optimization.adaptive_search import (
    ExplorationConfig,
    ExplorationController,
    OperatorConfig,
    OperatorSelector,
)
from src.optimization.congestion_model import CongestionConfig, system_congestion
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.operators import (
    OPERATOR_CONGESTION,
    OPERATOR_LOCAL,
    OPERATOR_RANDOM,
    OperatorContext,
    apply_operator,
)
from src.optimization.population import ALL_STRATEGIES, canonical_strategy, initial_population
from src.optimization.problem import ProblemTensors, evaluate
from src.optimization.repair import repair
from src.optimization.search import SearchBudget, elite_indices, tournament_select

#: Ablation variants of ``docs/algorithm_design.md`` §8.
ABLATIONS = (
    "full",
    "fixed_weights",
    "no_search_adapt",
    "no_congestion",
    "no_urgency",
    "no_intelligent_init",
)


@dataclass(frozen=True)
class QDAAMConfig:
    """Resolved configuration of one QDAAM variant."""

    variant: str = "full"
    #: Initialisation strategies used to seed the population.
    init_strategies: Sequence[str] = ALL_STRATEGIES
    #: Extra random candidates appended to the initial population (diversity).
    random_fill: int = 2
    adaptive_weights: bool = True
    adaptive_search: bool = True
    congestion_operator: bool = True
    urgency_in_context: bool = True
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    operators: OperatorConfig = field(default_factory=OperatorConfig)
    congestion: CongestionConfig = field(default_factory=CongestionConfig)

    @classmethod
    def from_config(
        cls, algorithm_raw: Mapping[str, object], variant: str = "full"
    ) -> "QDAAMConfig":
        """Build a variant from the ``qdaam`` + ``ablations`` sections of ``algorithm.yaml``."""
        if variant not in ABLATIONS:
            raise KeyError(f"unknown ablation variant '{variant}'; known: {ABLATIONS}")
        raw = algorithm_raw or {}
        ablation = (raw.get("ablations", {}) or {}).get(variant, {}) or {}
        exploration_raw = dict(raw.get("exploration", {}) or {})
        operators_raw = dict(raw.get("operators", {}) or {})
        congestion_raw = dict(raw.get("congestion", {}) or {})

        no_search_adapt = bool(ablation.get("disable_exploration_adaptation", False)) or bool(
            ablation.get("disable_operator_adaptation", False)
        )
        strategies = tuple(
            canonical_strategy(name) for name in ablation.get("init_strategies", ALL_STRATEGIES)
        )

        return cls(
            variant=variant,
            init_strategies=strategies,
            random_fill=int(ablation.get("random_fill", 2)),
            adaptive_weights=not bool(ablation.get("disable_adaptive_weights", False)),
            adaptive_search=not no_search_adapt,
            congestion_operator=not bool(ablation.get("disable_congestion_mutation", False)),
            urgency_in_context=not bool(ablation.get("disable_urgency_context", False)),
            exploration=ExplorationConfig.from_config(
                exploration_raw, enabled=not no_search_adapt
            ),
            operators=OperatorConfig.from_config(operators_raw),
            congestion=CongestionConfig(
                alpha_cpu=float(congestion_raw.get("alpha_cpu", 0.6)),
                queue_reference_tasks=float(congestion_raw.get("queue_reference_tasks", 32.0)),
                ema_decay=float(congestion_raw.get("ema_decay", 0.7)),
            ),
        )

    def weight_overrides(self) -> Dict[str, object]:
        """Overrides handed to :meth:`WeightConfig.from_config` for this variant."""
        overrides: Dict[str, object] = {
            "disable_urgency_context": not self.urgency_in_context,
        }
        return overrides


@dataclass
class SearchTelemetry:
    """Per-generation trace of the adaptive mechanisms (feeds the dashboard)."""

    exploration: List[float] = field(default_factory=list)
    best_fitness: List[float] = field(default_factory=list)
    diversity: List[float] = field(default_factory=list)
    operator_probabilities: List[Dict[str, float]] = field(default_factory=list)
    operator_counts: Dict[str, int] = field(default_factory=dict)
    operator_scores: Dict[str, float] = field(default_factory=dict)
    generations: int = 0
    evaluations: int = 0
    repairs: int = 0
    stagnation_final: int = 0
    volatility: float = 0.0
    congestion: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "exploration": self.exploration,
            "best_fitness": self.best_fitness,
            "diversity": self.diversity,
            "operator_probabilities": self.operator_probabilities,
            "operator_counts": dict(self.operator_counts),
            "operator_scores": dict(self.operator_scores),
            "generations": self.generations,
            "evaluations": self.evaluations,
            "repairs": self.repairs,
            "stagnation_final": self.stagnation_final,
            "volatility": self.volatility,
            "congestion": self.congestion,
        }


def _repair_all(problem: ProblemTensors, population: np.ndarray, rng: np.random.Generator):
    repaired = np.empty_like(population, dtype=int)
    changed = 0
    for index, candidate in enumerate(population):
        result = repair(problem, candidate, rng=rng)
        repaired[index] = result.assignment
        changed += result.n_changed
    return repaired, changed


def _diversity(population: np.ndarray) -> float:
    """Population diversity in ``[0, 1]`` (0 = every candidate identical).

    Reported per generation as a diagnostic. Defined as the mean, over tasks, of the
    *normalised entropy* of the resource choices: it is 1 when each task's choices are
    spread evenly over the resources and 0 when the whole population agrees. This is
    O(P·N) vectorised instead of the O(P²·N) all-pairs Hamming distance, which dominated
    the runtime of an early version (measured with ``cProfile``).
    """
    population = np.asarray(population)
    if population.ndim != 2 or population.shape[0] < 2:
        return 0.0
    n_resources = max(2, int(population.max()) + 1)
    counts = np.stack(
        [np.bincount(row, minlength=n_resources).astype(float) for row in population]
    )
    probabilities = counts / population.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.where(probabilities > 0, probabilities * np.log(probabilities), 0.0)
    return float(np.clip(entropy.sum(axis=1).mean() / np.log(n_resources), 0.0, 1.0))


class QDAAM:
    """The proposed scheduler's search engine (scheduler plug-in lives in ``src/schedulers``)."""

    def __init__(
        self,
        config: QDAAMConfig,
        rng: np.random.Generator,
        *,
        arrival_history: Optional[Sequence[float]] = None,
    ) -> None:
        self.config = config
        self.rng = rng
        self.arrival_history = list(arrival_history or [])
        self.telemetry = SearchTelemetry()
        # Operator scores are an EWMA *across the episode*: a scheduling window contains
        # only ~25 generations and typically one genuine improvement, which is far too
        # little evidence to learn from per window. Scores therefore persist across
        # decisions and are reset with ``reset()`` at episode start, so a decision is
        # still a deterministic function of (seed, history). No operator is ever
        # eliminated because the p_min floor applies to every decision.
        self.selector = OperatorSelector(config.operators)
        self.exploration_history: List[float] = []

    def reset(self) -> None:
        """Clear all episode-level adaptation state (called at episode start)."""
        self.selector = OperatorSelector(self.config.operators)
        self.telemetry = SearchTelemetry()
        self.exploration_history.clear()
        self.arrival_history.clear()

    # -- search ------------------------------------------------------------
    def search(
        self,
        problem: ProblemTensors,
        objective: ObjectiveFunction,
        budget: SearchBudget,
        *,
        context: Optional[np.ndarray] = None,
        system_congestion_value: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """Run the adaptive metaheuristic; return the best (repaired) assignment."""
        cfg = self.config
        population_size = max(4, budget.population_size)
        context_ops = OperatorContext.build(
            problem,
            cfg.congestion,
            enabled={OPERATOR_CONGESTION: cfg.congestion_operator},
        )
        congestion = (
            float(system_congestion_value)
            if system_congestion_value is not None
            else system_congestion(problem, cfg.congestion)["mean"]
        )

        exploration = ExplorationController(cfg.exploration)
        if self.arrival_history:
            exploration.observe_workload(np.asarray(self.arrival_history, dtype=float))
        exploration.observe_congestion(congestion)
        selector = self.selector
        selector.history.clear()   # the trace records this decision's path only

        # ---- initialisation ---------------------------------------------
        population = initial_population(
            problem,
            population_size,
            self.rng,
            strategies=cfg.init_strategies,
            random_fill=cfg.random_fill,
        )
        if population.shape[0] > population_size:
            population = population[:population_size]
        population, repairs = _repair_all(problem, population, self.rng)
        fitness = objective(evaluate(problem, population)).fitness
        budget.charge(population.shape[0])

        best_index = int(np.argmin(fitness))
        best = population[best_index].copy()
        best_fitness = float(fitness[best_index])
        exploration.best_fitness = best_fitness

        self.telemetry = SearchTelemetry(
            exploration=[exploration.probability(0)],
            best_fitness=[best_fitness],
            diversity=[_diversity(population)],
            volatility=exploration.volatility,
            congestion=exploration.congestion,
            repairs=repairs,
        )

        # ---- generations -------------------------------------------------
        for generation in range(1, budget.generations + 1):
            if not budget.can_evaluate(population_size):
                break
            p_explore = exploration.probability(generation)
            incumbent = float(np.min(fitness))

            children: List[np.ndarray] = []
            labels: List[str] = []
            parent_fitness: List[float] = []
            # Elites are guaranteed survival but are *not* counted against the budget:
            # they are already-scored copies. QDAAM therefore evaluates exactly
            # ``population_size`` new candidates per generation — the same number the
            # GA/PSO baselines evaluate — so no algorithm gets extra evaluations.
            elite_count = max(1, int(round(0.1 * population_size)))
            elite_rows = [population[i].copy() for i in elite_indices(fitness, elite_count)]
            elite_fitness = np.array(
                [float(fitness[i]) for i in elite_indices(fitness, elite_count)], dtype=float
            )

            while len(children) < population_size and budget.can_evaluate(1):
                parent_index = tournament_select(fitness, 3, self.rng)
                parent = population[parent_index]

                if self.rng.random() < p_explore:
                    operator = OPERATOR_RANDOM
                elif cfg.adaptive_search:
                    operator = cfg.operators.names[selector.choose_index(self.rng)]
                else:
                    operator = cfg.operators.names[int(self.rng.integers(0, len(cfg.operators.names)))]

                child = apply_operator(operator, context_ops, parent, self.rng)
                child = repair(
                    problem, child, rng=self.rng, feasible=context_ops.feasible
                ).assignment
                children.append(child)
                labels.append(operator)
                parent_fitness.append(float(fitness[parent_index]))

            if not children:
                break  # budget exhausted before any offspring could be generated
            offspring = np.stack(children)
            # One vectorised evaluation for the whole batch (same shorthand the GA uses).
            scores = np.atleast_1d(objective(evaluate(problem, offspring)).fitness).astype(float)
            budget.charge(offspring.shape[0])

            # ---- adaptive operator selection credit --------------------------
            # ``dF_o`` = improvement of operator o's best child over the incumbent
            # best before this generation, relative to the incumbent's magnitude
            # (mathematical_model.md §11). Aggregating per generation is what gives a
            # low-fitness generation a usable signal: an operator is credited only when
            # it actually produced a better schedule, and every operator that ran is
            # updated, with 0 for a generation without improvement.
            if cfg.adaptive_search:
                parent_scores = np.asarray(parent_fitness, dtype=float)
                population_mean = float(np.mean(fitness))
                scale = max(1e-9, abs(population_mean))
                generation_gains: Dict[str, float] = {}
                for operator in dict.fromkeys(labels):
                    if operator == "elite" or operator not in selector.scores:
                        continue
                    index = [i for i, lab in enumerate(labels) if lab == operator]
                    if not index:  # pragma: no cover - defensive
                        continue
                    children_of_op = scores[index]
                    # (a) did the operator's children beat the incumbent best?
                    incumbent_gain = (incumbent - float(np.min(children_of_op))) / max(1e-9, abs(incumbent))
                    # (b) did they beat the parents they were applied to?
                    improvement = parent_scores[index] - children_of_op
                    parent_gain = float(np.mean(improvement)) / max(1e-9, abs(incumbent))
                    # (c) quality: how much better than the population the operator's best
                    # child is. This is the only term that carries information in the
                    # many generations where nothing beats the incumbent, and without it
                    # the EWMA decays to zero and the selector stops discriminating.
                    quality_gain = (population_mean - float(np.min(children_of_op))) / scale
                    generation_gains[operator] = max(
                        0.0, incumbent_gain, parent_gain, quality_gain
                    )
                if generation_gains:
                    selector.update_batch(generation_gains)

            # Elitist survival: keep the best N of parents + children.
            combined = np.vstack([population, offspring, np.stack(elite_rows)])
            combined_fitness = np.concatenate([fitness, scores, elite_fitness])
            keep = elite_indices(combined_fitness, population_size)
            population = combined[keep]
            fitness = combined_fitness[keep]

            generation_best = float(np.min(fitness))
            improved = generation_best < best_fitness - 1e-12
            if improved:
                best_fitness = generation_best
                best = population[int(np.argmin(fitness))].copy()
            exploration.update(generation, generation_best)
            exploration.record(generation, p_explore, improved)
            selector.record()
            budget.generations_run += 1

            self.telemetry.exploration.append(float(p_explore))
            self.telemetry.best_fitness.append(best_fitness)
            self.telemetry.diversity.append(_diversity(population))
            if generation % 5 == 0 or generation == budget.generations:
                # Sampling the operator distribution is only a diagnostic; recording it
                # every generation was measurable overhead in the online scheduler.
                self.telemetry.operator_probabilities.append(selector.probabilities())
            self.telemetry.generations = generation

        self.telemetry.evaluations = budget.evaluations
        self.telemetry.operator_counts = dict(selector.counts)
        self.exploration_history.extend(self.telemetry.exploration)
        self.telemetry.operator_scores = dict(selector.scores)
        self.telemetry.stagnation_final = exploration.stagnated_generations
        self.telemetry.volatility = exploration.volatility
        self.telemetry.congestion = exploration.congestion

        trace = {
            **self.telemetry.as_dict(),
            "variant": cfg.variant,
            "budget": budget.as_dict(),
            "init_strategies": list(cfg.init_strategies),
        }
        return best, trace
