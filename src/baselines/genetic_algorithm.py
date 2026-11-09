"""Standard genetic algorithm for task-to-resource assignment.

Textbook formulation (``docs/algorithm_design.md`` §7):

* integer chromosome ``x[i] = resource index of task i``;
* binary tournament selection (size from config), single-point crossover,
  uniform integer mutation, elitism of ``elitism`` individuals;
* **fixed** objective weights and no adaptive mechanism of any kind — those belong to
  QDAAM, and adding them here would destroy the comparison.

The only non-standard detail is the evaluation budget, which is shared by all
metaheuristics so that no algorithm gets more fitness evaluations.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from src.baselines.common import MetaheuristicScheduler, SchedulerSettings
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.problem import ProblemTensors, evaluate
from src.optimization.repair import repair
from src.optimization.search import SearchBudget, elite_indices, tournament_select


class GeneticAlgorithmScheduler(MetaheuristicScheduler):
    """Conventional GA with fixed scalarisation weights."""

    name = "ga"

    def __init__(
        self,
        settings: SchedulerSettings,
        *,
        crossover_rate: Optional[float] = None,
        mutation_rate: Optional[float] = None,
        elitism: Optional[int] = None,
        tournament_size: Optional[int] = None,
        adaptive_weights: bool = False,
        rng_offset: int = 0,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(settings, adaptive_weights=adaptive_weights, rng_offset=rng_offset)
        baseline = settings.config.algorithm.baselines.get("ga", {})
        self.crossover_rate = float(
            crossover_rate if crossover_rate is not None else baseline.get("crossover_rate", 0.9)
        )
        self.mutation_rate = float(
            mutation_rate if mutation_rate is not None else baseline.get("mutation_rate", 0.1)
        )
        self.elitism = int(
            elitism if elitism is not None else baseline.get("elitism", 2)
        )
        self.tournament_size = int(
            tournament_size if tournament_size is not None
            else settings.config.algorithm.common["tournament_size"]
        )
        if name:
            self.name = name

    # ---- operators -------------------------------------------------------
    def _tournament(self, fitness: np.ndarray) -> int:
        return tournament_select(fitness, self.tournament_size, self.rng)

    def _crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = parent_a.shape[0]
        if n < 2 or self.rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()
        cut = int(self.rng.integers(1, n))
        child_a = np.concatenate([parent_a[:cut], parent_b[cut:]])
        child_b = np.concatenate([parent_b[:cut], parent_a[cut:]])
        return child_a, child_b

    def _mutate(self, chromosome: np.ndarray, problem: ProblemTensors, weights: Mapping[str, np.ndarray]) -> np.ndarray:
        """Uniform integer mutation on available resources."""
        out = chromosome.copy()
        available = np.where(problem.available)[0]
        if available.size == 0:
            return out
        mask = self.rng.random(out.shape[0]) < self.mutation_rate
        if mask.any():
            out[mask] = self.rng.choice(available, size=int(mask.sum()))
        return out

    # ---- search ----------------------------------------------------------
    def initial_population(self, problem: ProblemTensors, size: int) -> np.ndarray:
        """Random feasible initialisation (standard GA has no intelligent seeding)."""
        return self.random_population(problem, size)

    def search(
        self, problem: ProblemTensors, objective: ObjectiveFunction, budget: SearchBudget
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        population_size = max(4, budget.population_size)
        population = self.initial_population(problem, population_size)
        population, _ = _repair_all(problem, population)
        ev = evaluate(problem, population)
        fitness = objective(ev).fitness
        budget.charge(population_size)

        best_index = int(np.argmin(fitness))
        best = population[best_index].copy()
        best_fitness = float(fitness[best_index])
        convergence = [best_fitness]
        stagnation = 0

        for generation in range(budget.generations):
            if not budget.can_evaluate(population_size):
                break
            order = elite_indices(fitness, self.elitism)
            children = [population[i].copy() for i in order]
            while len(children) < population_size:
                a = population[self._tournament(fitness)]
                b = population[self._tournament(fitness)]
                child_a, child_b = self._crossover(a, b)
                children.append(self._mutate(child_a, problem, {}))
                if len(children) < population_size:
                    children.append(self._mutate(child_b, problem, {}))
            offspring = np.stack(children)
            offspring, _ = _repair_all(problem, offspring)
            off_ev = evaluate(problem, offspring)
            off_fitness = objective(off_ev).fitness
            budget.charge(offspring.shape[0])
            budget.generations_run += 1

            # (mu + lambda) survival with explicit elitism
            combined = np.vstack([population, offspring])
            combined_fitness = np.concatenate([fitness, off_fitness])
            keep = elite_indices(combined_fitness, population_size)
            population = combined[keep]
            fitness = combined_fitness[keep]

            if float(np.min(fitness)) < best_fitness - 1e-12:
                best_fitness = float(np.min(fitness))
                best = population[int(np.argmin(fitness))].copy()
                stagnation = 0
            else:
                stagnation += 1
            convergence.append(best_fitness)

        return best, {
            "evaluations": budget.evaluations,
            "generations": budget.generations_run,
            "convergence": convergence,
            "stagnation": stagnation,
            "population_size": population_size,
        }


class AdaptiveWeightGAScheduler(GeneticAlgorithmScheduler):
    """Same GA search with QDAAM's adaptive objective weights.

    This is the key control for the ablation study: it isolates the effect of adaptive
    weighting from the effect of adaptive search behaviour.
    """

    name = "adaptive_weight_ga"

    def __init__(self, settings: SchedulerSettings, **kwargs) -> None:
        baseline = settings.config.algorithm.baselines.get("adaptive_weight_ga", {})
        super().__init__(
            settings,
            crossover_rate=kwargs.pop("crossover_rate", baseline.get("crossover_rate", 0.9)),
            mutation_rate=kwargs.pop("mutation_rate", baseline.get("mutation_rate", 0.1)),
            elitism=kwargs.pop("elitism", baseline.get("elitism", 2)),
            adaptive_weights=True,
            rng_offset=1,
            **kwargs,
        )
        self.name = "adaptive_weight_ga"


def _repair_all(problem: ProblemTensors, population: np.ndarray):
    """Repair a whole population (returns the repaired array and the logs)."""
    repaired = np.empty_like(population, dtype=int)
    logs = []
    for index, candidate in enumerate(population):
        result = repair(problem, candidate)
        repaired[index] = result.assignment
        logs.append(result)
    return repaired, logs
