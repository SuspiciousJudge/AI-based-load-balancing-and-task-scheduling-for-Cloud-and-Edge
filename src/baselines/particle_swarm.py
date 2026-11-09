"""Discrete particle swarm optimisation for task-to-resource assignment.

Canonical continuous PSO (Kennedy & Eberhart, 1995) mapped to the discrete assignment
space with the documented ``sigmoid_round`` encoding:

* each particle holds a real-valued position ``y`` of length ``N``;
* the resource of task ``i`` is the index whose one-hot probability is highest, derived
  from ``softmax(y_i)`` (a multi-class sigmoid generalisation);
* velocity update ``v <- w v + c1 r1 (p - y) + c2 r2 (g - y)`` with clamping;
* fixed scalarisation weights, no adaptive mechanisms.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

from src.baselines.common import MetaheuristicScheduler, SchedulerSettings
from src.optimization.adaptive_weights import stable_softmax
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.problem import ProblemTensors, evaluate
from src.optimization.repair import repair
from src.optimization.search import SearchBudget


def _decode(position: np.ndarray, available: np.ndarray) -> np.ndarray:
    """``softmax`` over resources -> assignment (arg-max), restricted to available ones."""
    logits = position
    if available.size and not available.all():
        logits = np.where(available[None, :], logits, -1e9)
    probs = stable_softmax(logits, axis=1)
    return probs.argmax(axis=1).astype(int)


class ParticleSwarmScheduler(MetaheuristicScheduler):
    """Standard PSO with the sigmoid/softmax discrete mapping."""

    name = "pso"

    def __init__(self, settings: SchedulerSettings, *, rng_offset: int = 2) -> None:
        super().__init__(settings, rng_offset=rng_offset)
        baseline = settings.config.algorithm.baselines.get("pso", {})
        self.inertia = float(baseline.get("inertia", 0.72))
        self.cognitive = float(baseline.get("cognitive", 1.49))
        self.social = float(baseline.get("social", 1.49))
        self.velocity_clamp = float(baseline.get("velocity_clamp", 4.0))

    def initial_population(self, problem: ProblemTensors, size: int) -> np.ndarray:
        return self.random_population(problem, size)

    def search(
        self, problem: ProblemTensors, objective: ObjectiveFunction, budget: SearchBudget
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        size = max(4, budget.population_size)
        n, m = problem.n_tasks, problem.n_resources
        available = problem.available

        # Start particles around a mild preference for the least-loaded resources.
        load = problem.work_ahead_mi / np.maximum(1e-9, problem.capacity_mips)
        bias = -load / max(1e-9, float(np.abs(load).max() + 1e-9))
        position = self.rng.normal(loc=bias[None, :], scale=0.5, size=(size, n, m))
        velocity = np.zeros((size, n, m))

        assignment = _decode(position.reshape(size * n, m), available).reshape(size, n)
        assignment, _ = _repair_population(problem, assignment)
        fitness = objective(evaluate(problem, assignment)).fitness
        budget.charge(size)

        personal_best = assignment.copy()
        personal_fitness = fitness.copy()
        g_index = int(np.argmin(fitness))
        global_best = assignment[g_index].copy()
        global_fitness = float(fitness[g_index])
        convergence = [global_fitness]

        for _ in range(budget.generations):
            if not budget.can_evaluate(size):
                break
            r1 = self.rng.random((size, n, 1))
            r2 = self.rng.random((size, n, 1))
            # Targets are one-hot encodings of the personal/global best assignments.
            target_p = np.zeros_like(position)
            np.put_along_axis(target_p, personal_best[:, :, None], 1.0, axis=2)
            target_g = np.zeros_like(position)
            np.put_along_axis(target_g, global_best[None, :, None].repeat(size, axis=0), 1.0, axis=2)

            velocity = (
                self.inertia * velocity
                + self.cognitive * r1 * (target_p - position)
                + self.social * r2 * (target_g - position)
            )
            np.clip(velocity, -self.velocity_clamp, self.velocity_clamp, out=velocity)
            position += velocity

            candidate = _decode(position.reshape(size * n, m), available).reshape(size, n)
            candidate, _ = _repair_population(problem, candidate)
            candidate_fitness = objective(evaluate(problem, candidate)).fitness
            budget.charge(size)
            budget.generations_run += 1

            improved = candidate_fitness < personal_fitness
            personal_best[improved] = candidate[improved]
            personal_fitness[improved] = candidate_fitness[improved]
            best_index = int(np.argmin(personal_fitness))
            if float(personal_fitness[best_index]) < global_fitness - 1e-12:
                global_fitness = float(personal_fitness[best_index])
                global_best = personal_best[best_index].copy()
            convergence.append(global_fitness)

        return global_best, {
            "evaluations": budget.evaluations,
            "generations": budget.generations_run,
            "convergence": convergence,
            "swarm_size": size,
        }


def _repair_population(problem: ProblemTensors, population: np.ndarray):
    repaired = np.empty_like(population, dtype=int)
    logs = []
    for index, candidate in enumerate(population):
        result = repair(problem, candidate)
        repaired[index] = result.assignment
        logs.append(result)
    return repaired, logs
