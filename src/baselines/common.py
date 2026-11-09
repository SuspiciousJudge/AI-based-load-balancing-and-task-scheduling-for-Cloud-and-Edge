"""Shared scaffolding for the baseline schedulers.

Two pieces are reused everywhere:

* :class:`MetaheuristicScheduler` — the base class for the population-based baselines
  (GA, PSO, adaptive-weight GA) and, later, QDAAM. It owns the evaluation budget, the
  repair step, elitism and conversion of a chromosome into a :class:`Schedule` with
  per-task predictions and a human-readable explanation.
* :class:`GreedyScheduler` — the base class for the constructive heuristics
  (FCFS, Round Robin, Min-Min, Least Loaded), which place tasks without a search.

Keeping them here guarantees that every algorithm sees the same instance, the same
surrogate, the same repair and the same budget accounting.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from src.config import ConfigBundle
from src.infrastructure.network_model import NetworkSpec
from src.models.task import Assignment, Schedule, Task
from src.optimization.adaptive_weights import AdaptiveWeighter, WeightConfig
from src.optimization.normalization import Normalizer
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.problem import Evaluation, ProblemTensors, build_problem, evaluate
from src.optimization.repair import RepairResult, repair
from src.optimization.search import SearchBudget, elite_indices
from src.simulation.scheduler_interface import BaseScheduler
from src.simulation.state import SchedulingRequest


@dataclass
class SchedulerSettings:
    """Resolved settings shared by all schedulers (from config + episode)."""

    config: ConfigBundle
    seed: int = 0
    normalizer: Normalizer = field(default_factory=Normalizer.from_file)

    @property
    def network(self) -> NetworkSpec:
        return NetworkSpec.from_config(self.config.simulation.network)

    @property
    def common(self) -> Mapping[str, object]:
        return self.config.algorithm.common

    def budget(self) -> SearchBudget:
        common = self.common
        return SearchBudget(
            max_evaluations=int(common["max_fitness_evaluations"]),
            wall_clock_budget_ms=float(common["wall_clock_budget_ms"]),
            population_size=int(common["population_size"]),
            generations=int(common["generations"]),
            min_generations=int(common.get("min_generations", 1)),
        )


class GreedyScheduler(BaseScheduler):
    """Base class for constructive heuristics with per-task predictions."""

    def __init__(self, settings: SchedulerSettings) -> None:
        self.settings = settings
        self._offset = 0

    # -- subclasses implement this ----------------------------------------
    def choose(self, problem: ProblemTensors, task_index: int, taken: np.ndarray) -> int:
        """Return the resource index for one task given the current (partial) assignment."""
        raise NotImplementedError

    def order_tasks(self, problem: ProblemTensors) -> List[int]:
        """Default order: arrival already encoded, tie-break by task index."""
        return list(range(problem.n_tasks))

    # -- shared behaviour --------------------------------------------------
    def schedule(self, request: SchedulingRequest) -> Schedule:
        start = time.perf_counter()
        problem = build_problem(request.tasks, request.state, self.settings.network)
        assignment = np.full(problem.n_tasks, -1, dtype=int)
        for index in self.order_tasks(problem):
            assignment[index] = self.choose(problem, index, assignment)

        repaired = repair(problem, assignment)
        ev = evaluate(problem, repaired.assignment)
        schedule = self._to_schedule(request, problem, repaired, ev)
        schedule.overhead_ms = (time.perf_counter() - start) * 1000.0
        schedule.evaluations = 1
        return schedule

    # -- helpers -----------------------------------------------------------
    def _to_schedule(
        self,
        request: SchedulingRequest,
        problem: ProblemTensors,
        repaired: RepairResult,
        ev: Evaluation,
    ) -> Schedule:
        assignments: List[Assignment] = []
        for index, task in enumerate(request.tasks):
            j = int(repaired.assignment[index])
            resource_id = problem.resource_ids[j]
            assignment = Assignment(
                task_id=task.task_id,
                resource_id=resource_id,
                predicted_wait_s=float(ev.per_task_wait[index]),
                predicted_exec_s=float(ev.per_task_exec[index]),
                predicted_network_s=float(ev.per_task_network[index]),
                predicted_response_s=float(ev.per_task_response[index]),
                predicted_cost=float(ev.per_task_cost[index]),
                predicted_energy_j=float(ev.per_task_energy[index]),
                feasible=index not in set(repaired.unassigned),
                note="" if index not in set(repaired.unassigned) else "no feasible resource",
            )
            assignments.append(assignment)
        return Schedule(
            decision_time=request.state.time,
            assignments=assignments,
            objective_value=float(np.mean(ev.response_time)),
            normalised_objectives={},
            context={},
            trace={"repairs": repaired.log(), "unassigned": len(repaired.unassigned)},
            explanation=self.explain(request, problem, repaired, ev),
        )

    def explain(
        self,
        request: SchedulingRequest,
        problem: ProblemTensors,
        repaired: RepairResult,
        ev: Evaluation,
    ) -> str:
        return (
            f"{self.name}: placed {problem.n_tasks} task(s) with a constructive rule; "
            f"predicted mean response {float(np.mean(ev.per_task_response)):.2f}s, "
            f"{repaired.n_changed} assignment(s) adjusted by repair."
        )


class MetaheuristicScheduler(BaseScheduler):
    """Base class for population-based schedulers (GA, PSO, adaptive-weight GA, QDAAM)."""

    name = "metaheuristic"

    def __init__(
        self,
        settings: SchedulerSettings,
        *,
        adaptive_weights: bool = False,
        weight_overrides: Optional[Mapping[str, object]] = None,
        rng_offset: int = 0,
    ) -> None:
        self.settings = settings
        self.rng = np.random.default_rng(settings.seed + rng_offset)
        config = settings.config.algorithm.qdaam
        overrides = dict(weight_overrides or {})
        if not adaptive_weights:
            # The plain GA/PSO baselines use the *fixed* weights from
            # ``baselines.ga.fixed_weights`` (also used by the fixed-weight ablation),
            # not QDAAM's base priors. They remain strictly positive for the softmax.
            fixed = settings.config.algorithm.baselines.get("ga", {}).get("fixed_weights", {})
            if fixed:
                overrides.setdefault("lambda_base", dict(fixed))
        self.weight_config = WeightConfig.from_config(
            config, adaptive=adaptive_weights, overrides=overrides
        )
        self.weighter = AdaptiveWeighter(self.weight_config)
        self._decision_index = 0
        self.history: List[Dict[str, float]] = []
        #: Per-task objective weights used in the most recent decision (audit/tests).
        self.last_lambdas: Dict[str, np.ndarray] = {}

    # -- subclasses implement this ----------------------------------------
    def search(self, problem: ProblemTensors, objective: ObjectiveFunction, budget: SearchBudget):
        """Return ``(best_assignment, evaluations_used, trace)``."""
        raise NotImplementedError

    # -- shared pipeline ---------------------------------------------------
    def schedule(self, request: SchedulingRequest) -> Schedule:
        start = time.perf_counter()
        problem = build_problem(request.tasks, request.state, self.settings.network)
        weights = self.weighter.weights_for(problem)
        self.last_lambdas = {k: np.asarray(v, dtype=float).copy() for k, v in weights.items()}
        objective = ObjectiveFunction(problem, self.settings.normalizer, weights)

        budget = self.settings.budget()
        budget.generations = budget.planned_generations(problem.n_tasks)
        best_assignment, trace = self.search(problem, objective, budget)
        trace = dict(trace)

        repaired = repair(problem, best_assignment)
        ev = evaluate(problem, repaired.assignment)
        fitness = float(objective(ev).fitness[0])

        schedule = Schedule(
            decision_time=request.state.time,
            assignments=self._assignments(request, problem, repaired, ev),
            lambdas={k: float(np.mean(v)) for k, v in weights.items()},
            objective_value=fitness,
            normalised_objectives={
                k: float(np.mean(v)) for k, v in objective(ev).components.items()
            },
            context=self._context_summary(problem, weights),
            overhead_ms=(time.perf_counter() - start) * 1000.0,
            evaluations=budget.evaluations,
            budget_exhausted=budget.exhausted,
            trace={
                **trace,
                "repairs": repaired.log(),
                "unassigned": len(repaired.unassigned),
                "budget": budget.as_dict(),
                "generations": budget.generations_run,
            },
            explanation=self.explain(request, problem, repaired, ev, weights, trace),
        )
        self.history.append(
            {
                "time": request.state.time,
                "fitness": fitness,
                **schedule.lambdas,
            }
        )
        self._decision_index += 1
        return schedule

    # -- helpers -----------------------------------------------------------
    def _assignments(
        self, request: SchedulingRequest, problem: ProblemTensors,
        repaired: RepairResult, ev: Evaluation,
    ) -> List[Assignment]:
        unassigned = set(repaired.unassigned)
        result: List[Assignment] = []
        for index, task in enumerate(request.tasks):
            j = int(repaired.assignment[index])
            result.append(
                Assignment(
                    task_id=task.task_id,
                    resource_id=problem.resource_ids[j],
                    predicted_wait_s=float(ev.per_task_wait[index]),
                    predicted_exec_s=float(ev.per_task_exec[index]),
                    predicted_network_s=float(ev.per_task_network[index]),
                    predicted_response_s=float(ev.per_task_response[index]),
                    predicted_cost=float(ev.per_task_cost[index]),
                    predicted_energy_j=float(ev.per_task_energy[index]),
                    feasible=index not in unassigned,
                    note="" if index not in unassigned else "no feasible resource",
                )
            )
        return result

    def _context_summary(self, problem: ProblemTensors, weights: Mapping[str, np.ndarray]) -> Dict[str, float]:
        """Context and weight summary stored in the decision record."""
        summary = {f"lambda_{k}": float(np.mean(v)) for k, v in weights.items()}
        return summary

    def explain(
        self,
        request: SchedulingRequest,
        problem: ProblemTensors,
        repaired: RepairResult,
        ev: Evaluation,
        weights: Mapping[str, np.ndarray],
        trace: Mapping[str, object],
    ) -> str:
        mean_rt = float(np.mean(ev.per_task_response))
        sla = float(1.0 - np.mean(ev.per_task_deadline_met))
        return (
            f"{self.name}: evaluated the window with {trace.get('evaluations', '?')} "
            f"candidate(s); predicted mean response {mean_rt:.2f}s, predicted deadline "
            f"miss rate {sla:.1%}; largest weight is "
            f"{max(weights, key=lambda k: float(np.mean(weights[k])))}."
        )

    # -- initialisation helper --------------------------------------------
    def random_population(self, problem: ProblemTensors, size: int) -> np.ndarray:
        """Uniform random assignment over available resources (repair makes it feasible)."""
        available = np.where(problem.available)[0]
        if available.size == 0:
            available = np.arange(problem.n_resources)
        return self.rng.choice(available, size=(size, problem.n_tasks)).astype(int)

    def reset(self) -> None:
        self._decision_index = 0
        self.history.clear()
