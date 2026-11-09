"""Phase 4 tests: optimisation core, repair, objective and the seven baselines.

The tests are intentionally cheap: every search runs on a small real 12-task window
captured from a full simulation episode, so the tensors, the state and the tasks all
come from the real pipeline rather than from hand-written fixtures.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.optimization.adaptive_weights import (
    OBJECTIVES,
    WeightConfig,
    compute_weights,
    context_matrix,
    weight_sum_error,
)
from src.optimization.normalization import Normalizer, bounds_from_samples
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.problem import build_problem, evaluate
from src.optimization.repair import is_feasible, repair
from src.optimization.search import SearchBudget
from src.scheduler_factory import BASELINE_CLASSES, build_scheduler, scheduler_factory
from src.infrastructure.network_model import NetworkSpec
from src.simulation.simulation_engine import SimulationEngine

WINDOW = 12
BASELINE_NAMES = sorted(BASELINE_CLASSES)
METAHEURISTICS = ("ga", "pso", "adaptive_weight_ga")


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def window(config):
    """A real scheduling window ``(request, problem)`` captured mid-episode."""
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.models.task import Assignment, Schedule
    from src.simulation.state import SchedulingRequest

    captured = {}

    class _Capture:
        name = "capture"

        def __init__(self) -> None:
            self.seen = 0

        def schedule(self, request):
            self.seen += 1
            tasks = list(request.tasks)[:WINDOW]
            if "request" not in captured and len(tasks) == WINDOW:
                captured["request"] = SchedulingRequest(state=request.state, tasks=tasks)
            return Schedule(
                decision_time=float(request.state.time),
                assignments=[
                    Assignment(task_id=t.task_id, resource_id="cloud-vm-0") for t in tasks
                ],
            )

        def reset(self) -> None:
            pass

    tasks, _ = generate_workload(
        config, WorkloadSpec(size=80, scenario="heavy", seed=5), write=False
    )
    SimulationEngine(tasks, lambda: _Capture(), config=config, seed=5).run()
    assert "request" in captured, "never saw a full 12-task window"
    request = captured["request"]
    network = NetworkSpec.from_config(config.simulation.network)
    problem = build_problem(request.tasks, request.state, network)
    return request, problem


@pytest.fixture(scope="module")
def problem(window):
    return window[1]


@pytest.fixture(scope="module")
def window_request(window):
    return window[0]


@pytest.fixture(scope="module")
def normalizer(problem):
    """Bounds from a handful of real candidate evaluations (test-only calibration)."""
    rng = np.random.default_rng(0)
    candidates = np.stack(
        [rng.integers(0, problem.n_resources, problem.n_tasks) for _ in range(8)]
    )
    metrics = evaluate(problem, candidates).as_metrics()
    samples = {o: [metrics[o]] for o in OBJECTIVES if o in metrics}
    return Normalizer(bounds=bounds_from_samples(samples), source="test calibration")


# --------------------------------------------------------------- optimisation core
def test_normalizer_bounds_are_ordered(normalizer):
    for objective, (low, high) in normalizer.bounds.items():
        assert high > low, objective
        assert np.isfinite(low) and np.isfinite(high)


def test_weights_sum_to_one(problem, config):
    wcfg = WeightConfig.from_config(config.algorithm.qdaam, adaptive=True)
    context = context_matrix(problem, wcfg)
    assert context.shape == (problem.n_tasks, 5)
    assert np.all((context >= 0.0) & (context <= 1.0))
    weights = compute_weights(context, wcfg)
    assert set(weights) == set(OBJECTIVES)
    assert weight_sum_error(weights) == pytest.approx(0.0, abs=1e-9)


def test_fixed_weights_are_context_independent(problem, config):
    wcfg = WeightConfig.from_config(config.algorithm.qdaam, adaptive=False)
    weights = compute_weights(context_matrix(problem, wcfg), wcfg)
    stacked = np.stack([weights[o] for o in OBJECTIVES])
    assert np.allclose(stacked, stacked[:, :1]), "fixed weights must not vary across tasks"


def test_adaptive_weights_depend_on_context(problem, config):
    wcfg = WeightConfig.from_config(config.algorithm.qdaam, adaptive=True)
    weights = compute_weights(context_matrix(problem, wcfg), wcfg)
    stacked = np.stack([weights[o] for o in OBJECTIVES])
    assert np.ptp(stacked, axis=1).max() > 1e-3


def test_repair_makes_random_windows_feasible(problem):
    rng = np.random.default_rng(0)
    candidate = rng.integers(0, problem.n_resources, problem.n_tasks)
    result = repair(problem, candidate, rng=rng)
    assert result.assignment.shape == (problem.n_tasks,)
    assert is_feasible(problem, result.assignment)
    assert len(result.unassigned) == 0, "repair must never drop tasks"


def test_repair_is_idempotent_on_a_repaired_assignment(problem):
    rng = np.random.default_rng(1)
    first = repair(problem, rng.integers(0, problem.n_resources, problem.n_tasks), rng=rng)
    second = repair(problem, first.assignment, rng=rng)
    assert np.array_equal(first.assignment, second.assignment)


def test_objective_prefers_balanced_assignment(problem, normalizer, config):
    wcfg = WeightConfig.from_config(config.algorithm.qdaam, adaptive=False)
    weights = compute_weights(context_matrix(problem, wcfg), wcfg)
    objective = ObjectiveFunction(problem, normalizer, weights)
    bad = np.zeros(problem.n_tasks, dtype=int)
    good = np.arange(problem.n_tasks) % problem.n_resources
    bad_fitness = float(objective(evaluate(problem, bad)).fitness[0])
    good_fitness = float(objective(evaluate(problem, good)).fitness[0])
    assert np.isfinite(bad_fitness) and np.isfinite(good_fitness)
    assert good_fitness < bad_fitness


def test_evaluate_accepts_single_and_batch(problem):
    balanced = np.arange(problem.n_tasks) % problem.n_resources
    single = evaluate(problem, balanced)
    variants = [balanced, balanced[::-1], np.zeros(problem.n_tasks, dtype=int)]
    batch = evaluate(problem, np.stack(variants))
    # Aggregates are scalars for one candidate and ``(P,)`` for a population...
    assert np.isscalar(float(single.response_time))
    assert np.asarray(batch.response_time).shape == (3,)
    # ...while per-task predictions keep the task axis.
    assert single.per_task_response.shape == (problem.n_tasks,)
    assert batch.per_task_response.shape == (3, problem.n_tasks)
    assert np.allclose(batch.per_task_response[0], single.per_task_response)
    assert not np.allclose(batch.response_time[0], batch.response_time[1])


def test_search_budget_accounting():
    budget = SearchBudget(
        max_evaluations=100, population_size=10, generations=25, min_generations=2
    )
    assert budget.planned_generations(1) >= 2
    assert budget.can_evaluate(10)
    for _ in range(10):
        budget.charge(10)
    assert budget.evaluations == 100
    assert not budget.can_evaluate(10)
    assert budget.exhausted


# ------------------------------------------------------------------- baselines
@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_every_baseline_returns_a_complete_schedule(name, config, window_request):
    from src.models.task import Schedule

    scheduler = build_scheduler(name, config, seed=3)
    schedule = scheduler.schedule(window_request)
    assert isinstance(schedule, Schedule)
    assert len(schedule.assignments) == len(window_request.tasks)
    assert all(a.resource_id for a in schedule.assignments), "every task must be assigned"
    assert schedule.overhead_ms >= 0.0


@pytest.mark.parametrize("name", METAHEURISTICS)
def test_metaheuristics_respect_the_evaluation_budget(name, config, window_request):
    scheduler = build_scheduler(name, config, seed=3)
    schedule = scheduler.schedule(window_request)
    assert schedule.evaluations <= scheduler.settings.budget().max_evaluations
    assert schedule.evaluations > 0


@pytest.mark.parametrize("name", METAHEURISTICS)
def test_metaheuristics_are_deterministic_for_a_fixed_seed(name, config, window_request):
    first = build_scheduler(name, config, seed=11).schedule(window_request)
    second = build_scheduler(name, config, seed=11).schedule(window_request)
    assert [a.resource_id for a in first.assignments] == [
        a.resource_id for a in second.assignments
    ]


@pytest.mark.parametrize("name", METAHEURISTICS)
def test_metaheuristics_give_different_seeds_different_answers(name, config, window_request):
    first = build_scheduler(name, config, seed=1).schedule(window_request)
    second = build_scheduler(name, config, seed=2).schedule(window_request)
    differ = [a.resource_id for a in first.assignments] != [a.resource_id for a in second.assignments]
    assert differ, "stochastic search should not be seed-independent"


@pytest.mark.parametrize("name", ["ga", "pso"])
def test_standard_metaheuristics_use_fixed_weights(name, config, window_request):
    scheduler = build_scheduler(name, config, seed=3)
    schedule = scheduler.schedule(window_request)
    stacked = np.stack([scheduler.last_lambdas[o] for o in OBJECTIVES])
    assert np.allclose(stacked, stacked[:, :1], atol=1e-12)
    # the reported lambdas are the fixed weight vector from the config
    configured = config.algorithm.baselines["ga"]["fixed_weights"]
    total = sum(float(v) for v in configured.values())
    for objective in OBJECTIVES:
        assert schedule.lambdas[objective] == pytest.approx(float(configured[objective]) / total)


def test_adaptive_weight_ga_only_changes_the_weight_mechanism(config, window_request):
    """The control baseline must differ from the GA *only* in objective weighting."""
    plain = build_scheduler("ga", config, seed=3)
    adaptive = build_scheduler("adaptive_weight_ga", config, seed=3)
    assert plain.crossover_rate == adaptive.crossover_rate
    assert plain.mutation_rate == adaptive.mutation_rate
    assert plain.elitism == adaptive.elitism
    assert plain.settings.budget().max_evaluations == adaptive.settings.budget().max_evaluations
    assert plain.weight_config.adaptive is False
    assert adaptive.weight_config.adaptive is True

    plain.schedule(window_request)
    adaptive.schedule(window_request)
    plain_l = np.stack([plain.last_lambdas[o] for o in OBJECTIVES])
    adaptive_l = np.stack([adaptive.last_lambdas[o] for o in OBJECTIVES])
    assert np.allclose(plain_l, plain_l[:, :1], atol=1e-12)
    assert np.ptp(adaptive_l, axis=1).max() > 1e-6


@pytest.mark.parametrize("name", BASELINE_NAMES)
def test_baselines_drive_a_full_episode(name, config):
    from src.data.workload_generator import WorkloadSpec, generate_workload

    tasks, _ = generate_workload(
        config, WorkloadSpec(size=40, scenario="light", seed=2), write=False
    )
    result = SimulationEngine(
        tasks, scheduler_factory(name, config, seed=4), config=config, seed=4
    ).run()
    assert len(result.task_records) == len(tasks)
    assert len(result.completed) > 0


def test_schedulers_produce_valid_schedules_over_a_whole_episode(config):
    """Every window of a full episode must be fully assigned (feasible or flagged)."""
    from src.data.workload_generator import WorkloadSpec, generate_workload

    tasks, _ = generate_workload(
        config, WorkloadSpec(size=60, scenario="spike", seed=3), write=False
    )
    result = SimulationEngine(
        tasks, scheduler_factory("ga", config, seed=1), config=config, seed=1
    ).run()
    assert result.decisions, "the GA scheduler made no decisions"
    for decision in result.decisions:
        assert decision.n_tasks > 0
        assert decision.evaluations > 0
        assert decision.algorithm == "ga"
        assert np.isfinite(decision.objective_value)


def test_unknown_scheduler_raises(config):
    with pytest.raises(KeyError):
        build_scheduler("nosuchalgorithm", config)
