"""Phase 5 tests: QDAAM's adaptive mechanisms, ablation wiring and search invariants.

The invariants tested here are the ones promised in ``docs/algorithm_design.md`` §4:

1. ``lambda`` rows are strictly positive and sum to 1;
2. elites are never lost;
3. only repaired candidates can become ``best``;
4. the evaluation budget is respected;
5. an infeasible candidate cannot beat a feasible one;
6. a fixed seed reproduces the decision exactly;
7. every ablation changes *one* mechanism and nothing else.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.config import load_config
from src.optimization.adaptive_search import (
    ExplorationConfig,
    ExplorationController,
    OperatorConfig,
    OperatorSelector,
    clipped_volatility,
    softmax_with_floor,
)
from src.optimization.adaptive_weights import OBJECTIVES
from src.optimization.operators import (
    OPERATOR_CONGESTION,
    OPERATOR_LOCAL,
    OPERATOR_RANDOM,
    OperatorContext,
    apply_operator,
    congestion_mutation,
    local_reassignment,
    random_exploration,
)
from src.optimization.population import (
    ALL_STRATEGIES,
    STRATEGY_DEADLINE_AWARE,
    STRATEGY_EARLIEST_FINISH,
    STRATEGY_LEAST_LOADED,
    STRATEGY_RANDOM,
    deadline_aware_seed,
    earliest_finish_seed,
    initial_population,
    least_loaded_seed,
    seed as build_seed,
)
from src.optimization.problem import build_problem, evaluate
from src.optimization.qdaam import ABLATIONS, QDAAM, QDAAMConfig
from src.optimization.repair import is_feasible
from src.optimization.search import SearchBudget
from src.scheduler_factory import VARIANT_NAMES, build_scheduler
from src.simulation.simulation_engine import SimulationEngine

WINDOW = 12
QDAAM_NAMES = sorted(VARIANT_NAMES.values())


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def window_request(config):
    """A real 12-task window captured mid-episode (same helper shape as Phase 4 tests)."""
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.models.task import Assignment, Schedule
    from src.simulation.state import SchedulingRequest

    captured = {}

    class _Capture:
        name = "capture"

        def schedule(self, request):
            tasks = list(request.tasks)[:WINDOW]
            if "request" not in captured and len(tasks) == WINDOW:
                captured["request"] = SchedulingRequest(state=request.state, tasks=tasks)
            return Schedule(
                decision_time=float(request.state.time),
                assignments=[Assignment(task_id=t.task_id, resource_id="cloud-vm-0") for t in tasks],
            )

        def reset(self) -> None:
            pass

    tasks, _ = generate_workload(config, WorkloadSpec(size=80, scenario="heavy", seed=5), write=False)
    SimulationEngine(tasks, lambda: _Capture(), config=config, seed=5).run()
    return captured["request"]


@pytest.fixture(scope="module")
def problem(window_request, config):
    from src.infrastructure.network_model import NetworkSpec

    network = NetworkSpec.from_config(config.simulation.network)
    return build_problem(window_request.tasks, window_request.state, network)


# --------------------------------------------------------------- search controls
def test_exploration_is_bounded_by_its_band():
    controller = ExplorationController(ExplorationConfig(e_min=0.05, e_max=0.45))
    controller.observe_congestion(1.0)
    controller.observe_workload(np.array([1, 9, 1, 9, 1]))
    for generation in range(0, 40):
        value = controller.probability(generation)
        assert 0.05 - 1e-12 <= value <= 0.45 + 1e-12


def test_exploration_rises_with_stagnation():
    controller = ExplorationController(ExplorationConfig())
    controller.observe_congestion(0.0)
    early = controller.probability(0)
    controller.last_improvement_generation = 0
    late = controller.probability(25)
    assert late > early


def test_exploration_rises_with_congestion_and_volatility():
    calm = ExplorationController(ExplorationConfig())
    calm.observe_congestion(0.0)
    calm.observe_workload(np.array([10, 10, 10]))

    busy = ExplorationController(ExplorationConfig())
    busy.observe_congestion(0.9)
    busy.observe_workload(np.array([2, 20, 3, 18]))

    assert busy.probability(0) > calm.probability(0)


def test_disabled_exploration_is_constant_mean():
    controller = ExplorationController(ExplorationConfig(enabled=False))
    controller.observe_congestion(0.9)
    values = {controller.probability(g) for g in range(10)}
    assert len(values) == 1
    assert values.pop() == pytest.approx(0.25)


def test_clipped_volatility_bounds():
    assert clipped_volatility(np.array([])) == 0.0
    assert clipped_volatility(np.array([5.0])) == 0.0
    assert 0.0 <= clipped_volatility(np.array([1.0, 100.0, 1.0])) <= 1.0


def test_operator_probabilities_respect_the_floor():
    selector = OperatorSelector(OperatorConfig())
    for _ in range(50):
        selector.update("local_reassignment", 0.9)
    probabilities = selector.probabilities()
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert min(probabilities.values()) >= 0.10 - 1e-12


def test_no_operator_is_ever_eliminated():
    selector = OperatorSelector(OperatorConfig(p_min=0.10))
    for _ in range(200):
        selector.update("congestion_mutation", 1.0)
        selector.update("random_exploration", 0.0)
        selector.record()
    for name in selector.config.names:
        path = selector.distribution_path(name)
        assert path.min() >= 0.10 - 1e-12, f"{name} fell below the floor"


def test_selector_rewards_improvement():
    selector = OperatorSelector(OperatorConfig(ema_alpha=0.5, reward_floor=0.01))
    initially_better = selector.scores[OPERATOR_LOCAL]
    selector.update(OPERATOR_LOCAL, 1.0)          # a large relative gain
    selector.update(OPERATOR_CONGESTION, 1e-6)    # a negligible gain
    assert selector.scores[OPERATOR_LOCAL] > selector.scores[OPERATOR_CONGESTION]
    assert selector.scores[OPERATOR_LOCAL] <= 1.0
    assert initially_better == 1.0
    selector.update(OPERATOR_CONGESTION, 0.0)
    assert selector.reward(-5.0) == 0.0


def test_softmax_with_floor_normalises():
    values = softmax_with_floor(np.array([1.0, 1.0, 1.0]), p_min=0.1)
    assert values.sum() == pytest.approx(1.0)
    assert np.allclose(values, 1 / 3)


# ---------------------------------------------------------------------- operators
def test_operators_only_propose_feasible_resources(problem):
    cfg = QDAAMConfig()
    context = OperatorContext.build(problem, cfg.congestion)
    rng = np.random.default_rng(0)
    start = least_loaded_seed(problem)
    for _ in range(30):
        child = apply_operator(OPERATOR_LOCAL, context, start, rng)
        assert child.shape == start.shape
        assert np.all(context.feasible[np.arange(problem.n_tasks), child] | ~context.feasible.any(axis=1))


def test_congestion_mutation_relieves_the_worst_node(problem):
    cfg = QDAAMConfig()
    context = OperatorContext.build(problem, cfg.congestion)
    rng = np.random.default_rng(3)
    worst = int(np.argmax(np.where(problem.available, context.congestion, -np.inf)))
    # Put everything on the most congested node and attempt to relieve it.
    start = np.full(problem.n_tasks, worst, dtype=int)
    child = congestion_mutation(context, start, rng)
    moved = np.sum(child != start)
    assert moved > 0, "congestion mutation should move at least one task off the worst node"


def test_random_exploration_touches_only_a_fraction(problem):
    cfg = QDAAMConfig()
    context = OperatorContext.build(problem, cfg.congestion)
    rng = np.random.default_rng(1)
    start = np.zeros(problem.n_tasks, dtype=int)
    child = random_exploration(context, start, rng, fraction=0.1)
    changed = int(np.sum(child != start))
    assert changed <= max(1, int(np.ceil(0.1 * problem.n_tasks))) + 1


def test_congestion_operator_falls_back_when_disabled(problem):
    cfg = QDAAMConfig()
    context = OperatorContext.build(problem, cfg.congestion, enabled={OPERATOR_CONGESTION: False})
    rng = np.random.default_rng(2)
    start = np.zeros(problem.n_tasks, dtype=int)
    child = apply_operator(OPERATOR_CONGESTION, context, start, rng)
    assert np.sum(child != start) <= 1, "the disabled congestion operator must behave like local search"


# ------------------------------------------------------------------ initialisation
def test_seeding_strategies_produce_full_assignments(problem):
    rng = np.random.default_rng(0)
    for strategy in ALL_STRATEGIES:
        assignment = build_seed(strategy, problem, rng)
        assert assignment.shape == (problem.n_tasks,)
        assert assignment.min() >= 0 and assignment.max() < problem.n_resources


def test_deadline_aware_seed_beats_earliest_finish_on_deadline_hits(problem):
    aware = evaluate(problem, deadline_aware_seed(problem))
    earliest = evaluate(problem, earliest_finish_seed(problem))
    assert np.mean(aware.per_task_deadline_met) >= np.mean(earliest.per_task_deadline_met) - 1e-9


def test_intelligent_population_contains_every_strategy(problem):
    rng = np.random.default_rng(0)
    population = initial_population(problem, 8, rng)
    assert population.shape[0] == 8
    unique_rows = {tuple(row) for row in population}
    assert len(unique_rows) >= 2, "the population must not be a single repeated candidate"


def test_random_only_population_matches_no_intelligent_init(problem):
    rng = np.random.default_rng(0)
    population = initial_population(problem, 6, rng, strategies=(STRATEGY_RANDOM,))
    assert population.shape == (6, problem.n_tasks)


# --------------------------------------------------------------------- QDAAM core
def _objective(problem, config, variant="full"):
    from src.optimization.objective_function import ObjectiveFunction
    from src.optimization.adaptive_weights import WeightConfig, compute_weights, context_matrix
    from src.optimization.normalization import Normalizer

    cfg = QDAAMConfig.from_config({**config.algorithm.qdaam, "ablations": config.algorithm.ablations}, variant=variant)
    wcfg = WeightConfig.from_config(
        {**config.algorithm.qdaam, "ablations": config.algorithm.ablations},
        adaptive=cfg.adaptive_weights,
        overrides=cfg.weight_overrides(),
    )
    weights = compute_weights(context_matrix(problem, wcfg), wcfg)
    return ObjectiveFunction(problem, Normalizer.from_file(), weights), cfg


def test_qdaam_respects_the_evaluation_budget(problem, config):
    objective, cfg = _objective(problem, config)
    budget = SearchBudget(max_evaluations=120, population_size=10, generations=20)
    engine = QDAAM(cfg, np.random.default_rng(0))
    best, trace = engine.search(problem, objective, budget)
    assert budget.evaluations <= 120
    assert trace["evaluations"] == budget.evaluations
    assert trace["generations"] <= 20


def test_qdaam_returns_a_repaired_feasible_candidate(problem, config):
    objective, cfg = _objective(problem, config)
    budget = SearchBudget(max_evaluations=120, population_size=10, generations=10)
    best, _ = QDAAM(cfg, np.random.default_rng(1)).search(problem, objective, budget)
    assert best.shape == (problem.n_tasks,)
    assert is_feasible(problem, best)


def test_qdaam_is_deterministic_for_a_fixed_seed(problem, config):
    objective, cfg = _objective(problem, config)
    results = []
    for _ in range(2):
        budget = SearchBudget(max_evaluations=100, population_size=10, generations=8)
        best, trace = QDAAM(cfg, np.random.default_rng(7)).search(problem, objective, budget)
        results.append((best.tolist(), trace["best_fitness"]))
    assert results[0] == results[1]


def test_qdaam_never_loses_the_best_candidate(problem, config):
    """Elitist survival: best fitness is monotone non-increasing across generations."""
    objective, cfg = _objective(problem, config)
    budget = SearchBudget(max_evaluations=200, population_size=10, generations=15)
    _, trace = QDAAM(cfg, np.random.default_rng(2)).search(problem, objective, budget)
    curve = np.asarray(trace["best_fitness"], dtype=float)
    assert np.all(np.diff(curve) <= 1e-12), "best fitness improved then regressed"


def test_qdaam_telemetry_records_adaptation(problem, config):
    objective, cfg = _objective(problem, config)
    budget = SearchBudget(max_evaluations=200, population_size=10, generations=10)
    _, trace = QDAAM(cfg, np.random.default_rng(3)).search(problem, objective, budget)
    assert len(trace["exploration"]) == len(trace["best_fitness"])
    assert len(trace["exploration"]) >= 2
    assert set(trace["operator_counts"]) <= set(cfg.operators.names)
    assert sum(trace["operator_counts"].values()) > 0
    assert all(0.0 <= e <= 0.45 + 1e-9 for e in trace["exploration"])


# ---------------------------------------------------------------------- ablations
def test_every_ablation_variant_builds(config):
    for variant in ABLATIONS:
        cfg = QDAAMConfig.from_config(
            {**config.algorithm.qdaam, "ablations": config.algorithm.ablations}, variant=variant
        )
        assert cfg.variant == variant


def test_ablations_change_one_mechanism_each(config):
    raw = {**config.algorithm.qdaam, "ablations": config.algorithm.ablations}
    full = QDAAMConfig.from_config(raw, variant="full")

    fixed = QDAAMConfig.from_config(raw, variant="fixed_weights")
    assert fixed.adaptive_weights is False and full.adaptive_weights is True
    assert fixed.exploration == full.exploration and fixed.init_strategies == full.init_strategies

    no_search = QDAAMConfig.from_config(raw, variant="no_search_adapt")
    assert no_search.adaptive_search is False and full.adaptive_search is True
    assert no_search.adaptive_weights == full.adaptive_weights

    no_congestion = QDAAMConfig.from_config(raw, variant="no_congestion")
    assert no_congestion.congestion_operator is False and full.congestion_operator is True
    assert no_congestion.adaptive_search == full.adaptive_search

    no_urgency = QDAAMConfig.from_config(raw, variant="no_urgency")
    assert no_urgency.urgency_in_context is False and full.urgency_in_context is True

    no_init = QDAAMConfig.from_config(raw, variant="no_intelligent_init")
    assert tuple(no_init.init_strategies) == (STRATEGY_RANDOM,)
    assert full.init_strategies == ALL_STRATEGIES


def test_fixed_weights_variant_uses_the_same_prior_as_qdaam(config):
    """The ``fixed_weights`` ablation must change adaptivity, not the base prior."""
    full = build_scheduler("qdaam", config, seed=1)
    fixed = build_scheduler("qdaam_fixed_weights", config, seed=1)
    assert fixed.weight_config.adaptive is False
    assert full.weight_config.adaptive is True
    base_full = np.array([full.weight_config.lambda_base[o] for o in OBJECTIVES])
    base_fixed = np.array([fixed.weight_config.lambda_base[o] for o in OBJECTIVES])
    assert np.allclose(base_full, base_fixed)
    # ...and it must NOT be the GA's fixed vector
    ga = build_scheduler("ga", config, seed=1)
    ga_base = np.array([ga.weight_config.lambda_base[o] for o in OBJECTIVES])
    assert not np.allclose(base_fixed, ga_base)


@pytest.mark.parametrize("name", QDAAM_NAMES)
def test_qdaam_variants_schedule_a_window(name, config, window_request):
    scheduler = build_scheduler(name, config, seed=3)
    schedule = scheduler.schedule(window_request)
    assert len(schedule.assignments) == len(window_request.tasks)
    assert all(a.resource_id for a in schedule.assignments)
    assert schedule.evaluations > 0
    assert schedule.trace["variant"]


@pytest.mark.parametrize("name", QDAAM_NAMES)
def test_qdaam_variants_drive_a_full_episode(name, config):
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.scheduler_factory import scheduler_factory

    tasks, _ = generate_workload(config, WorkloadSpec(size=40, scenario="light", seed=2), write=False)
    result = SimulationEngine(
        tasks, scheduler_factory(name, config, seed=4), config=config, seed=4
    ).run()
    assert len(result.task_records) == len(tasks)
    assert len(result.completed) > 0


def test_qdaam_uses_adaptive_weights_per_task(config, window_request):
    scheduler = build_scheduler("qdaam", config, seed=3)
    scheduler.schedule(window_request)
    stacked = np.stack([scheduler.last_lambdas[o] for o in OBJECTIVES])
    assert np.allclose(stacked.sum(axis=0), 1.0)
    assert stacked.min() > 0.0
    assert np.ptp(stacked, axis=1).max() > 1e-6, "weights must vary with the context"


# --------------------------------------------------- fairness of the search budget
def test_qdaam_spends_the_same_evaluation_budget_as_ga_and_pso(config):
    """Fairness: every metaheuristic must evaluate the same number of candidates.

    The budget is measured in fitness evaluations precisely so that QDAAM's extra
    per-candidate work (operators, repair, selection) cannot buy it extra search.
    """
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.scheduler_factory import scheduler_factory

    tasks, _ = generate_workload(config, WorkloadSpec(size=150, scenario="heavy", seed=3), write=False)
    budgets = {}
    for name in ("ga", "pso", "adaptive_weight_ga", "qdaam"):
        result = SimulationEngine(
            tasks, scheduler_factory(name, config, seed=2), config=config, seed=2
        ).run()
        budgets[name] = [d.evaluations for d in result.decisions]
    reference = budgets["ga"]
    assert budgets["qdaam"] == reference, "QDAAM used a different number of evaluations than the GA"
    assert budgets["pso"] == reference


def test_qdaam_exploration_is_adaptive_while_the_ablation_is_constant(config):
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.scheduler_factory import scheduler_factory

    tasks, _ = generate_workload(config, WorkloadSpec(size=120, scenario="spike", seed=4), write=False)

    def exploration_path(name):
        result = SimulationEngine(
            tasks, scheduler_factory(name, config, seed=4), config=config, seed=4
        ).run()
        return np.concatenate(
            [np.asarray(d.trace["exploration"], dtype=float) for d in result.decisions if d.trace.get("exploration")]
        )

    adaptive = exploration_path("qdaam")
    flat = exploration_path("qdaam_no_search_adapt")
    assert np.ptp(adaptive) > 0.05, "adaptive exploration never moved"
    assert np.ptp(flat) < 1e-12, "the no_search_adapt ablation must pin E"


def test_operator_probabilities_adapt_within_an_episode(config):
    from src.data.workload_generator import WorkloadSpec, generate_workload
    from src.scheduler_factory import scheduler_factory

    tasks, _ = generate_workload(config, WorkloadSpec(size=150, scenario="heavy", seed=5), write=False)
    result = SimulationEngine(
        tasks, scheduler_factory("qdaam", config, seed=5), config=config, seed=5
    ).run()
    snapshots = [
        d.trace["operator_probabilities"][-1] for d in result.decisions if d.trace.get("operator_probabilities")
    ]
    assert len(snapshots) > 3
    for operator in snapshots[0]:
        values = [snapshot[operator] for snapshot in snapshots]
        assert min(values) >= 0.10 - 1e-12, f"{operator} fell below the floor"
        assert max(values) - min(values) > 1e-3, f"{operator} never adapted"
    for snapshot in snapshots:
        assert abs(sum(snapshot.values()) - 1.0) < 1e-9
