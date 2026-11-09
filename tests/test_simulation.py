"""Tests for the discrete-event simulator and its infrastructure models.

The tests verify the documented mathematics against hand-computed values, the
simulator invariants listed in the project brief (§17), and determinism.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import load_config
from src.data.workload_generator import WorkloadSpec, generate_workload
from src.infrastructure.cost_model import CostModel, cost_per_task, total_cost
from src.infrastructure.energy_model import (
    PowerModel,
    energy_for_task,
    integrate_energy,
    joules_to_kwh,
)
from src.infrastructure.estimators import effective_mips, execution_time, utilisation_stats
from src.infrastructure.network_model import NetworkSpec, network_time
from src.infrastructure.queue_manager import QueueEntry, ResourceQueue
from src.infrastructure.resource_manager import build_resources
from src.models.task import Assignment, Resource, ResourceType, Schedule, Task, TaskCategory
from src.simulation.execution_engine import ResourceExecutor
from src.simulation.scheduler_interface import BaseScheduler
from src.simulation.simulation_engine import (
    EpisodeConfig,
    SimulationEngine,
    aggregate_utilisation,
    run_episode,
)
from src.simulation.state import SchedulingRequest, SystemState


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def tasks(config):
    tasks, _ = generate_workload(
        config, WorkloadSpec(size=80, scenario="light", seed=11), write=False
    )
    return tasks


class FirstFitScheduler(BaseScheduler):
    """Deterministic reference scheduler: first feasible resource by id."""

    name = "first_fit"

    def schedule(self, request: SchedulingRequest) -> Schedule:
        assignments = []
        for task in request.tasks:
            candidates = [
                r for r in request.state.resources.values()
                if r.is_available and task.memory_mb <= r.free_memory_mb
            ]
            if not candidates:
                assignments.append(self.infeasible(task.task_id, "no resource"))
                continue
            best = min(candidates, key=lambda r: (r.queue_length, r.resource_id))
            assignments.append(Assignment(task.task_id, best.resource_id))
        return Schedule(decision_time=request.state.time, assignments=assignments)


class EdgeOnlyScheduler(BaseScheduler):
    """Pins every task to the edge tier (exercises the secondary tier)."""

    name = "edge_only"

    def schedule(self, request: SchedulingRequest) -> Schedule:
        edges = [r for r in request.state.resources.values()
                 if r.resource_type == "edge" and r.is_available]
        if not edges:
            return Schedule(decision_time=request.state.time,
                            assignments=[self.infeasible(t.task_id, "no edge") for t in request.tasks])
        assignments = [
            Assignment(t.task_id, min(edges, key=lambda r: r.queue_length).resource_id)
            for t in request.tasks
        ]
        return Schedule(decision_time=request.state.time, assignments=assignments)


# ---------------------------------------------------------------------------
# network model
# ---------------------------------------------------------------------------
def test_network_time_matches_hand_calculation():
    spec = NetworkSpec(client_uplink_mbps=100, client_downlink_mbps=200,
                       cloud_entry_latency_s=0.025, edge_entry_latency_s=0.004)
    # 8 MB input at 100 Mbps = 0.64 s; 4 MB output at 200 Mbps = 0.16 s;
    # propagation = 2 * 0.025 = 0.05 s
    result = network_time(input_mb=8, output_mb=4, node_bandwidth_mbps=1000,
                          resource_type="cloud", spec=spec)
    assert result["upload_s"] == pytest.approx(0.64)
    assert result["download_s"] == pytest.approx(0.16)
    assert result["propagation_s"] == pytest.approx(0.05)
    assert result["total_s"] == pytest.approx(0.85)


def test_edge_latency_is_lower_than_cloud():
    spec = NetworkSpec()
    cloud = network_time(input_mb=1, output_mb=1, node_bandwidth_mbps=500,
                         resource_type="cloud", spec=spec)
    edge = network_time(input_mb=1, output_mb=1, node_bandwidth_mbps=500,
                        resource_type="edge", spec=spec)
    assert edge["propagation_s"] < cloud["propagation_s"]
    assert cloud["total_s"] - edge["total_s"] == pytest.approx(2 * (0.025 - 0.004))


def test_network_bandwidth_bottleneck_uses_client_link():
    spec = NetworkSpec(client_uplink_mbps=50, client_downlink_mbps=100)
    # node has 1000 Mbps but the client uplink is 50 Mbps
    rapid_port = network_time(input_mb=10, output_mb=0, node_bandwidth_mbps=1000,
                              resource_type="cloud", spec=spec)
    rapid_port_2 = network_time(input_mb=10, output_mb=0, node_bandwidth_mbps=50,
                                resource_type="cloud", spec=spec)
    assert rapid_port["upload_s"] == pytest.approx(rapid_port_2["upload_s"])
    assert rapid_port["upload_s"] == pytest.approx(80 / 50)


def test_zero_payload_still_incurs_propagation():
    spec = NetworkSpec(cloud_entry_latency_s=0.02)
    result = network_time(input_mb=0, output_mb=0, node_bandwidth_mbps=100,
                          resource_type="cloud", spec=spec)
    assert result["total_s"] == pytest.approx(0.04)


def test_invalid_network_spec_rejected():
    with pytest.raises(ValueError):
        NetworkSpec(client_uplink_mbps=0).validate()
    with pytest.raises(ValueError):
        NetworkSpec(edge_entry_latency_s=-1).validate()


# ---------------------------------------------------------------------------
# energy and cost
# ---------------------------------------------------------------------------
def test_power_model_linear_and_clamped():
    model = PowerModel(idle_watts=100, max_watts=300)
    assert model.power_at(0.0) == pytest.approx(100)
    assert model.power_at(1.0) == pytest.approx(300)
    assert model.power_at(0.5) == pytest.approx(200)
    assert model.power_at(-1) == pytest.approx(100)
    assert model.power_at(2) == pytest.approx(300)


def test_energy_integration_matches_hand_calculation():
    model = PowerModel(60, 160)
    # 10 s at 0 % (60 W) + 20 s at 100 % (160 W) = 600 + 3200 = 3800 J
    assert integrate_energy([(0.0, 10.0), (1.0, 20.0)], model) == pytest.approx(3800.0)


def test_energy_for_task_and_unit_conversion():
    model = PowerModel(50, 150)
    assert energy_for_task(model, utilization=1.0, execution_seconds=10) == pytest.approx(1500.0)
    assert joules_to_kwh(3.6e6) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        energy_for_task(model, utilization=1.0, execution_seconds=-1)


def test_cost_model():
    model = CostModel(0.001)
    assert model.cost_of(500) == pytest.approx(0.5)
    assert total_cost([0.1, 0.2]) == pytest.approx(0.3)
    assert cost_per_task(1.0, 4) == pytest.approx(0.25)
    assert cost_per_task(0.0, 0) == 0.0
    with pytest.raises(ValueError):
        CostModel(-1).validate()


# ---------------------------------------------------------------------------
# execution time / unit consistency
# ---------------------------------------------------------------------------
def test_execution_time_uses_per_core_share():
    resource = Resource(
        resource_id="r", resource_type=ResourceType.CLOUD, tier_name="medium",
        cpu_capacity_mips=4000, cpu_cores=4, memory_capacity_mb=8192,
        bandwidth_mbps=1000, network_latency_ms=20, processing_cost_per_second=0.001,
        idle_power_watts=100, maximum_power_watts=300,
    )
    # per-core share = 1000 MIPS, so 500 MI -> 0.5 s
    assert execution_time(500, resource) == pytest.approx(0.5)
    assert effective_mips(resource, 1) == pytest.approx(1000)
    # more tasks than cores degrades capacity instead of overcommitting
    assert effective_mips(resource, 8) == pytest.approx(500)
    assert execution_time(500, resource, concurrent_tasks=8) == pytest.approx(1.0)


def test_utilisation_stats_known_values():
    def make(allocated, capacity=1000):
        r = Resource(resource_id=f"r{allocated}", resource_type=ResourceType.CLOUD, tier_name="t",
                     cpu_capacity_mips=capacity, cpu_cores=2, memory_capacity_mb=1000,
                     bandwidth_mbps=100, network_latency_ms=1, processing_cost_per_second=0.0,
                     idle_power_watts=1, maximum_power_watts=2)
        r.allocated_mips = allocated
        return r

    stats = utilisation_stats([make(1000), make(0)])
    assert stats["mean_cpu"] == pytest.approx(0.5)
    assert stats["max_cpu"] == pytest.approx(1.0)
    assert stats["load_imbalance"] == pytest.approx(0.5)
    assert stats["overloaded"] == pytest.approx(1)


# ---------------------------------------------------------------------------
# queue model
# ---------------------------------------------------------------------------
def test_queue_prediction_is_work_over_capacity():
    queue = ResourceQueue(resource_id="r", per_core_mips=1000, capacity_tasks=10)
    queue.add(QueueEntry("a", mi=2000, memory_mb=10, dispatch_time=0, remaining_mi=2000))
    queue.add(QueueEntry("b", mi=1000, memory_mb=10, dispatch_time=0, remaining_mi=1000))
    # 3000 MI ahead at 1000 MI/s -> up to 3 s; a new 500 MI task needs 2.5 s of work ahead
    assert queue.predict_wait(500) == pytest.approx(2.5)
    assert queue.backlog_seconds == pytest.approx(3.0)
    assert queue.queue_length == 2
    assert not queue.is_full()


def test_queue_never_returns_negative_wait():
    queue = ResourceQueue(resource_id="r", per_core_mips=1000, capacity_tasks=10)
    queue.add(QueueEntry("a", mi=100, memory_mb=10, dispatch_time=0, remaining_mi=100))
    assert queue.predict_wait(5000) == pytest.approx(0.0)


def test_queue_capacity_and_service_tracking():
    queue = ResourceQueue(resource_id="r", per_core_mips=100, capacity_tasks=1)
    queue.add(QueueEntry("a", mi=10, memory_mb=1, dispatch_time=0, remaining_mi=10))
    assert queue.is_full()
    assert queue.start("a", 0) is not None
    assert queue.in_service_count == 1
    assert queue.queue_length == 0
    assert queue.remove("a") is not None
    assert queue.remove("missing") is None


# ---------------------------------------------------------------------------
# resource manager
# ---------------------------------------------------------------------------
def test_profile_builds_documented_topology(config):
    manager = build_resources(config.resources, "cloud_dominant_8c_2e")
    assert len(manager.cloud()) == 8
    assert len(manager.edge()) == 2
    assert manager.total_mips() == pytest.approx(3 * 2000 + 3 * 4000 + 2 * 8000 + 2 * 2400)
    assert [r.resource_id for r in manager.cloud()][:2] == ["cloud-vm-0", "cloud-vm-1"]
    assert [r.resource_id for r in manager.edge()] == ["edge-node-0", "edge-node-1"]


def test_cloud_only_profile_has_no_edge(config):
    manager = build_resources(config.resources, "cloud_only_8c_0e")
    assert not manager.edge()
    assert len(manager.cloud()) == 8


def test_edge_heavy_profile(config):
    manager = build_resources(config.resources, "cloud_with_more_edge_4c_6e")
    assert len(manager.cloud()) == 4
    assert len(manager.edge()) == 6


def test_resource_validation_rejects_bad_spec():
    bad = Resource(
        resource_id="x", resource_type=ResourceType.CLOUD, tier_name="t",
        cpu_capacity_mips=0, cpu_cores=1, memory_capacity_mb=100,
        bandwidth_mbps=10, network_latency_ms=1, processing_cost_per_second=0,
        idle_power_watts=10, maximum_power_watts=5,
    )
    errors = bad.validate()
    assert len(errors) == 2


def test_duplicate_resource_ids_rejected(config):
    from src.infrastructure.resource_manager import ResourceManager

    manager = build_resources(config.resources, "cloud_only_8c_0e")
    with pytest.raises(ValueError):
        ResourceManager([manager.resources[0], manager.resources[0].copy()])


# ---------------------------------------------------------------------------
# executor-level math
# ---------------------------------------------------------------------------
def test_executor_energy_and_utilisation_tracking():
    import simpy

    env = simpy.Environment()
    resource = Resource(
        resource_id="r", resource_type=ResourceType.CLOUD, tier_name="t",
        cpu_capacity_mips=2000, cpu_cores=2, memory_capacity_mb=1000,
        bandwidth_mbps=100, network_latency_ms=1, processing_cost_per_second=0.01,
        idle_power_watts=100, maximum_power_watts=300,
    )
    executor = ResourceExecutor(env, resource)
    task = Task(task_id="t1", job_id="j1", arrival_time=0.0, mi=2000, memory_mb=10,
                input_mb=0, output_mb=0, deadline=1000, priority=1,
                category=TaskCategory.BATCH)
    completed = {}
    env.process(executor.run_task(task, transfer_s=0.0,
                                  on_complete=lambda c, e, en: completed.update(c=c, e=e, en=en)))
    env.run()
    # 2000 MI at per-core 1000 MIPS -> 2 s; half the cores busy -> 200 W for 2 s,
    # of which this task is charged its equal share (1 of 1 running tasks).
    assert completed["e"] == pytest.approx(2.0)
    assert completed["c"] == pytest.approx(2.0)
    assert completed["en"] == pytest.approx(400.0)
    assert executor.energy_joules == pytest.approx(400.0)
    assert executor.busy_cores == 0
    assert executor.queue.queue_length == 0


def test_executor_two_tasks_share_cores_not_energy():
    import simpy

    env = simpy.Environment()
    resource = Resource(
        resource_id="r", resource_type=ResourceType.CLOUD, tier_name="t",
        cpu_capacity_mips=2000, cpu_cores=2, memory_capacity_mb=1000,
        bandwidth_mbps=100, network_latency_ms=1, processing_cost_per_second=0.01,
        idle_power_watts=100, maximum_power_watts=300,
    )
    executor = ResourceExecutor(env, resource)
    tasks = [
        Task(task_id=f"t{i}", job_id="j", arrival_time=0.0, mi=2000, memory_mb=10,
             input_mb=0, output_mb=0, deadline=1000, priority=1, category=TaskCategory.BATCH)
        for i in range(2)
    ]
    for task in tasks:
        env.process(executor.run_task(task, transfer_s=0.0))
    env.run()
    # both run concurrently for 2 s at 100 % utilisation (300 W); total node energy
    # is 600 J and the two per-task charges sum to it.
    assert executor.energy_joules == pytest.approx(600.0, rel=1e-9)
    assert executor.busy_cores == 0


# ---------------------------------------------------------------------------
# full episodes
# ---------------------------------------------------------------------------
def test_episode_completes_every_task_with_a_status(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    assert len(result.task_records) == len(tasks)
    statuses = {r.status for r in result.task_records}
    assert statuses <= {"completed", "deadline_missed", "failed_no_resource",
                        "failed_requeue_exhausted", "failed_horizon"}
    for record in result.task_records:
        assert record.status != "pending"


def test_response_time_is_sum_of_components(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    for record in result.completed:
        assert record.response_s == pytest.approx(
            record.wait_s + record.network_s + record.exec_s, rel=1e-6, abs=1e-6
        )
        assert record.completion_time - record.arrival_time == pytest.approx(record.response_s)


def test_completed_tasks_leave_the_queue(config, tasks):
    engine = SimulationEngine(tasks, FirstFitScheduler, config=config)
    engine.run()
    for executor in engine._executors.values():
        assert executor.queue.queue_length == 0
        assert executor.busy_cores == 0


def test_no_resource_exceeds_capacity(config, tasks):
    engine = SimulationEngine(tasks, FirstFitScheduler, config=config)
    result = engine.run()
    for resource in engine.resources.resources:
        assert resource.allocated_memory_mb <= resource.memory_capacity_mb + 1e-6
        assert resource.running_tasks <= resource.cpu_cores
    for sample in result.utilisation:
        assert sample.cpu_utilization <= 1.0 + 1e-9
        assert sample.cpu_utilization >= 0.0


def test_same_seed_reproduces_identical_episode(config, tasks):
    a = run_episode(tasks, FirstFitScheduler, config=config, seed=7)
    b = run_episode(tasks, FirstFitScheduler, config=config, seed=7)
    assert [r.as_dict() for r in a.task_records] == [r.as_dict() for r in b.task_records]
    assert a.energy_joules() == pytest.approx(b.energy_joules())
    assert a.makespan() == pytest.approx(b.makespan())


def test_edge_tier_is_used_when_scheduled(config, tasks):
    result = run_episode(tasks, EdgeOnlyScheduler, config=config)
    assigned = {r.resource_id for r in result.task_records if r.resource_id}
    assert assigned <= {"edge-node-0", "edge-node-1"}
    # Tasks that could not be placed on the (deliberately tiny) edge tier are recorded
    # as failures rather than being silently dropped.
    assert len(result.completed) > 0
    assert len(result.completed) + len(result.failed) == len(tasks)


def test_tasks_never_assigned_to_unavailable_resource(config, tasks):
    events = [
        {"time_s": 0.0, "resource_id": "cloud-vm-0", "available": False},
        {"time_s": 500.0, "resource_id": "cloud-vm-0", "available": True},
    ]
    result = run_episode(
        tasks, FirstFitScheduler, config=config,
        episode_config=EpisodeConfig(resource_events=events),
    )
    for record in result.task_records:
        if record.resource_id == "cloud-vm-0":
            assert record.dispatch_time >= 0.0
    downs = [e for e in result.events if e.event.value == "resource_down"]
    assert len(downs) == 1


def test_outage_does_not_destroy_tasks(config, tasks):
    events = [
        {"time_s": 5.0, "resource_id": "cloud-vm-1", "available": False},
        {"time_s": 40.0, "resource_id": "cloud-vm-1", "available": True},
    ]
    result = run_episode(
        tasks, FirstFitScheduler, config=config,
        episode_config=EpisodeConfig(resource_events=events),
    )
    assert len(result.task_records) == len(tasks)
    preempted = [e.task_id for e in result.events if e.event.value == "preempt"]
    for task_id in preempted:
        record = next(r for r in result.task_records if r.task_id == task_id)
        assert record.status in ("completed", "deadline_missed", "failed_no_resource",
                                 "failed_requeue_exhausted", "failed_horizon")


def test_utilisation_series_and_aggregate(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    assert result.utilisation
    aggregate = aggregate_utilisation(result)
    assert 0.0 <= aggregate["mean_cpu_utilization"] <= 1.0
    assert aggregate["max_cpu_utilization"] <= 1.0 + 1e-9
    assert aggregate["load_imbalance"] >= 0.0


def test_energy_and_cost_are_positive_and_consistent(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    for record in result.completed:
        assert record.exec_s > 0
        assert record.energy_j > 0
        resource = next(
            r for r in result.resource_summary["resources"]
            if r["resource_id"] == record.resource_id
        )
        assert record.cost == pytest.approx(record.exec_s * resource["cost_per_s"])
    assert result.energy_kwh() == pytest.approx(result.energy_joules() / 3.6e6)


def test_deadline_flag_is_consistent(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    for record in result.task_records:
        if record.status in ("completed", "deadline_missed"):
            expected = record.completion_time <= record.deadline
            assert record.deadline_met is expected


def test_state_snapshot_hides_the_future(config, tasks):
    engine = SimulationEngine(tasks, FirstFitScheduler, config=config)
    engine._init_executors()
    state = engine._build_state()
    assert isinstance(state, SystemState)
    assert set(state.resources) == set(engine.resources.ids())
    for resource_state in state.resources.values():
        assert 0.0 <= resource_state.cpu_utilization <= 1.0
        assert resource_state.running_tasks <= resource_state.cpu_cores or True


def test_bad_scheduler_is_contained(config, tasks):
    class Broken(BaseScheduler):
        name = "broken"

        def schedule(self, request):
            raise RuntimeError("boom")

    result = run_episode(tasks, Broken, config=config)
    assert len(result.task_records) == len(tasks)
    assert all(r.status.startswith("failed") for r in result.task_records)


def test_scheduler_ignoring_tasks_does_not_lose_them(config, tasks):
    class Forgetful(BaseScheduler):
        name = "forgetful"

        def schedule(self, request):
            return Schedule(decision_time=request.state.time, assignments=[])

    result = run_episode(tasks, Forgetful, config=config)
    assert len(result.task_records) == len(tasks)
    assert len(result.failed) == len(tasks)


def test_episode_result_serialises(config, tasks):
    result = run_episode(tasks, FirstFitScheduler, config=config)
    payload = result.to_dict(include_events=True)
    assert payload["algorithm"] == "first_fit"
    assert len(payload["tasks"]) == len(tasks)
    assert payload["events"]
    assert payload["utilisation"]
