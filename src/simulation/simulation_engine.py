"""Discrete-event Cloud–Edge simulation engine (SimPy).

The engine is deliberately thin: it owns the clock, arrival events, window closing,
dispatch bookkeeping, availability changes and metric collection, and delegates all
placement decisions to a :class:`~src.simulation.scheduler_interface.BaseScheduler`.

Timeline of one window starting at ``t``:

1. every task with ``arrival_time <= t + W`` is delivered to the engine;
2. at ``t + W`` the engine builds an immutable :class:`SystemState` and calls the
   scheduler with **all tasks that arrived in the window**;
3. each feasible assignment is dispatched: memory is reserved immediately, the task
   waits for a core (FIFO) on that resource, transfers its payload and executes;
4. tasks the scheduler could not place are retried in the next window
   (``max_requeue_attempts``) and finally recorded as ``failed_no_resource``.

Everything is deterministic for a fixed seed: the only randomness is in availability
jitter, which is disabled by default.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import simpy

from src.config import ConfigBundle, ResourceProfile
from src.infrastructure.energy_model import PowerModel, joules_to_kwh
from src.infrastructure.estimators import utilisation_stats
from src.infrastructure.network_model import NetworkSpec, network_time
from src.infrastructure.resource_manager import ResourceManager, build_resources
from src.models.simulation_event import (
    DecisionRecord,
    EventRecord,
    EventType,
    TaskRecord,
    UtilisationSample,
)
from src.models.task import Resource, ResourceType, Schedule, Task, TaskStatus
from src.simulation.scheduler_interface import BaseScheduler
from src.simulation.state import ResourceState, SchedulingRequest, SystemState

LOGGER = logging.getLogger(__name__)


@dataclass
class EpisodeConfig:
    """Runtime configuration of one episode (all values from ``simulation.yaml``)."""

    window_seconds: float = 1.0
    warmup_seconds: float = 0.0
    horizon_seconds: float = 6 * 3600.0
    max_backlog_seconds: float = 900.0
    max_requeue_attempts: int = 3
    max_no_capacity_retries: int = 120
    enable_queue_capacity: bool = True
    utilisation_sampling_interval_s: float = 5.0
    max_events: int = 3_000_000
    resource_events: List[Dict[str, object]] = field(default_factory=list)
    record_utilisation: bool = True

    @classmethod
    def from_config(
        cls, config: ConfigBundle, *, resource_events: Optional[List[Dict[str, object]]] = None
    ) -> "EpisodeConfig":
        sim = config.simulation
        queueing = sim.queueing
        return cls(
            window_seconds=sim.window_seconds,
            warmup_seconds=sim.warmup_seconds,
            horizon_seconds=sim.max_span_seconds,
            max_backlog_seconds=float(queueing.get("max_backlog_seconds", 900.0)),
            max_requeue_attempts=int(queueing.get("max_requeue_attempts", 3)),
            max_no_capacity_retries=int(queueing.get("max_no_capacity_retries", 120)),
            enable_queue_capacity=bool(queueing.get("enable_queue_capacity", True)),
            utilisation_sampling_interval_s=float(
                sim.metrics.get("utilisation_sampling_interval_s", 5.0)
            ),
            max_events=sim.max_events,
            resource_events=list(resource_events or sim.resource_failure.get("schedule", [])),
        )


@dataclass
class EpisodeResult:
    """Everything one episode produced."""

    algorithm: str
    task_records: List[TaskRecord]
    decisions: List[DecisionRecord]
    events: List[EventRecord]
    utilisation: List[UtilisationSample]
    resource_summary: Dict[str, object]
    config: Dict[str, object]
    wall_clock_s: float = 0.0
    simulated_seconds: float = 0.0

    # ---- convenience -----------------------------------------------------
    @property
    def completed(self) -> List[TaskRecord]:
        return [r for r in self.task_records if r.status in ("completed", "deadline_missed")]

    @property
    def failed(self) -> List[TaskRecord]:
        return [r for r in self.task_records if r.status.startswith("failed")]

    def energy_joules(self) -> float:
        return float(sum(r.energy_j for r in self.task_records))

    def energy_kwh(self) -> float:
        return joules_to_kwh(self.energy_joules())

    def total_cost(self) -> float:
        return float(sum(r.cost for r in self.task_records))

    def makespan(self) -> float:
        if not self.completed:
            return 0.0
        return float(max(r.completion_time for r in self.completed))

    def to_dict(self, *, include_events: bool = False, include_utilisation: bool = True) -> Dict[str, object]:
        """JSON-serialisable summary (full per-task records always included)."""
        payload = {
            "algorithm": self.algorithm,
            "wall_clock_s": self.wall_clock_s,
            "simulated_seconds": self.simulated_seconds,
            "resource_summary": self.resource_summary,
            "config": self.config,
            "tasks": [r.as_dict() for r in self.task_records],
            "decisions": [
                {
                    "time": d.time,
                    "n_tasks": d.n_tasks,
                    "algorithm": d.algorithm,
                    "overhead_ms": d.overhead_ms,
                    "evaluations": d.evaluations,
                    "budget_exhausted": d.budget_exhausted,
                    "objective_value": d.objective_value,
                    "context": d.context,
                    "lambdas": d.lambdas,
                    "trace": d.trace,
                    "explanation": d.explanation,
                }
                for d in self.decisions
            ],
        }
        if include_utilisation:
            payload["utilisation"] = [
                {
                    "time": s.time,
                    "resource_id": s.resource_id,
                    "cpu_utilization": s.cpu_utilization,
                    "memory_utilization": s.memory_utilization,
                    "queue_length": s.queue_length,
                    "in_service": s.in_service,
                }
                for s in self.utilisation
            ]
        if include_events:
            payload["events"] = [e.as_dict() for e in self.events]
        return payload


class SimulationEngine:
    """Runs one workload against one scheduler on one resource profile."""

    def __init__(
        self,
        tasks: Sequence[Task],
        scheduler_factory: Callable[[], BaseScheduler],
        *,
        config: ConfigBundle,
        resource_profile: ResourceProfile | str = "cloud_dominant_8c_2e",
        episode_config: Optional[EpisodeConfig] = None,
        resource_manager: Optional[ResourceManager] = None,
        seed: int = 0,
    ) -> None:
        if not tasks:
            raise ValueError("the simulation needs at least one task")
        self.tasks: List[Task] = sorted(tasks, key=lambda t: (t.arrival_time, t.task_id))
        self.config = config
        self.profile = resource_profile
        self.episode_config = episode_config or EpisodeConfig.from_config(config)
        self.resources = resource_manager or build_resources(config.resources, resource_profile)
        self.network = NetworkSpec.from_config(config.simulation.network)
        self.network.validate()
        self.scheduler_factory = scheduler_factory
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        # SimPy environment; a fixed seed keeps any future stochastic element reproducible.
        self.env = simpy.Environment(initial_time=0.0)
        self.events: List[EventRecord] = []
        self.decisions: List[DecisionRecord] = []
        self.records: Dict[str, TaskRecord] = {}
        self.utilisation: List[UtilisationSample] = []
        self._executors: Dict[str, "ResourceExecutor"] = {}
        self._pending: List[Task] = []
        self._requeues: Dict[str, int] = {}
        self._no_capacity_retries: Dict[str, int] = {}
        self._started = 0
        self._window_index = 0
        self._event_count = 0
        self._energy_series: List[Tuple[float, float]] = []
        self._scheduler: BaseScheduler = scheduler_factory()
        self._stop_event = self.env.event()
        self._power_models = {
            r.resource_id: PowerModel(r.idle_power_watts, r.maximum_power_watts)
            for r in self.resources.resources
        }

    # ---- setup -----------------------------------------------------------
    def _init_executors(self) -> None:
        from src.simulation.execution_engine import ResourceExecutor

        for resource in self.resources.resources:
            self._executors[resource.resource_id] = ResourceExecutor(
                self.env, resource, on_event=self._log
            )

    def _log(self, record: EventRecord) -> None:
        if record.event is EventType.RESERVATION_RELEASED:
            resource = self.resources.by_id(record.resource_id)
            release = float(record.detail.get("memory_mb", 0.0))
            resource.allocated_memory_mb = max(0.0, resource.allocated_memory_mb - release)
        self._event_count += 1
        if self._event_count > self.episode_config.max_events:
            raise RuntimeError(
                f"event budget exceeded ({self.episode_config.max_events}); aborting episode"
            )
        self.events.append(record)

    # ---- main loop -------------------------------------------------------
    def run(self) -> EpisodeResult:
        """Execute the episode and return the collected results."""
        import time as _time

        wall_start = _time.perf_counter()
        self._init_executors()
        self._scheduler.reset()

        # Availability changes scheduled in the scenario.
        for event in self.episode_config.resource_events:
            self.env.process(self._availability_event(event))

        # Utilisation sampler.
        if self.episode_config.record_utilisation:
            self.env.process(self._sampler())

        self.env.process(self._arrival_loop())
        # The episode ends as soon as every arrival has been processed and every resource
        # is idle, so utilisation and energy are averaged over the busy period rather than
        # being diluted by an empty tail. The horizon is a hard safety cap.
        self.env.run(until=self._stop_event)
        self._finalise_open_tasks()

        for executor in self._executors.values():
            executor.finalize()

        wall = _time.perf_counter() - wall_start
        return EpisodeResult(
            algorithm=self._scheduler.name,
            task_records=list(self.records.values()),
            decisions=self.decisions,
            events=self.events,
            utilisation=self.utilisation,
            resource_summary=self.resources.summary(),
            config={
                "window_seconds": self.episode_config.window_seconds,
                "warmup_seconds": self.episode_config.warmup_seconds,
                "horizon_seconds": self.episode_config.horizon_seconds,
                "max_backlog_seconds": self.episode_config.max_backlog_seconds,
                "profile": getattr(self.profile, "name", str(self.profile)),
                "seed": self.seed,
                "network": {
                    "client_uplink_mbps": self.network.client_uplink_mbps,
                    "client_downlink_mbps": self.network.client_downlink_mbps,
                    "cloud_entry_latency_s": self.network.cloud_entry_latency_s,
                    "edge_entry_latency_s": self.network.edge_entry_latency_s,
                },
            },
            wall_clock_s=wall,
            simulated_seconds=float(self.env.now),
        )

    # ---- processes -------------------------------------------------------
    def _arrival_loop(self):
        """Deliver arrivals window by window and trigger one scheduler call per window."""
        window = self.episode_config.window_seconds
        arrivals = list(self.tasks)
        index = 0
        while True:
            self._window_index += 1
            window_end = self._window_index * window
            while index < len(arrivals) and arrivals[index].arrival_time <= window_end + 1e-9:
                task = arrivals[index]
                self._pending.append(task)
                self._log(EventRecord(self.env.now, EventType.ARRIVAL, task.task_id,
                                      detail={"arrival_time": task.arrival_time}))
                index += 1
            yield self.env.timeout(window)
            self._run_window()
            if index >= len(arrivals) and not self._pending and self._all_idle():
                if not self._stop_event.triggered:
                    self._stop_event.succeed()
                break

    def _availability_event(self, spec: Dict[str, object]):
        """Apply a scheduled availability change (spike scenario: a VM goes down)."""
        at = float(spec["time_s"])
        delay = max(0.0, at - self.env.now)
        yield self.env.timeout(delay)
        resource_id = str(spec["resource_id"])
        available = bool(spec["available"])
        resource = self.resources.by_id(resource_id)
        resource.is_available = available
        self._log(
            EventRecord(
                self.env.now,
                EventType.RESOURCE_UP if available else EventType.RESOURCE_DOWN,
                resource_id=resource_id,
            )
        )
        if not available:
            # In-service work is preempted; it is re-queued for the next window so the
            # scheduler sees it again instead of losing it silently.
            executor = self._executors[resource_id]
            affected = [
                r.task_id for r in self.records.values()
                if r.resource_id == resource_id and r.status in ("dispatched", "requeued")
            ]
            executor.stop_all()
            for task_id in affected:
                task = self._task_by_id(task_id)
                record = self.records.get(task_id)
                if task is None or record is None:
                    continue
                resource.allocated_memory_mb = max(
                    0.0, resource.allocated_memory_mb - task.memory_mb
                )
                record.status = "requeued"
                record.note = "resource became unavailable"
                record.requeues += 1
                if task not in self._pending:
                    self._pending.append(task)
                self._log(EventRecord(self.env.now, EventType.REQUEUE, task_id, resource_id,
                                      {"reason": "resource_down"}))

    def _sampler(self):
        """Record utilisation for every resource at a fixed interval."""
        interval = max(1e-3, self.episode_config.utilisation_sampling_interval_s)
        while True:
            yield self.env.timeout(interval)
            for resource_id, executor in self._executors.items():
                snapshot = executor.snapshot()
                self.utilisation.append(
                    UtilisationSample(
                        time=float(self.env.now),
                        resource_id=resource_id,
                        cpu_utilization=float(snapshot["cpu_utilization"]),
                        memory_utilization=float(snapshot["memory_utilization"]),
                        queue_length=int(snapshot["queue_length"]),
                        in_service=int(snapshot["in_service"]),
                    )
                )

    # ---- scheduling ------------------------------------------------------
    def _run_window(self) -> None:
        """Ask the scheduler to place the currently pending tasks."""
        if not self._pending:
            return
        batch = list(self._pending)
        self._pending.clear()
        state = self._build_state()
        request = SchedulingRequest(tasks=batch, state=state, window_index=self._window_index)
        try:
            schedule = self._scheduler.schedule(request)
        except Exception as exc:  # pragma: no cover - defensive, surfaced in logs
            LOGGER.exception("scheduler failed at t=%.2f: %s", self.env.now, exc)
            for task in batch:
                self._fail(task, status=TaskStatus.FAILED_HORIZON,
                           note=f"scheduler error: {exc}")
            return
        self._apply_schedule(schedule, batch, state)
        self.decisions.append(
            DecisionRecord(
                time=float(self.env.now),
                n_tasks=len(batch),
                algorithm=self._scheduler.name,
                overhead_ms=float(schedule.overhead_ms),
                evaluations=int(schedule.evaluations),
                budget_exhausted=bool(schedule.budget_exhausted),
                objective_value=float(schedule.objective_value),
                context=dict(schedule.context),
                lambdas=dict(schedule.lambdas),
                trace=dict(schedule.trace),
                explanation=schedule.explanation,
            )
        )

    def _apply_schedule(
        self, schedule: Schedule, batch: Sequence[Task], state: SystemState
    ) -> None:
        """Dispatch the feasible assignments and queue the rest for a retry."""
        by_id = {t.task_id: t for t in batch}
        seen: set[str] = set()
        for assignment in schedule.assignments:
            task = by_id.get(assignment.task_id)
            if task is None or assignment.task_id in seen:
                continue
            seen.add(assignment.task_id)
            if not assignment.feasible or not assignment.resource_id:
                self._requeue_or_fail(task, assignment.note or "no feasible assignment")
                continue
            resource = self.resources.by_id(assignment.resource_id)
            if not self._can_place(task, resource):
                self._requeue_or_fail(task, f"resource {resource.resource_id} rejected placement")
                continue
            self._dispatch(task, resource, assignment, state)
        # Tasks the scheduler ignored must not disappear silently.
        for task in batch:
            if task.task_id not in seen:
                self._requeue_or_fail(task, "scheduler returned no assignment")
        self._log(EventRecord(self.env.now, EventType.WINDOW_CLOSED,
                              detail={"n_tasks": len(batch),
                                      "n_pending": len(self._pending)}))

    def _estimated_wait(self, resource: Resource) -> float:
        """Queueing estimate for a *fresh* arrival based on the real queue contents.

        Mirrors ``docs/mathematical_model.md`` §5 with ``mi = 0`` (a new task contributes
        no work ahead of itself). The upper bound is the total backlog expressed in
        single-core seconds, which is what a task must wait for on average when C tasks
        share the queue.
        """
        executor = self._executors[resource.resource_id]
        queue = executor.queue
        per_core = queue.per_core_mips
        if per_core <= 0:
            return 0.0
        work_ahead_s = queue.total_work_mi / per_core
        service = queue.service_entries()
        if service:
            earliest_free = min(max(0.0, e.remaining_mi) / per_core for e in service)
            return min(work_ahead_s, earliest_free)
        return work_ahead_s

    def _dispatch(self, task: Task, resource: Resource, assignment, state: SystemState) -> None:
        """Reserve memory and start the SimPy execution process."""
        resource.allocated_memory_mb += task.memory_mb
        node = state.get(resource.resource_id)
        transfer = network_time(
            input_mb=task.input_mb,
            output_mb=task.output_mb,
            node_bandwidth_mbps=resource.bandwidth_mbps,
            resource_type=resource.resource_type.value,
            spec=self.network,
        )["total_s"]
        record = TaskRecord.from_assignment(
            task=task,
            resource_id=resource.resource_id,
            dispatch_time=float(self.env.now),
            scheduling_time=float(self.env.now) - task.arrival_time,
            predicted_response_s=assignment.predicted_response_s,
            predicted_wait_s=assignment.predicted_wait_s,
            utilisation_at_dispatch=node.cpu_utilization if node else 0.0,
            note=assignment.note,
        )
        record.network_s = transfer
        # Queueing delay before dispatch (waiting for a later window / retry). The
        # in-resource wait is added when the task actually starts.
        record.wait_s = float(self.env.now) - task.arrival_time
        estimate_wait = self._estimated_wait(resource)
        record.predicted_wait_s = estimate_wait
        # The scheduler's own prediction is kept when it supplied one; otherwise the
        # engine's estimate is used, so the diagnostic covers every algorithm.
        if record.predicted_response_s <= 0:
            record.predicted_response_s = (
                estimate_wait + transfer + task.mi / resource.per_core_mips
            )
        record.start_time = float("nan")
        record.requeues = self._requeues.get(task.task_id, 0)
        self.records[task.task_id] = record
        self._log(EventRecord(self.env.now, EventType.DISPATCH, task.task_id,
                              resource.resource_id,
                              {"predicted_response_s": assignment.predicted_response_s}))

        executor = self._executors[resource.resource_id]

        def on_start(start_time: float) -> None:
            record.start_time = start_time

        def on_complete(completion: float, exec_s: float, energy: float) -> None:
            record.completion_time = completion
            record.exec_s = exec_s
            record.energy_j = energy
            record.cost = resource.processing_cost_per_second * exec_s
            record.response_s = completion - task.arrival_time
            # Waiting excludes the transfer: the network delay is reported separately as
            # record.network_s, and RT = wait + network + exec by construction.
            if record.start_time == record.start_time:  # not NaN
                record.wait_s = max(0.0, (record.start_time - task.arrival_time) - transfer)
            else:
                record.wait_s = 0.0
            record.deadline_met = completion <= task.deadline
            record.status = "completed" if record.deadline_met else "deadline_missed"
            if not record.deadline_met:
                self._log(EventRecord(completion, EventType.DEADLINE_MISS, task.task_id,
                                      resource.resource_id))

        proc = self.env.process(
            executor.run_task(
                task,
                transfer_s=transfer,
                on_start=on_start,
                on_complete=on_complete,
            )
        )
        executor.track(task.task_id, proc)

    def _can_place(self, task: Task, resource: Resource) -> bool:
        """Feasibility check applied by the simulator (independent of the scheduler)."""
        if not resource.is_available:
            return False
        if task.memory_mb > resource.free_memory_mb + 1e-9:
            return False
        if self.episode_config.enable_queue_capacity:
            executor = self._executors[resource.resource_id]
            if executor.queue.queue_length >= resource.queue_capacity_tasks:
                return False
            if executor.queue.backlog_seconds > self.episode_config.max_backlog_seconds:
                return False
        return True

    def _any_resource_available(self) -> bool:
        """Whether at least one resource is up (used to classify retries)."""
        return any(r.is_available for r in self.resources.resources)

    def _requeue_or_fail(self, task: Task, reason: str) -> None:
        """Retry a task in the next window, or record a permanent failure.

        A retry does **not** consume an attempt while the platform has no available
        resource at all (an outage must not burn a task's retry budget). Failures are
        only declared once the retry budget is exhausted *with capacity present*, or
        once the platform-wide no-capacity retry cap is reached.
        """
        if not self._any_resource_available():
            no_capacity_retries = self._no_capacity_retries.get(task.task_id, 0) + 1
            self._no_capacity_retries[task.task_id] = no_capacity_retries
            if no_capacity_retries <= self.episode_config.max_no_capacity_retries:
                self._pending.append(task)
                self._log(EventRecord(self.env.now, EventType.REQUEUE, task.task_id,
                                      detail={"reason": reason,
                                              "no_capacity_retry": no_capacity_retries}))
                return
            self._fail(task, status=TaskStatus.FAILED_NO_RESOURCE,
                       note=f"{reason} (no resource available for "
                            f"{no_capacity_retries} consecutive windows)")
            return
        attempts = self._requeues.get(task.task_id, 0)
        if attempts < self.episode_config.max_requeue_attempts:
            self._requeues[task.task_id] = attempts + 1
            self._pending.append(task)
            self._log(EventRecord(self.env.now, EventType.REQUEUE, task.task_id,
                                  detail={"reason": reason, "attempt": attempts + 1}))
            record = self.records.get(task.task_id)
            if record is not None:
                record.requeues = attempts + 1
            return
        status = (
            TaskStatus.FAILED_NO_RESOURCE
            if "assignment" in reason or "placement" in reason or "no feasible" in reason
            else TaskStatus.FAILED_REQUEUE_EXHAUSTED
        )
        self._fail(task, status=status, note=reason)

    def _fail(self, task: Task, *, status: TaskStatus, note: str) -> None:
        """Record a task that could not be executed (never dropped silently)."""
        record = self.records.get(task.task_id)
        if record is None:
            record = TaskRecord.from_assignment(
                task=task,
                resource_id="",
                dispatch_time=float(self.env.now),
                scheduling_time=float(self.env.now) - task.arrival_time,
                note=note,
            )
            self.records[task.task_id] = record
        record.status = status.value
        record.note = note
        record.completion_time = float(self.env.now)
        record.deadline_met = False
        self._log(EventRecord(self.env.now, EventType.FAILED, task.task_id, detail={"reason": note}))
        if task in self._pending:
            self._pending.remove(task)

    # ---- state -----------------------------------------------------------
    def _build_state(self) -> SystemState:
        """Immutable snapshot for the scheduler."""
        resources: Dict[str, ResourceState] = {}
        congestion_values: List[float] = []
        for resource in self.resources.resources:
            executor = self._executors[resource.resource_id]
            snapshot = executor.snapshot()
            state = ResourceState(
                resource_id=resource.resource_id,
                resource_type=resource.resource_type.value,
                tier_name=resource.tier_name,
                cpu_capacity_mips=resource.cpu_capacity_mips,
                cpu_cores=resource.cpu_cores,
                memory_capacity_mb=resource.memory_capacity_mb,
                bandwidth_mbps=resource.bandwidth_mbps,
                network_latency_ms=resource.network_latency_ms,
                processing_cost_per_second=resource.processing_cost_per_second,
                idle_power_watts=resource.idle_power_watts,
                maximum_power_watts=resource.maximum_power_watts,
                allocated_mips=float(snapshot["cpu_utilization"]) * resource.cpu_capacity_mips,
                allocated_memory_mb=resource.allocated_memory_mb,
                running_tasks=int(snapshot["in_service"]),
                queue_length=int(snapshot["queue_length"]),
                backlog_seconds=float(snapshot["backlog_seconds"]),
                is_available=resource.is_available,
                queue_capacity_tasks=resource.queue_capacity_tasks,
            )
            resources[resource.resource_id] = state
            congestion_values.append(state.cpu_utilization)
        mean_congestion = float(np.mean(congestion_values)) if congestion_values else 0.0
        return SystemState(
            time=float(self.env.now),
            resources=resources,
            pending_batches=len(self._pending),
            tasks_in_flight=int(sum(e.queue.in_service_count for e in self._executors.values())),
            recent_arrivals=len(self._pending),
            mean_congestion=mean_congestion,
            max_congestion=float(max(congestion_values)) if congestion_values else 0.0,
        )

    # ---- helpers ---------------------------------------------------------
    def _all_idle(self) -> bool:
        return all(e.queue.queue_length == 0 and e.busy_cores == 0 for e in self._executors.values())

    def _task_by_id(self, task_id: str) -> Optional[Task]:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        return None

    def _finalise_open_tasks(self) -> None:
        """Tasks still queued or running when the horizon is reached get a status."""
        for task in self.tasks:
            record = self.records.get(task.task_id)
            if record is None:
                self._fail(task, status=TaskStatus.FAILED_HORIZON,
                           note="not scheduled before the simulation horizon")
                continue
            if record.status in ("dispatched", "requeued", "pending"):
                record.status = TaskStatus.FAILED_HORIZON.value
                record.note = "still queued or running when the horizon was reached"
                record.completion_time = float(self.env.now)
                record.deadline_met = False


def run_episode(
    tasks: Sequence[Task],
    scheduler_factory: Callable[[], BaseScheduler],
    *,
    config: ConfigBundle,
    resource_profile: str = "cloud_dominant_8c_2e",
    episode_config: Optional[EpisodeConfig] = None,
    seed: int = 0,
) -> EpisodeResult:
    """Convenience wrapper: build an engine and run one episode."""
    engine = SimulationEngine(
        tasks,
        scheduler_factory,
        config=config,
        resource_profile=resource_profile,
        episode_config=episode_config,
        seed=seed,
    )
    return engine.run()


def utilisation_timeseries(result: EpisodeResult) -> Dict[str, List[Tuple[float, float]]]:
    """Pivot the utilisation samples into ``{resource_id: [(t, u), ...]}``."""
    series: Dict[str, List[Tuple[float, float]]] = {}
    for sample in result.utilisation:
        series.setdefault(sample.resource_id, []).append((sample.time, sample.cpu_utilization))
    return series


def aggregate_utilisation(result: EpisodeResult) -> Dict[str, float]:
    """Time-average CPU/memory utilisation and the load-imbalance index (§9)."""
    if not result.utilisation:
        return {
            "mean_cpu_utilization": 0.0, "max_cpu_utilization": 0.0,
            "load_imbalance": 0.0, "mean_memory_utilization": 0.0, "overloaded_resource_s": 0.0,
        }
    by_time: Dict[float, List[UtilisationSample]] = {}
    for sample in result.utilisation:
        by_time.setdefault(sample.time, []).append(sample)
    means: List[float] = []
    maxes: List[float] = []
    imbalances: List[float] = []
    memory: List[float] = []
    overloaded = 0
    for _, samples in sorted(by_time.items()):
        cpu = [s.cpu_utilization for s in samples]
        mem = [s.memory_utilization for s in samples]
        mean_cpu = float(np.mean(cpu))
        means.append(mean_cpu)
        maxes.append(float(np.max(cpu)))
        imbalances.append(float(np.sqrt(np.mean((np.array(cpu) - mean_cpu) ** 2))))
        memory.append(float(np.mean(mem)))
        overloaded += int(sum(1 for c in cpu if c > 0.9))
    return {
        "mean_cpu_utilization": float(np.mean(means)),
        "max_cpu_utilization": float(np.mean(maxes)),
        "load_imbalance": float(np.mean(imbalances)),
        "mean_memory_utilization": float(np.mean(memory)),
        "overloaded_resource_s": float(overloaded),
    }
