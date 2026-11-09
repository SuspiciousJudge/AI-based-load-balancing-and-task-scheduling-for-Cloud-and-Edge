"""Event and record types produced by the discrete-event simulator.

Two kinds of objects are stored:

* :class:`EventRecord` — a compact line in the complete event log (arrival, dispatch,
  start, completion, availability change, failure).
* :class:`TaskRecord` — the full per-task outcome used for metrics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class EventType(str, Enum):
    """Event kinds written to the simulator log."""

    ARRIVAL = "arrival"
    DECISION = "decision"
    DISPATCH = "dispatch"
    START = "start"
    COMPLETE = "complete"
    DEADLINE_MISS = "deadline_miss"
    REQUEUE = "requeue"
    RESOURCE_DOWN = "resource_down"
    RESOURCE_UP = "resource_up"
    PREEMPT = "preempt"
    RESERVATION_RELEASED = "reservation_released"
    FAILED = "failed"
    WINDOW_CLOSED = "window_closed"


@dataclass(slots=True)
class EventRecord:
    """One line of the event log."""

    time: float
    event: EventType
    task_id: str = ""
    resource_id: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["event"] = self.event.value
        return data


@dataclass(slots=True)
class TaskRecord:
    """Per-task outcome, the source of every reported metric."""

    task_id: str
    job_id: str
    arrival_time: float
    resource_id: str
    priority: int
    category: str
    mi: float
    memory_mb: float
    deadline: float
    dispatch_time: float = 0.0
    scheduling_time: float = 0.0
    start_time: float = 0.0
    completion_time: float = 0.0
    wait_s: float = 0.0
    network_s: float = 0.0
    exec_s: float = 0.0
    response_s: float = 0.0
    cost: float = 0.0
    energy_j: float = 0.0
    deadline_met: bool = True
    status: str = "pending"
    requeues: int = 0
    predicted_response_s: float = 0.0
    predicted_wait_s: float = 0.0
    utilisation_at_dispatch: float = 0.0
    note: str = ""

    # ---- convenience -----------------------------------------------------
    @property
    def completion_time_abs(self) -> float:
        """Absolute completion time (same as ``completion_time``, named for clarity)."""
        return self.completion_time

    @property
    def slack_at_dispatch(self) -> float:
        """Deadline slack remaining when the task was dispatched (s)."""
        return self.deadline - self.dispatch_time

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_assignment(
        cls,
        *,
        task,
        resource_id: str,
        dispatch_time: float,
        scheduling_time: float,
        predicted_response_s: float = 0.0,
        predicted_wait_s: float = 0.0,
        utilisation_at_dispatch: float = 0.0,
        note: str = "",
    ) -> "TaskRecord":
        """Create a record from a :class:`~src.models.task.Task` and its assignment."""
        return cls(
            task_id=task.task_id,
            job_id=task.job_id,
            arrival_time=task.arrival_time,
            resource_id=resource_id,
            priority=task.priority,
            category=task.category.value,
            mi=task.mi,
            memory_mb=task.memory_mb,
            deadline=task.deadline,
            dispatch_time=dispatch_time,
            scheduling_time=scheduling_time,
            predicted_response_s=predicted_response_s,
            predicted_wait_s=predicted_wait_s,
            utilisation_at_dispatch=utilisation_at_dispatch,
            status="dispatched",
            note=note,
        )


@dataclass(slots=True)
class UtilisationSample:
    """One row of the utilisation time series."""

    time: float
    resource_id: str
    cpu_utilization: float
    memory_utilization: float
    queue_length: int
    in_service: int


@dataclass(slots=True)
class DecisionRecord:
    """One scheduler decision, as observed by the simulator."""

    time: float
    n_tasks: int
    algorithm: str
    overhead_ms: float
    evaluations: int
    budget_exhausted: bool
    objective_value: float = 0.0
    context: Dict[str, float] = field(default_factory=dict)
    lambdas: Dict[str, Dict[str, float]] = field(default_factory=dict)
    trace: Dict[str, Any] = field(default_factory=dict)
    explanation: str = ""
