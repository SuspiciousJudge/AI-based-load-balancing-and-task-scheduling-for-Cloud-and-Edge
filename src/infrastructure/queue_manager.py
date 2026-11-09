"""Queue state and the fluid waiting-time prediction used by every scheduler.

The simulator owns the *real* queue (a FIFO per resource plus a per-core service
pool). Schedulers cannot look inside the future, so they need an estimate of the wait
a task would experience on each resource. ``docs/mathematical_model.md`` §5 defines it:

    WT_ij = work_ahead_j / per_core_mips
            + max(0, max_remaining_service_j - ET_ij)

The first term is the total work queued *ahead* of a newly dispatched task, expressed
in the capacity a single core can provide. The second term models the fact that a
task starts as soon as a core frees up, so it only has to wait for the *earliest*
completion among the in-service tasks (not the last one). This is a deterministic
fluid approximation of an M/G/C FIFO queue; the simulator later produces the true
waiting time by event ordering, and the prediction error is reported as a diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


@dataclass
class QueueEntry:
    """A task waiting or in service on one resource."""

    task_id: str
    mi: float
    memory_mb: float
    dispatch_time: float
    #: predicted remaining work in MI at ``dispatch_time`` (updated by the simulator)
    remaining_mi: float = 0.0
    #: predicted completion time if it were alone on a core
    estimated_finish: float = 0.0
    in_service: bool = False
    core_index: int = -1


@dataclass
class ResourceQueue:
    """FIFO backlog plus in-service set for one resource."""

    resource_id: str
    per_core_mips: float
    capacity_tasks: int
    entries: List[QueueEntry] = field(default_factory=list)

    # ---- derived state ---------------------------------------------------
    @property
    def queue_length(self) -> int:
        """Number of tasks waiting (not in service)."""
        return sum(1 for e in self.entries if not e.in_service)

    @property
    def in_service_count(self) -> int:
        """Number of tasks currently occupying a core."""
        return sum(1 for e in self.entries if e.in_service)

    @property
    def total_work_mi(self) -> float:
        """Sum of remaining work of every queued or running task."""
        return float(sum(max(0.0, e.remaining_mi) for e in self.entries))

    @property
    def backlog_seconds(self) -> float:
        """Backlog expressed in single-core seconds (used for the capacity check)."""
        if self.per_core_mips <= 0:
            return float("inf")
        return self.total_work_mi / self.per_core_mips

    def is_full(self) -> bool:
        """Whether the queue reached its configured task capacity."""
        return self.queue_length >= self.capacity_tasks

    # ---- mutation --------------------------------------------------------
    def add(self, entry: QueueEntry) -> None:
        """Append a waiting task (dispatch order is FIFO)."""
        self.entries.append(entry)

    def start(self, task_id: str, core_index: int) -> Optional[QueueEntry]:
        """Mark a waiting task as in service on a core."""
        for entry in self.entries:
            if entry.task_id == task_id and not entry.in_service:
                entry.in_service = True
                entry.core_index = core_index
                return entry
        return None

    def remove(self, task_id: str) -> Optional[QueueEntry]:
        """Remove a task from the queue (completed, cancelled or deassigned)."""
        for index, entry in enumerate(self.entries):
            if entry.task_id == task_id:
                return self.entries.pop(index)
        return None

    def get(self, task_id: str) -> Optional[QueueEntry]:
        """Look up a queue entry."""
        for entry in self.entries:
            if entry.task_id == task_id:
                return entry
        return None

    def waiting_entries(self) -> List[QueueEntry]:
        """Waiting tasks in FIFO order."""
        return [e for e in self.entries if not e.in_service]

    def service_entries(self) -> List[QueueEntry]:
        """Tasks currently in service."""
        return [e for e in self.entries if e.in_service]

    # ---- prediction ------------------------------------------------------
    def predict_wait(self, mi: float, per_core_mips: Optional[float] = None) -> float:
        """Estimated queueing delay (s) for a task of ``mi`` million instructions."""
        mips = self.per_core_mips if per_core_mips is None else per_core_mips
        if mips <= 0:
            return float("inf")
        work_ahead_s = self.total_work_mi / mips
        service = self.service_entries()
        if service:
            earliest_free = min(
                max(0.0, e.remaining_mi) / mips for e in service
            )
            # A core frees after the earliest in-service completion; the new task may
            # still have to wait only for that, not for the deepest backlog.
            natural = max(0.0, earliest_free - mi / mips)
            return min(work_ahead_s, natural + max(0.0, work_ahead_s - mi / mips))
        return max(0.0, work_ahead_s - mi / mips)

    def snapshot(self) -> Dict[str, float]:
        """Small dict used in scheduler traces."""
        return {
            "queue_length": float(self.queue_length),
            "in_service": float(self.in_service_count),
            "work_ahead_mi": self.total_work_mi,
            "backlog_seconds": self.backlog_seconds,
        }


def aggregate_queue_stats(queues: Iterable[ResourceQueue]) -> Dict[str, float]:
    """System-level queue statistics."""
    queues = list(queues)
    if not queues:
        return {"queue_length": 0.0, "in_service": 0.0, "work_ahead_mi": 0.0, "backlog_seconds": 0.0}
    return {
        "queue_length": float(sum(q.queue_length for q in queues)),
        "in_service": float(sum(q.in_service_count for q in queues)),
        "work_ahead_mi": float(sum(q.total_work_mi for q in queues)),
        "backlog_seconds": float(sum(q.backlog_seconds for q in queues)),
    }
