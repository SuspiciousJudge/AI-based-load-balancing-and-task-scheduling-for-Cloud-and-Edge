"""Per-resource execution model.

Each resource is a pool of ``cpu_cores`` identical cores served FIFO. A dispatched task
first spends its network time (upload + propagation + download is modelled as a single
pre-execution transfer, ``docs/mathematical_model.md`` §4), then occupies a core for
``ET = MI / (MIPS_j / C_j)``. Multiple tasks may run concurrently, each on its own core;
a task never shares a core while a free core exists, which is what the schedulers assume.

The module owns the *true* per-resource accounting:

* reservations (memory held for queued + running tasks),
* current allocated MIPS (busy cores × per-core share) so utilisation is a real number,
* energy integrated over piecewise-constant utilisation intervals,
* a complete per-task timing record.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import simpy

from src.infrastructure.energy_model import PowerModel
from src.infrastructure.queue_manager import QueueEntry, ResourceQueue
from src.models.simulation_event import EventRecord, EventType
from src.models.task import Resource, Task


@dataclass
class ExecutionResult:
    """Timing and resource accounting produced by one task execution."""

    task_id: str
    resource_id: str
    transfer_s: float
    exec_s: float
    start_time: float
    completion_time: float
    energy_j: float
    cost: float
    core_index: int
    preempted: bool = False


class ResourceExecutor:
    """Executes tasks on one simulated resource using SimPy."""

    def __init__(
        self,
        env: simpy.Environment,
        resource: Resource,
        *,
        on_event: Callable[[EventRecord], None] | None = None,
    ) -> None:
        self.env = env
        self.resource = resource
        self.cores = simpy.Resource(env, capacity=max(1, resource.cpu_cores))
        self.power = PowerModel(resource.idle_power_watts, resource.maximum_power_watts)
        self.queue = ResourceQueue(
            resource_id=resource.resource_id,
            per_core_mips=resource.per_core_mips,
            capacity_tasks=resource.queue_capacity_tasks,
        )
        self._on_event = on_event
        # ---- accounting --------------------------------------------------
        self.busy_cores = 0
        self.energy_joules = 0.0
        self.executed_tasks = 0
        self._last_energy_time = 0.0
        self._interrupted = False
        self._running: Dict[str, object] = {}
        self._intervals: List[Tuple[float, float, float]] = []  # (t0, t1, utilisation)

    # ---- utilisation / energy -------------------------------------------
    @property
    def utilisation(self) -> float:
        """Current CPU utilisation = busy cores × per-core share / capacity."""
        if self.resource.cpu_capacity_mips <= 0:
            return 0.0
        return min(1.0, (self.busy_cores * self.resource.per_core_mips) / self.resource.cpu_capacity_mips)

    def _sync_energy(self, up_to: Optional[float] = None) -> None:
        """Integrate energy for the interval since the last accounting point."""
        now = self.env.now if up_to is None else up_to
        if now > self._last_energy_time:
            utilisation = self.busy_cores / max(1, self.resource.cpu_cores)
            self._intervals.append((self._last_energy_time, now, utilisation))
            self.energy_joules += self.power.power_at(utilisation) * (now - self._last_energy_time)
            self._last_energy_time = now

    def finalize(self) -> None:
        """Close the final energy interval at the end of the episode."""
        self._sync_energy()

    def stop_all(self) -> None:
        """Interrupt every running task (resource taken down).

        SimPy timers are interrupted, so a task stops consuming a core immediately
        instead of continuing invisibly. The engine re-queues the affected tasks.
        """
        self._interrupted = True
        for proc in list(self._running.values()):
            if proc.is_alive:
                try:
                    proc.interrupt("resource_down")
                except RuntimeError:
                    pass

    # ---- bookkeeping -----------------------------------------------------
    def _emit(self, record: EventRecord) -> None:
        if self._on_event is not None:
            self._on_event(record)

    def _update_resource_view(self) -> None:
        self.resource.running_tasks = self.busy_cores
        self.resource.allocated_mips = self.busy_cores * self.resource.per_core_mips
        self.resource.queue_length = self.queue.queue_length

    # ---- execution -------------------------------------------------------
    def track(self, task_id: str, proc) -> None:
        """Register a running process (called by the engine after ``env.process``)."""
        self._running[task_id] = proc

    def run_task(
        self,
        task: Task,
        *,
        transfer_s: float,
        core_index: int = 0,
        on_start: Optional[Callable[[float], None]] = None,
        on_complete: Optional[Callable[[float, float, float], None]] = None,
    ):
        """Generator that simulates one task's transfer + execution.

        Yields SimPy events; the caller starts it with ``env.process(...)``. If the
        resource is taken down while the task waits or runs, the generator ends cleanly
        and emits a ``PREEMPT`` event; the engine re-queues the task from its own record
        so that nothing is lost.
        """
        exec_s = task.mi / self.resource.per_core_mips
        entry = QueueEntry(
            task_id=task.task_id,
            mi=task.mi,
            memory_mb=task.memory_mb,
            dispatch_time=self.env.now,
            remaining_mi=task.mi,
            estimated_finish=self.env.now + transfer_s + exec_s,
        )
        self.queue.add(entry)
        self._update_resource_view()

        start_time = float("nan")
        concurrent_at_start = 1
        acquired = False
        in_service = False
        try:
            with self.cores.request() as req:
                yield req  # wait for a free core (FIFO)
                acquired = True
                core_index = self._allocated_core()
                self.queue.start(task.task_id, core_index)
                # The transfer happens after the core is reserved, so a task's network
                # delay does not free capacity for another task.
                if transfer_s > 0:
                    yield self.env.timeout(transfer_s)
                start_time = self.env.now
                self.busy_cores += 1
                in_service = True
                concurrent_at_start = self.busy_cores
                self._sync_energy()
                self._update_resource_view()
                if on_start is not None:
                    on_start(start_time)
                self._emit(EventRecord(self.env.now, EventType.START, task.task_id,
                                       self.resource.resource_id, {"core": core_index}))
                yield self.env.timeout(exec_s)
                # Completion accounting happens before releasing the core so that energy
                # for the busy interval is attributed correctly.
                self._sync_energy()
                self.busy_cores -= 1
                self.executed_tasks += 1
                in_service = False
                self._update_resource_view()
        except simpy.Interrupt:
            # Resource taken down mid-flight (waiting for a core, transferring or
            # running). Release what we hold and end the process normally.
            if in_service:
                self._sync_energy()
                self.busy_cores -= 1
            self.queue.remove(task.task_id)
            self._running.pop(task.task_id, None)
            self._update_resource_view()
            self._emit(
                EventRecord(self.env.now, EventType.PREEMPT, task.task_id,
                            self.resource.resource_id, {"reason": "resource_down"})
            )
            return None

        self._running.pop(task.task_id, None)
        self.queue.remove(task.task_id)
        completion = self.env.now
        # Energy attribution: the node draws P(busy/cores) while ``concurrent`` tasks run,
        # so each running task is charged its equal share of that draw. The shares of all
        # concurrently running tasks sum exactly to the node's energy over the interval.
        concurrent = max(1, concurrent_at_start)
        energy = self.power.power_at(concurrent / max(1, self.resource.cpu_cores)) * exec_s / concurrent
        cost = self.resource.processing_cost_per_second * exec_s
        if on_complete is not None:
            on_complete(completion, exec_s, energy)
        self._emit(EventRecord(completion, EventType.COMPLETE, task.task_id,
                               self.resource.resource_id, {"exec_s": exec_s}))
        self._emit(EventRecord(completion, EventType.RESERVATION_RELEASED, task.task_id,
                               self.resource.resource_id, {"memory_mb": task.memory_mb}))
        return ExecutionResult(
            task_id=task.task_id,
            resource_id=self.resource.resource_id,
            transfer_s=transfer_s,
            exec_s=exec_s,
            start_time=start_time,
            completion_time=completion,
            energy_j=energy,
            cost=cost,
            core_index=core_index,
        )

    def _allocated_core(self) -> int:
        """Index of the core this task occupies (best effort, for the log)."""
        return min(self.resource.cpu_cores - 1, max(0, self.busy_cores))

    # ---- introspection ---------------------------------------------------
    def snapshot(self) -> Dict[str, float]:
        """Current utilisation/queue state (used in samples and scheduler state)."""
        return {
            "cpu_utilization": self.utilisation,
            "memory_utilization": self.resource.memory_utilization,
            "queue_length": float(self.queue.queue_length),
            "in_service": float(self.busy_cores),
            "backlog_seconds": self.queue.backlog_seconds,
        }
