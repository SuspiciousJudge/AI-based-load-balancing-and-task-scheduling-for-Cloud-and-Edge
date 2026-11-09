"""Immutable system-state snapshot handed to schedulers.

The scheduler receives *only* this object plus the arrived tasks: it contains no future
arrivals and no future completions, which is what makes the online and batch experiments
comparable and prevents information leakage.

``resources`` are copies, so a scheduler cannot mutate simulator state by accident.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from src.models.task import Resource, Task


@dataclass(frozen=True)
class ResourceState:
    """One resource as seen by the scheduler."""

    resource_id: str
    resource_type: str
    tier_name: str
    cpu_capacity_mips: float
    cpu_cores: int
    memory_capacity_mb: float
    bandwidth_mbps: float
    network_latency_ms: float
    processing_cost_per_second: float
    idle_power_watts: float
    maximum_power_watts: float
    allocated_mips: float
    allocated_memory_mb: float
    running_tasks: int
    queue_length: int
    backlog_seconds: float
    is_available: bool
    queue_capacity_tasks: int

    @property
    def cpu_utilization(self) -> float:
        if self.cpu_capacity_mips <= 0:
            return 0.0
        return min(1.0, self.allocated_mips / self.cpu_capacity_mips)

    @property
    def memory_utilization(self) -> float:
        if self.memory_capacity_mb <= 0:
            return 0.0
        return min(1.0, self.allocated_memory_mb / self.memory_capacity_mb)

    @property
    def per_core_mips(self) -> float:
        return self.cpu_capacity_mips / max(1, self.cpu_cores)

    @property
    def free_cores(self) -> int:
        return max(0, self.cpu_cores - self.running_tasks)

    @property
    def free_memory_mb(self) -> float:
        return max(0.0, self.memory_capacity_mb - self.allocated_memory_mb)

    def to_resource(self) -> Resource:
        from src.models.task import ResourceType

        """Materialise a mutable :class:`Resource` copy (used by repair/estimators)."""
        return Resource(
            resource_id=self.resource_id,
            resource_type=ResourceType(self.resource_type),
            tier_name=self.tier_name,
            cpu_capacity_mips=self.cpu_capacity_mips,
            cpu_cores=self.cpu_cores,
            memory_capacity_mb=self.memory_capacity_mb,
            bandwidth_mbps=self.bandwidth_mbps,
            network_latency_ms=self.network_latency_ms,
            processing_cost_per_second=self.processing_cost_per_second,
            idle_power_watts=self.idle_power_watts,
            maximum_power_watts=self.maximum_power_watts,
            queue_capacity_tasks=self.queue_capacity_tasks,
            allocated_mips=self.allocated_mips,
            allocated_memory_mb=self.allocated_memory_mb,
            running_tasks=self.running_tasks,
            queue_length=self.queue_length,
            is_available=self.is_available,
        )


@dataclass(frozen=True)
class SystemState:
    """Snapshot of the whole platform at one decision time."""

    time: float
    resources: Mapping[str, ResourceState]
    pending_batches: int = 0
    tasks_in_flight: int = 0
    recent_arrivals: int = 0
    mean_congestion: float = 0.0
    max_congestion: float = 0.0
    history: Dict[str, float] = field(default_factory=dict)

    # ---- helpers ---------------------------------------------------------
    def available_resources(self) -> List[ResourceState]:
        return [r for r in self.resources.values() if r.is_available]

    def resource_ids(self) -> List[str]:
        return list(self.resources.keys())

    def get(self, resource_id: str) -> Optional[ResourceState]:
        return self.resources.get(resource_id)

    def total_allocated_mips(self) -> float:
        return float(sum(r.allocated_mips for r in self.resources.values()))

    def total_capacity_mips(self) -> float:
        return float(sum(r.cpu_capacity_mips for r in self.resources.values() if r.is_available))

    def as_resource_copies(self) -> List[Resource]:
        return [r.to_resource() for r in self.resources.values()]


@dataclass(frozen=True)
class SchedulingRequest:
    """What the simulator asks the scheduler to do."""

    tasks: List[Task]
    state: SystemState
    window_index: int = 0

    def task_ids(self) -> List[str]:
        return [t.task_id for t in self.tasks]
