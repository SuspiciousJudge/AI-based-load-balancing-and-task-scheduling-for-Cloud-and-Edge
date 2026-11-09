"""Common interface implemented by QDAAM and every baseline scheduler."""
from __future__ import annotations

import abc
from typing import List

from src.models.task import Assignment, Schedule
from src.simulation.state import SchedulingRequest


class BaseScheduler(abc.ABC):
    """Abstract scheduling policy.

    A scheduler must be *pure* with respect to the platform: it may only read the
    :class:`~src.simulation.state.SystemState` it is given and must return an
    :class:`~src.models.task.Assignment` for every task it accepts. Assignments it
    cannot place feasibly must be returned with ``feasible=False`` so that the
    simulator can retry them instead of silently dropping them.
    """

    #: Identifier used in results and the dashboard.
    name: str = "base"

    @abc.abstractmethod
    def schedule(self, request: SchedulingRequest) -> Schedule:
        """Return a schedule for ``request.tasks``."""

    # ---- helpers shared by implementations -------------------------------
    @staticmethod
    def infeasible(task_id: str, reason: str) -> Assignment:
        """Assignment marking a task as unable to be placed in this window."""
        return Assignment(task_id=task_id, resource_id="", feasible=False, note=reason)

    def describe(self) -> str:
        """Human readable description used in reports."""
        return self.name

    def reset(self) -> None:
        """Clear any state carried between windows (called at episode start)."""


class SchedulerRegistry:
    """Name -> scheduler factory registry (keeps the experiment runner decoupled)."""

    def __init__(self) -> None:
        self._factories = {}

    def register(self, name: str, factory) -> None:
        if name in self._factories:
            raise ValueError(f"scheduler '{name}' already registered")
        self._factories[name] = factory

    def create(self, name: str, **kwargs) -> BaseScheduler:
        if name not in self._factories:
            raise KeyError(f"unknown scheduler '{name}'; known: {sorted(self._factories)}")
        return self._factories[name](**kwargs)

    def names(self) -> List[str]:
        return sorted(self._factories)
