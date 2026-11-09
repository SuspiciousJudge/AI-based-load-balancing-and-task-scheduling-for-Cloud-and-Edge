"""Min-Min (Braun et al., 2001).

The canonical Min-Min heuristic: repeatedly pick the (task, resource) pair with the
minimum predicted completion time, commit it, update the resource state, repeat. Tasks
whose best option is small are placed first, which makes Min-Min strong when tasks
differ a lot in size and weak when the fastest resource is congested.

The implementation uses the same predictor as every other algorithm; ``window_tasks``
from the config is *not* used to truncate the batch, because truncation would silently
change the problem. It is kept as documentation of the original design intent.
"""
from __future__ import annotations

import numpy as np

from src.baselines.common import GreedyScheduler
from src.optimization.problem import ProblemTensors, feasibility_matrix


class MinMinScheduler(GreedyScheduler):
    """Iterative minimum-completion-time assignment."""

    name = "min_min"

    def schedule(self, request):
        # Min-Min commits one task at a time over the whole window, so the per-task
        # ``choose`` hook is not enough; the loop is implemented here.
        import time

        from src.models.task import Assignment, Schedule
        from src.optimization.problem import build_problem, evaluate
        from src.optimization.repair import repair

        start = time.perf_counter()
        problem = build_problem(request.tasks, request.state, self.settings.network)
        n, m = problem.n_tasks, problem.n_resources
        feasible = feasibility_matrix(problem)
        completion = problem.dispatch_time + problem.network_s + problem.exec_s

        remaining = set(range(n))
        assignment = np.full(n, -1, dtype=int)
        memory_used = problem.memory_allocated_mb.astype(float).copy()
        queued = problem.queue_length.astype(float).copy()
        cores = problem.cores.astype(float).copy()
        # A coarse "work in the batch already committed to j" term keeps Min-Min from
        # stacking everything on the fastest node; it is the same queue term used by
        # the shared predictor.
        extra_work = np.zeros(m)

        while remaining:
            best = (np.inf, None, None)
            for i in remaining:
                plausible = [
                    j for j in np.where(feasible[i])[0]
                    if memory_used[j] + problem.memory_mb[i] <= problem.memory_capacity_mb[j] + 1e-9
                    and queued[j] < problem.queue_capacity_tasks[j]
                ]
                if not plausible:
                    continue
                predicted = completion[i, plausible] + (
                    problem.work_ahead_mi[plausible] + extra_work[plausible]
                ) / np.maximum(1e-9, problem.capacity_mips[plausible])
                k = int(np.argmin(predicted))
                value = float(predicted[k])
                j = int(plausible[k])
                if value < best[0]:
                    best = (value, i, j)
            if best[1] is None:
                # No remaining task fits anywhere: leave the rest to repair.
                for i in sorted(remaining):
                    assignment[i] = int(np.argmin(problem.work_ahead_mi))
                break
            _, i, j = best
            assignment[i] = j
            remaining.discard(i)
            memory_used[j] += problem.memory_mb[i]
            if cores[j] <= 0:
                queued[j] += 1.0
            cores[j] = max(0.0, cores[j] - 1.0)
            extra_work[j] += problem.mi[i]

        repaired = repair(problem, assignment)
        ev = evaluate(problem, repaired.assignment)
        schedule = self._to_schedule(request, problem, repaired, ev)
        schedule.overhead_ms = (time.perf_counter() - start) * 1000.0
        schedule.evaluations = 1
        return schedule

    def choose(self, problem, task_index, taken):  # pragma: no cover - not used
        raise NotImplementedError("Min-Min overrides schedule()")
