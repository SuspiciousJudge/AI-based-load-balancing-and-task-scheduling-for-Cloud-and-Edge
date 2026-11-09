"""Calibrate the frozen objective-normalisation bounds (``config/normalization_bounds.yaml``).

The bounds are derived from *candidate evaluations on validation scenarios only*
(``experiments.yaml -> calibration``), using robust 5–95 percentiles, and are then
frozen for every algorithm and every reported experiment. Re-running this script
after the experiments have started would invalidate the results.

Usage::

    python3 scripts/calibrate_normalization.py            # writes the YAML
    python3 scripts/calibrate_normalization.py --dry-run  # print the bounds only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - script convenience
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.workload_generator import WorkloadSpec, generate_workload  # noqa: E402
from src.infrastructure.network_model import NetworkSpec  # noqa: E402
from src.models.task import Assignment, Schedule  # noqa: E402
from src.optimization.normalization import BOUNDS_FILE, OBJECTIVES, Normalizer, bounds_from_samples  # noqa: E402
from src.optimization.problem import build_problem, evaluate  # noqa: E402
from src.optimization.repair import repair  # noqa: E402
from src.simulation.simulation_engine import SimulationEngine  # noqa: E402

#: Only ``light`` and ``heavy`` are used: they bracket the offered load, so the
#: resulting bounds stay representative of every scenario without letting the extreme
#: ``spike``/``deadline`` runs dominate the percentiles.
CALIBRATION_SCENARIOS = ("light", "heavy")
CALIBRATION_SEEDS = (1, 2, 3, 4, 5)
CANDIDATES_PER_WINDOW = 6
#: Random candidates alone only probe one narrow band; structured candidates
#: (everything on one resource, round robin) widen the calibration range so that the
#: normalised objectives actually span [0, 1] during the experiments.
INCLUDE_STRUCTURED_CANDIDATES = True
MAX_WINDOWS_PER_RUN = 40
#: Windows with fewer than this many tasks are skipped: a single task cannot generate
#: load imbalance, so including them would collapse the load-imbalance bounds.
MIN_WINDOW_TASKS = 4


def collect_samples(config) -> dict[str, list[float]]:
    """Evaluate random candidates on validation windows and keep their metrics."""
    rng = np.random.default_rng(20240517)
    network = NetworkSpec.from_config(config.simulation.network)
    samples: dict[str, list[float]] = {o: [] for o in OBJECTIVES}
    windows = 0

    for scenario in CALIBRATION_SCENARIOS:
        for seed in CALIBRATION_SEEDS:
            tasks, _ = generate_workload(
                config, WorkloadSpec(size=300, scenario=scenario, seed=seed), write=False
            )

            class _Capture:
                name = "calibration-capture"

                def __init__(self) -> None:
                    self.count = 0

                def schedule(self, request):
                    self.count += 1
                    window = list(request.tasks)
                    if (
                        self.count <= MAX_WINDOWS_PER_RUN
                        and len(window) >= MIN_WINDOW_TASKS
                    ):
                        nonlocal windows
                        problem = build_problem(window, request.state, network)
                        candidates = list(
                            rng.integers(
                                0,
                                problem.n_resources,
                                size=(CANDIDATES_PER_WINDOW, problem.n_tasks),
                            )
                        )
                        if INCLUDE_STRUCTURED_CANDIDATES:
                            candidates.append(np.zeros(problem.n_tasks, dtype=int))
                            candidates.append(
                                np.arange(problem.n_tasks) % problem.n_resources
                            )
                            # A repaired assignment is what the metaheuristics
                            # actually evaluate, so it must shape the bounds too.
                            candidates.append(
                                repair(problem, candidates[0], rng=rng).assignment
                            )
                        candidates = np.stack(candidates)
                        metrics = evaluate(problem, candidates).as_metrics()
                        for objective in OBJECTIVES:
                            samples[objective].extend(
                                float(v) for v in np.atleast_1d(metrics[objective])
                            )
                        windows += 1
                    return Schedule(
                        decision_time=float(request.state.time),
                        assignments=[
                            Assignment(task_id=t.task_id, resource_id="cloud-vm-0") for t in window
                        ],
                    )

                def reset(self) -> None:
                    self.count = 0

            SimulationEngine(tasks, lambda: _Capture(), config=config, seed=seed).run()

    print(f"collected {windows} windows "
          f"({windows * CANDIDATES_PER_WINDOW} candidates) from the validation scenarios")
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print bounds without writing")
    parser.add_argument("--output", default=str(BOUNDS_FILE), help="output YAML path")
    args = parser.parse_args(argv)

    config = load_config()
    samples = collect_samples(config)
    bounds = bounds_from_samples(samples)
    normalizer = Normalizer(bounds=bounds, source="calibration seeds 1-5, scenarios light/heavy/spike/deadline")

    print("\nfrozen bounds (5th–95th percentile):")
    for objective in OBJECTIVES:
        low, high = bounds[objective]
        print(f"  {objective:16s} [{low:.6g}, {high:.6g}]")

    if args.dry_run:
        return 0
    path = normalizer.save(args.output)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
