"""Phase-4 sanity check: run every baseline on one scenario and print a table.

This is *not* the final experiment runner (that arrives in Phase 6 with all scenarios,
≥30 seeds, confidence intervals and statistical tests). It exists so that the baseline
implementations can be verified end-to-end against the real engine.

Usage::

    python3 scripts/run_baselines.py --scenario heavy --seeds 3 --size 300
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # pragma: no cover - script convenience
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.workload_generator import WorkloadSpec, generate_workload  # noqa: E402
from src.scheduler_factory import BASELINE_CLASSES, scheduler_factory  # noqa: E402
from src.simulation.simulation_engine import SimulationEngine  # noqa: E402


def episode_metrics(result) -> dict[str, float]:
    completed = [r for r in result.completed]
    n_done = max(1, len(completed))
    return {
        "completed": float(len(completed)),
        "completion_rate": len(completed) / max(1, len(result.task_records)),
        "mean_response_s": float(np.mean([r.response_s for r in completed])) if completed else float("nan"),
        "p95_response_s": float(np.percentile([r.response_s for r in completed], 95)) if completed else float("nan"),
        "sla_violation_rate": float(1.0 - np.mean([r.deadline_met for r in completed])) if completed else float("nan"),
        "energy_kwh": float(result.energy_kwh()),
        "cost_units": float(result.total_cost()),
        "overhead_ms_mean": float(np.mean([d.overhead_ms for d in result.decisions])) if result.decisions else 0.0,
        "evaluations_mean": float(np.mean([d.evaluations for d in result.decisions])) if result.decisions else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="heavy", choices=["light", "heavy", "spike", "deadline"])
    parser.add_argument("--seeds", type=int, default=3, help="episode seeds 1..N")
    parser.add_argument("--size", type=int, default=300, help="number of tasks in the workload")
    parser.add_argument("--profile", default="cloud_dominant_8c_2e")
    parser.add_argument("--algorithms", nargs="*", default=None)
    args = parser.parse_args(argv)

    config = load_config()
    names = args.algorithms or list(BASELINE_CLASSES)
    rows: dict[str, list[dict[str, float]]] = {}

    for name in names:
        rows[name] = []
        for seed in range(1, args.seeds + 1):
            tasks, _ = generate_workload(
                config, WorkloadSpec(size=args.size, scenario=args.scenario, seed=seed), write=False
            )
            start = time.perf_counter()
            result = SimulationEngine(
                tasks,
                scheduler_factory(name, config, seed=seed),
                config=config,
                resource_profile=args.profile,
                seed=seed,
            ).run()
            elapsed = time.perf_counter() - start
            metrics = episode_metrics(result)
            metrics["wall_s"] = elapsed
            rows[name].append(metrics)
        print(f"  {name:20s} finished {args.seeds} seed(s)")

    keys = ["completion_rate", "mean_response_s", "sla_violation_rate", "energy_kwh", "cost_units", "overhead_ms_mean", "wall_s"]
    header = f"{'algorithm':20s}" + "".join(f"{k:>20s}" for k in keys)
    print(f"\nscenario={args.scenario} profile={args.profile} size={args.size} seeds={args.seeds}")
    print(header)
    print("-" * len(header))
    for name in names:
        values = {k: np.array([r[k] for r in rows[name]]) for k in keys}
        cells = []
        for key in keys:
            mean = float(np.nanmean(values[key]))
            std = float(np.nanstd(values[key]))
            cells.append(f"{mean:.4g}±{std:.3g}")
        print(f"{name:20s}" + "".join(f"{c:>20s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
