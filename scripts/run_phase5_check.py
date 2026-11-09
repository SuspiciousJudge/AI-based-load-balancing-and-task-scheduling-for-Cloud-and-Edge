"""Phase-5 check: QDAAM and its ablations against the Phase-4 baselines.

Like ``scripts/run_baselines.py`` this is a plumbing/behaviour check, **not** the final
experiment (that is Phase 6: all scenarios, ≥30 seeds, confidence intervals, Wilcoxon /
Friedman tests). It exists to verify that

* QDAAM actually runs online for a whole episode without budget overruns,
* the adaptive mechanisms move (exploration and operator probabilities are not static),
* the six variants are distinguishable, and
* the ablation switches do what they claim.

Usage::

    python3 scripts/run_phase5_check.py --scenario heavy --seeds 2 --size 300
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
from src.schedulers.qdaam_scheduler import VARIANT_NAMES  # noqa: E402
from src.simulation.simulation_engine import SimulationEngine  # noqa: E402

DEFAULT_ALGORITHMS = ["fcfs", "least_loaded", "min_min", "ga", "pso", "adaptive_weight_ga"] + list(
    VARIANT_NAMES.values()
)


def episode_metrics(result) -> dict[str, float]:
    completed = [r for r in result.completed]
    decisions = result.decisions
    return {
        "completion_rate": len(completed) / max(1, len(result.task_records)),
        "mean_response_s": float(np.mean([r.response_s for r in completed])) if completed else np.nan,
        "sla_violation_rate": float(1.0 - np.mean([r.deadline_met for r in completed])) if completed else np.nan,
        "energy_kwh": float(result.energy_kwh()),
        "cost_units": float(result.total_cost()),
        "overhead_ms": float(np.mean([d.overhead_ms for d in decisions])) if decisions else 0.0,
        "evaluations": float(np.mean([d.evaluations for d in decisions])) if decisions else 0.0,
        "budget_hits": float(np.mean([d.budget_exhausted for d in decisions])) if decisions else 0.0,
    }


def adaptivity_report(name: str, result) -> str | None:
    """Summarise how much the adaptive mechanisms moved during the episode."""
    traces = [d.trace for d in result.decisions if d.trace.get("exploration")]
    if not traces:
        return None
    exploration = np.concatenate([np.asarray(t["exploration"], dtype=float) for t in traces])
    per_decision_spread = [
        float(np.ptp(np.asarray(t["exploration"], dtype=float))) for t in traces if len(t["exploration"]) > 1
    ]
    probabilities = [t["operator_probabilities"][-1] for t in traces if t.get("operator_probabilities")]
    spread = 0.0
    if probabilities:
        keys = probabilities[0].keys()
        spread = float(
            np.mean([max(p[k] for k in keys) - min(p[k] for k in keys) for p in probabilities])
        )
    return (
        f"  {name:26s} E mean {exploration.mean():.3f} range [{exploration.min():.3f}, {exploration.max():.3f}] "
        f"per-decision spread {np.mean(per_decision_spread) if per_decision_spread else 0.0:.3f} | "
        f"operator p-spread {spread:.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="heavy", choices=["light", "heavy", "spike", "deadline"])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--size", type=int, default=300)
    parser.add_argument("--profile", default="cloud_dominant_8c_2e")
    parser.add_argument("--algorithms", nargs="*", default=None)
    args = parser.parse_args(argv)

    config = load_config()
    names = args.algorithms or DEFAULT_ALGORITHMS
    rows: dict[str, list[dict[str, float]]] = {}
    adaptivity: list[str] = []

    for name in names:
        rows[name] = []
        for seed in range(1, args.seeds + 1):
            tasks, _ = generate_workload(
                config, WorkloadSpec(size=args.size, scenario=args.scenario, seed=seed), write=False
            )
            started = time.perf_counter()
            result = SimulationEngine(
                tasks,
                scheduler_factory(name, config, seed=seed),
                config=config,
                resource_profile=args.profile,
                seed=seed,
            ).run()
            metrics = episode_metrics(result)
            metrics["wall_s"] = time.perf_counter() - started
            rows[name].append(metrics)
            report = adaptivity_report(name, result)
            if report and seed == 1:
                adaptivity.append(report)
        print(f"  {name:26s} finished {args.seeds} seed(s)")

    keys = ["completion_rate", "mean_response_s", "sla_violation_rate", "energy_kwh", "cost_units", "overhead_ms", "evaluations", "budget_hits", "wall_s"]
    header = f"{'algorithm':26s}" + "".join(f"{k:>19s}" for k in keys)
    print(f"\nscenario={args.scenario} profile={args.profile} size={args.size} seeds={args.seeds}")
    print(header)
    print("-" * len(header))
    for name in names:
        values = {k: np.array([r[k] for r in rows[name]], dtype=float) for k in keys}
        cells = [f"{np.nanmean(values[k]):.4g}±{np.nanstd(values[k]):.3g}" for k in keys]
        print(f"{name:26s}" + "".join(f"{c:>19s}" for c in cells))

    if adaptivity:
        print("\nadaptivity (seed 1):")
        for line in adaptivity:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
