"""Deterministic workload generation for the four experimental scenarios.

The generator takes the *canonical* task sample produced by
:mod:`src.data.dataset_preprocessor` and re-parameterises it per scenario:

* **arrival retiming** — inter-arrival gaps between consecutive tasks are scaled by the
  scenario's rate multiplier and compressed into the simulation horizon. Ordering is
  preserved, so the workload keeps the trace's burstiness instead of becoming uniform.
* **burst window** — a multiplicative arrival-rate boost inside ``[start_s, end_s]``.
* **deadline policy** — ``D_i = A_i + slack_factor * R^min_i * (1 + jitter * U)`` per
  scenario (``R^min`` is the best achievable response time on the configured profile).
* **priority mix** — scenario-level class probabilities (documented; the trace's own
  mix is preserved by the ``trace`` option).

Every generator call is reproducible from ``(size, scenario, seed, config)`` and writes a
JSON manifest with the SHA-256 of the produced task table, so all algorithms in a
comparison are guaranteed to consume *identical* workloads.

If no processed dataset is available, :func:`generate_synthetic_tasks` produces a clearly
labelled synthetic workload (``source_dataset='synthetic_fallback'``); it is never mixed
with trace-derived tasks.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import ROOT, ConfigBundle
from src.data import feature_mapping as fm
from src.data.dataset_preprocessor import (
    PROCESSED_DIR,
    estimate_best_case_response,
    frame_to_tasks,
    load_processed_tasks,
    tasks_to_frame,
)
from src.data.dataset_validator import summarize_tasks, validate_task_frame, validate_tasks
from src.models.task import Task, TaskCategory

LOGGER = logging.getLogger(__name__)

WORKLOAD_DIR = ROOT / "results" / "raw" / "workloads"
SCENARIOS = ("light", "heavy", "spike", "deadline")


@dataclass
class WorkloadSpec:
    """Everything that determines one workload realisation."""

    size: int
    scenario: str = "heavy"
    seed: int = 0
    horizon_s: float = 6 * 3600.0
    source: str = "borg"           # "borg" | "synthetic"
    priority_source: str = "scenario"   # "scenario" | "trace"
    label: str = ""

    def signature(self) -> Dict[str, Any]:
        return {
            "size": self.size,
            "scenario": self.scenario,
            "seed": self.seed,
            "horizon_s": self.horizon_s,
            "source": self.source,
            "priority_source": self.priority_source,
        }


def _scenario_spec(config: ConfigBundle, scenario: str) -> Dict[str, Any]:
    scenarios = config.experiments.scenarios
    if scenario not in scenarios:
        raise ValueError(f"unknown scenario '{scenario}'; available: {sorted(scenarios)}")
    return scenarios[scenario]


def _priority_mix_vector(mix: Dict[str, float]) -> np.ndarray:
    values = np.array([float(mix.get("low", 1 / 3)), float(mix.get("medium", 1 / 3)),
                       float(mix.get("high", 1 / 3))])
    total = values.sum()
    if total <= 0:
        raise ValueError("priority mix must have positive mass")
    return values / total


def capacity_mips(config: ConfigBundle, profile_name: str, *, mi_scale: float = 1.0) -> float:
    """Total CPU capacity of a resource profile in *standard* MIPS (MI/s)."""
    profile = config.resources.profile(profile_name)
    total = 0.0
    for tier_name, count in profile.cloud_tier_counts.items():
        spec = profile.tiers[tier_name]
        total += float(count) * float(spec["cpu_capacity_mips"]) / mi_scale
    if profile.edge_count:
        # Edge nodes use the smallest edge tier unless only one exists.
        edge_tiers = [k for k, v in profile.tiers.items() if v.get("resource_type") == "edge"]
        tier = "edge_medium" if "edge_medium" in edge_tiers else edge_tiers[0]
        total += float(profile.edge_count) * float(profile.tiers[tier]["cpu_capacity_mips"]) / mi_scale
    if total <= 0:
        raise ValueError(f"profile '{profile_name}' has no CPU capacity")
    return total


def _retime_arrivals(
    base_arrivals: np.ndarray,
    target_span_s: float,
    burst: Optional[Dict[str, float]],
) -> np.ndarray:
    """Re-time the trace arrival pattern to a target span, preserving its shape.

    The *shape* of the trace's inter-arrival sequence is kept (so bursts and quiet
    periods survive) while the sequence is stretched/compressed so that the last
    arrival lands at ``target_span_s``. A scenario burst window then packs the
    arrivals inside that window tighter and shifts the tail earlier, keeping the
    final arrival time unchanged.
    """
    order = np.argsort(base_arrivals, kind="stable")
    sorted_arrivals = base_arrivals[order]
    gaps = np.diff(np.concatenate([[0.0], sorted_arrivals]))
    gaps = np.maximum(gaps, 0.0)
    span = float(gaps.sum())
    if span <= 0:
        gaps = np.full(len(gaps), target_span_s / max(1, len(gaps)))
    else:
        gaps = gaps * (target_span_s / span)
    arrivals = np.cumsum(gaps)
    if burst:
        start = float(burst["start_s"])
        end = float(burst["end_s"])
        multiplier = float(burst["multiplier"])
        inside = (arrivals >= start) & (arrivals <= end)
        if inside.any() and multiplier != 1.0:
            # Squeeze the burst interval: new arrivals inside the window are packed
            # tighter by the multiplier, and everything after the window shifts back.
            window = arrivals[inside]
            relative = (window - start) / max(1e-9, (end - start))
            new_window = start + relative * (end - start) / multiplier
            shift = window - new_window
            arrivals[inside] = new_window
            after = arrivals > end
            arrivals[after] = arrivals[after] - shift.max(initial=0.0)
    arrivals = np.maximum.accumulate(arrivals)
    if arrivals[-1] > 0:
        arrivals = arrivals * (target_span_s / arrivals[-1])
    return arrivals


def _assign_priorities(tasks: List[Task], mix: np.ndarray, rng: np.random.Generator) -> List[Task]:
    out: List[Task] = []
    for task in tasks:
        cls = int(rng.choice(3, p=mix))
        provenance = dict(task.provenance)
        provenance["priority"] = "synthetic" if cls != task.priority else provenance.get("priority", "derived")
        out.append(
            Task(
                task_id=task.task_id,
                job_id=task.job_id,
                arrival_time=task.arrival_time,
                mi=task.mi,
                memory_mb=task.memory_mb,
                input_mb=task.input_mb,
                output_mb=task.output_mb,
                deadline=task.deadline,
                priority=cls,
                category=task.category,
                provenance=provenance,
                source_dataset=task.source_dataset,
                source_record_id=task.source_record_id,
                network_sensitivity=task.network_sensitivity,
                cost_sensitivity=task.cost_sensitivity,
            )
        )
    return out


def build_tasks_from_frame(
    frame: pd.DataFrame,
    spec: WorkloadSpec,
    config: ConfigBundle,
    *,
    resource_profile: str,
    rng: np.random.Generator,
) -> List[Task]:
    """Retime, re-deadline and re-prioritise a canonical task frame."""
    scenario = _scenario_spec(config, spec.scenario)
    profile = config.resources.profile(resource_profile)
    slack_spec = scenario.get("deadline_slack", {"base": 4.0, "jitter": 0.4})
    burst = scenario.get("burst")

    if len(frame) == 0:
        raise ValueError("canonical task frame is empty")
    # Deterministic subsample or oversampling with replacement to reach the target size.
    take = spec.size
    if take <= len(frame):
        idx = np.sort(rng.choice(len(frame), size=take, replace=False))
    else:
        idx = rng.choice(len(frame), size=take, replace=True)
        # Keep task ids unique when oversampling.
        frame = frame.iloc[idx].reset_index(drop=True)
        frame["task_id"] = [f"{tid}-r{k:04d}" for k, tid in enumerate(frame["task_id"])]
        idx = np.arange(len(frame))
    selected = frame.iloc[idx].reset_index(drop=True)

    target_utilization = float(scenario.get("target_utilization", 0.7))
    total_mi = float(selected["mi"].sum())
    if total_mi <= 0:
        raise ValueError("workload has no work (sum of MI is zero)")
    target_span = total_mi / (target_utilization * capacity_mips(config, resource_profile))
    # The horizon is a resource limit of the experiment, not a target: a large workload
    # legitimately takes longer to arrive. It is clamped only to keep simulation time
    # bounded (see ``PreprocessOptions.max_span_s``).
    max_span = float(config.simulation.raw["simulation"].get("max_span_seconds", 6 * 3600.0))
    target_span = max(1.0, min(max_span, target_span))
    arrivals = _retime_arrivals(
        selected["arrival_time"].to_numpy(dtype=float),
        target_span,
        burst,
    )
    selected = selected.copy()
    selected["arrival_time"] = arrivals - arrivals.min()

    tasks = frame_to_tasks(selected)
    # Regenerate deadlines against the configured infrastructure.
    retimed: List[Task] = []
    slack_factors: List[float] = []
    for task in tasks:
        best_case = estimate_best_case_response(task.mi, profile)
        deadline, factor = fm.derive_deadline(
            task.arrival_time,
            best_case,
            slack_factor=float(slack_spec["base"]),
            jitter=float(slack_spec["jitter"]),
            rng=rng,
        )
        slack_factors.append(factor)
        provenance = dict(task.provenance)
        provenance["deadline"] = "synthetic"
        retimed.append(
            Task(
                task_id=task.task_id,
                job_id=task.job_id,
                arrival_time=task.arrival_time,
                mi=task.mi,
                memory_mb=task.memory_mb,
                input_mb=task.input_mb,
                output_mb=task.output_mb,
                deadline=deadline,
                priority=task.priority,
                category=task.category,
                provenance=provenance,
                source_dataset=task.source_dataset,
                source_record_id=task.source_record_id,
                network_sensitivity=task.network_sensitivity,
                cost_sensitivity=task.cost_sensitivity,
            )
        )

    if spec.priority_source == "scenario":
        retimed = _assign_priorities(retimed, _priority_mix_vector(scenario.get("priority_mix", {})), rng)

    retimed.sort(key=lambda t: (t.arrival_time, t.task_id))
    validate_tasks(retimed, strict=True)
    return retimed


def generate_synthetic_tasks(
    spec: WorkloadSpec, config: ConfigBundle, *, rng: np.random.Generator
) -> List[Task]:
    """Clearly labelled synthetic workload used only when no real data is available.

    Arrivals follow a non-homogeneous Poisson process with the scenario's rate; work,
    memory and payload sizes are log-normal. ``source_dataset`` is set to
    ``synthetic_fallback`` so no downstream artefact can pass this off as trace data.
    """
    if spec.scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario '{spec.scenario}'")
    scenario = _scenario_spec(config, spec.scenario)
    rate = float(scenario.get("arrival_rate_multiplier", 1.0)) * spec.size / max(1.0, spec.horizon_s)
    burst = scenario.get("burst")
    times: List[float] = []
    t = 0.0
    while len(times) < spec.size:
        current_rate = rate
        if burst and burst["start_s"] <= t <= burst["end_s"]:
            current_rate *= float(burst["multiplier"])
        t += rng.exponential(1.0 / max(1e-9, current_rate))
        if t > spec.horizon_s:
            break
        times.append(t)
    if not times:  # degenerate very small horizon: fall back to uniform arrivals
        times = sorted(rng.uniform(0, spec.horizon_s, size=spec.size).tolist())

    mix = _priority_mix_vector(scenario.get("priority_mix", {}))
    slack_spec = scenario.get("deadline_slack", {"base": 4.0, "jitter": 0.4})
    profile = config.resources.profile("cloud_dominant_8c_2e")
    tasks: List[Task] = []
    for k, arrival in enumerate(times):
        runtime = float(np.clip(rng.lognormal(mean=np.log(200.0), sigma=1.1), 5.0, 1800.0))
        mi = fm.runtime_to_mi(runtime)
        category = fm.category_from_trace(scheduling_class=None, raw_priority=200,
                                         runtime_seconds=runtime)
        net_sens, cost_sens = fm.category_sensitivity(category)
        input_mb, output_mb = fm.sample_io_sizes(category, rng)
        memory_mb = float(np.clip(rng.lognormal(mean=np.log(400.0), sigma=0.9), fm.MIN_MEMORY_MB, 8192.0))
        best_case = estimate_best_case_response(mi, profile)
        deadline, _ = fm.derive_deadline(
            arrival, best_case, slack_factor=float(slack_spec["base"]),
            jitter=float(slack_spec["jitter"]), rng=rng,
        )
        tasks.append(
            Task(
                task_id=f"synth-{k:05d}",
                job_id=f"synth-job-{k // 2:05d}",
                arrival_time=float(arrival),
                mi=mi,
                memory_mb=memory_mb,
                input_mb=input_mb,
                output_mb=output_mb,
                deadline=deadline,
                priority=int(rng.choice(3, p=mix)),
                category=category,
                provenance={k: "synthetic" for k in
                            ("arrival_time", "mi", "memory_mb", "input_mb", "output_mb",
                             "deadline", "priority", "category")},
                source_dataset="synthetic_fallback",
                source_record_id=f"synth:{k}",
                network_sensitivity=net_sens,
                cost_sensitivity=cost_sens,
            )
        )
    tasks.sort(key=lambda t: (t.arrival_time, t.task_id))
    validate_tasks(tasks, strict=True)
    return tasks


def generate_workload(
    config: ConfigBundle,
    spec: WorkloadSpec,
    *,
    resource_profile: str = "cloud_dominant_8c_2e",
    canonical_path: str | Path | None = None,
    write: bool = True,
    output_dir: str | Path | None = None,
) -> tuple[List[Task], Dict[str, Any]]:
    """Generate one workload realisation plus its manifest."""
    rng = np.random.default_rng(spec.seed)
    canonical = Path(canonical_path) if canonical_path else PROCESSED_DIR / "borg2019_tasks_sample.parquet"

    used_fallback = spec.source == "synthetic" or not canonical.exists()
    if used_fallback:
        if spec.source != "synthetic":
            LOGGER.warning("processed dataset missing (%s); using labelled synthetic fallback", canonical)
        tasks = generate_synthetic_tasks(spec, config, rng=rng)
    else:
        frame = pd.read_parquet(canonical)
        tasks = build_tasks_from_frame(
            frame, spec, config, resource_profile=resource_profile, rng=rng
        )

    frame = tasks_to_frame(tasks)
    validate_task_frame(frame, strict=True)
    stats = summarize_tasks(tasks)

    manifest: Dict[str, Any] = {
        "generated_by": "src/data/workload_generator.py",
        "offered_load": {
            "target_utilization": float(_scenario_spec(config, spec.scenario).get("target_utilization", 0.7)),
            "capacity_mips": capacity_mips(config, resource_profile),
            "total_mi": float(sum(t.mi for t in tasks)),
            "realised_offered_utilization": float(sum(t.mi for t in tasks))
            / max(1e-9, capacity_mips(config, resource_profile) * max(1e-9, max(t.arrival_time for t in tasks))),
            "arrival_span_s": float(max(t.arrival_time for t in tasks)),
        },
        "spec": spec.signature(),
        "scenario": spec.scenario,
        "resource_profile": resource_profile,
        "source": "synthetic_fallback" if used_fallback else "borg2019_derived",
        "canonical_table": None if used_fallback else str(canonical),
        "statistics": stats,
        "config_hash": config.hash,
    }
    if write:
        directory = Path(output_dir) if output_dir else WORKLOAD_DIR
        directory.mkdir(parents=True, exist_ok=True)
        name = f"workload_{spec.scenario}_{spec.size}_seed{spec.seed}"
        path = directory / f"{name}.parquet"
        frame.to_parquet(path, index=False)
        import hashlib

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["output"] = {"path": str(path), "sha256": digest, "rows": int(len(frame))}
        (directory / f"{name}.json").write_text(json.dumps(manifest, indent=2, default=str))
    return tasks, manifest


def load_workload(path: str | Path) -> List[Task]:
    """Load a workload parquet produced by :func:`generate_workload`."""
    return load_processed_tasks(path)


def _cli() -> None:
    import argparse

    from src.config import load_config

    parser = argparse.ArgumentParser(description="Generate a workload realisation")
    parser.add_argument("--scenario", default="heavy", choices=list(SCENARIOS))
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--horizon", type=float, default=3600.0)
    parser.add_argument("--profile", default="cloud_dominant_8c_2e")
    parser.add_argument("--source", default="borg", choices=["borg", "synthetic"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    spec = WorkloadSpec(size=args.size, scenario=args.scenario, seed=args.seed,
                        horizon_s=args.horizon, source=args.source)
    tasks, manifest = generate_workload(config, spec, resource_profile=args.profile)
    stats = manifest["statistics"]
    print(json.dumps({
        "n_tasks": stats["n_tasks"],
        "arrival_span_s": stats["arrival_time"]["max"],
        "mean_interarrival_s": stats["arrival_time"]["max"] / max(1, stats["n_tasks"] - 1),
        "offered_utilization": manifest["offered_load"]["realised_offered_utilization"],
        "mi_median": stats["mi"]["median"],
        "slack_median_s": stats["deadline_slack_s"]["median"],
        "priority_counts": stats["priority_counts"],
        "category_counts": stats["category_counts"],
        "sha256": manifest.get("output", {}).get("sha256", "")[:16],
    }, indent=2))


if __name__ == "__main__":
    _cli()
