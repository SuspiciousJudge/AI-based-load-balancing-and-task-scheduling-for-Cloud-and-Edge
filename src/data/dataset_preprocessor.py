"""Convert raw Borg-2019 sources into the internal task representation.

Pipeline (``docs/dataset_documentation.md`` §7):

1. load the production-job workload file (arrivals, task counts, measured runtimes);
2. optionally load the per-instance sample to derive *distributional* parameters
   (normalised memory request, priority-class mix, failure rate);
3. select a trace-time window and a task sample with a seeded RNG;
4. convert units, derive MI/memory/category/sensitivity, generate deadline + IO sizes;
5. validate and write ``data/processed/borg2019_tasks_sample.parquet`` plus a manifest.

The output of this module is a *canonical* sample: the scenario-specific parts
(arrival-rate scaling, burst, deadline tightness, priority mix) are applied later by
:mod:`src.data.workload_generator`, which records its own manifest. Deadlines written
here use the neutral default policy so the table is self-contained and valid.

Command line
------------
``python -m src.data.dataset_preprocessor --window-s 3600 --max-tasks 2000``
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import ROOT, ConfigBundle, ResourceProfile, load_config
from src.data import feature_mapping as fm
from src.data.dataset_loader import (
    SourceRecord,
    describe_sources,
    load_instance_sample,
    load_wilkes_jobs,
)
from src.data.dataset_validator import summarize_tasks, validate_task_frame, validate_tasks
from src.models.task import ProvenanceSource, Task, TaskCategory

LOGGER = logging.getLogger(__name__)

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DEFAULT_JOBS_SOURCE = RAW_DIR / "borg2019_production_jobs_wilkes_format.json.gz"
DEFAULT_INSTANCE_SOURCE = RAW_DIR / "borg2019_instance_sample_kaggle_prepared.csv"

PROVENANCE_MAP: Dict[str, str] = {
    "task_id": ProvenanceSource.DERIVED.value,
    "job_id": ProvenanceSource.ORIGINAL.value,
    "arrival_time": ProvenanceSource.ORIGINAL.value,
    "mi": ProvenanceSource.DERIVED.value,
    "memory_mb": ProvenanceSource.DERIVED.value,
    "input_mb": ProvenanceSource.SYNTHETIC.value,
    "output_mb": ProvenanceSource.SYNTHETIC.value,
    "deadline": ProvenanceSource.SYNTHETIC.value,
    "priority": ProvenanceSource.DERIVED.value,
    "category": ProvenanceSource.DERIVED.value,
    "network_sensitivity": ProvenanceSource.DERIVED.value,
    "cost_sensitivity": ProvenanceSource.DERIVED.value,
}


@dataclass
class PreprocessOptions:
    """Options for one preprocessing run (all recorded in the manifest)."""

    # Trace hour 0 is atypical (14 % of its tasks exceed 1800 s, dominated by long
    # jobs). Hour 1 is representative of the trace's stationary behaviour
    # (3 049 task instances, median runtime 169 s, 3 % above 1800 s), so it is the
    # default sampling window.
    window_start_s: float = 3600.0
    window_span_s: float = 7200.0
    max_tasks: int = 2000
    max_jobs: Optional[int] = None
    seed: int = 20240517
    slack_factor: float = 6.0
    deadline_jitter: float = 0.3
    reference_gcu: float = 1.0
    # See docs/mathematical_model.md: emitted MI is expressed in "standard-MIPS
    # seconds", i.e. MI = runtime_s * MIPS_STD. A task's runtime on a resource with
    # capacity MIPS_j is (MI / MIPS_j) * mi_scale, where mi_scale converts the trace's
    # declared reference speed into the simulator's tier capacities.
    reference_mips_per_gcu: float = 1000.0
    mips_standard: float = 1000.0
    # Time-compression (or "work scale") factor k. A genuine Borg cell runs ~1 300
    # jobs/hour on thousands of machines; an 8-VM simulated cluster cannot serve that
    # volume in real time, and a scheduler comparison would then be a pure overload
    # test. The trace runtimes are therefore divided by k when they are converted into
    # instruction counts: MI_i = (runtime_s * 1000) / k. Relative task lengths (and
    # their heavy tail) are preserved exactly, while the absolute work fits the
    # configured infrastructure at the scenario's target utilisation.
    # Consequence, stated wherever results are reported: simulator execution times are
    # 1/k of the trace-measured runtimes; they are *model* times, not trace times.
    work_scale: float = 8.0
    max_span_s: float = 6 * 3600.0
    # Measured task runtimes in the trace have a long tail (p99 = 3 616 s, max 690 493 s)
    # and the first trace hour happens to be dominated by long jobs. Runtimes are
    # therefore capped at MAX_RUNTIME_CAP_S; the share of capped tasks is recorded in
    # the manifest so the truncation is visible rather than silent.
    runtime_cap_s: float = 1800.0
    use_instance_sample: bool = True
    source_dataset: str = "google_borg_2019"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DistributionSampler:
    """Empirical distributions derived from the instance sample (or documented fallbacks)."""

    def __init__(
        self,
        priority_counts: Dict[int, int] | None = None,
        memory_quantiles_mb: Sequence[float] | None = None,
    ) -> None:
        counts = priority_counts or {0: 1, 1: 1, 2: 1}
        total = float(sum(counts.values()))
        self.priority_p = np.array([counts.get(k, 0) / total for k in (0, 1, 2)], dtype=float)
        if self.priority_p.sum() <= 0:
            self.priority_p = np.array([1 / 3, 1 / 3, 1 / 3])
        self.memory_quantiles_mb = list(
            memory_quantiles_mb or [128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0]
        )

    @classmethod
    def from_instance_sample(cls, frame: pd.DataFrame) -> "DistributionSampler":
        """Build the sampler from observed priority and memory-request values."""
        raw_priority = frame["priority"].astype(int)
        classes = raw_priority.map(fm.priority_class)
        counts = {int(k): int(v) for k, v in classes.value_counts().items()}
        memory_mb = np.array(
            [fm.normalized_ram_to_mb(float(v)) for v in frame["req_memory"].to_numpy()],
            dtype=float,
        )
        quantiles = [float(np.percentile(memory_mb, q)) for q in (5, 25, 50, 75, 95, 99)]
        return cls(priority_counts=counts, memory_quantiles_mb=quantiles)

    def sample_priority(self, rng: np.random.Generator) -> int:
        """Draw a priority class from the observed mix."""
        return int(rng.choice(3, p=self.priority_p))

    def sample_memory_mb(self, rng: np.random.Generator) -> float:
        """Draw a memory request by interpolating the empirical quantile table."""
        qs = np.array([5, 25, 50, 75, 95, 99], dtype=float) / 100.0
        values = np.array(self.memory_quantiles_mb, dtype=float)
        u = rng.uniform(qs[0], qs[-1])
        return float(np.interp(u, qs, values))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "priority_class_probabilities": {
                str(i): float(p) for i, p in enumerate(self.priority_p)
            },
            "memory_quantiles_mb": [float(v) for v in self.memory_quantiles_mb],
        }


def fastest_reference_capacity(profile: ResourceProfile) -> Tuple[float, float, float]:
    """Return ``(best_per_core_mips, best_bandwidth_mbps, min_latency_ms)`` for a profile.

    Used to compute the best-case response time that anchors deadline generation.
    """
    per_core = [
        float(spec["cpu_capacity_mips"]) / max(1, int(spec["cpu_cores"]))
        for spec in profile.tiers.values()
    ]
    bandwidth = [float(spec["bandwidth_mbps"]) for spec in profile.tiers.values()]
    latency = [float(spec["network_latency_ms"]) for spec in profile.tiers.values()]
    if not per_core:
        raise ValueError(f"resource profile '{profile.name}' has no tiers")
    return max(per_core), max(bandwidth), min(latency)


def estimate_best_case_response(
    mi: float, profile: ResourceProfile, *, client_uplink_mbps: float = 100.0,
    client_downlink_mbps: float = 200.0, mips_override: float | None = None,
) -> float:
    """Lower bound of ``ET + NT`` over the resources of a profile (ignores queueing).

    ``mips_override`` is used by the preprocessor, where MI is expressed in
    standard-MIPS seconds and the tier capacity has to be converted the same way.
    """
    per_core_mips, node_bw, latency_ms = fastest_reference_capacity(profile)
    if mips_override is not None:
        per_core_mips = float(mips_override)
    exec_s = mi / per_core_mips
    upload_bw = min(client_uplink_mbps, node_bw)
    download_bw = min(client_downlink_mbps, node_bw)
    # Reference payload assumed small (0.5 MB in / 0.1 MB out) for the lower bound.
    input_mb, output_mb = 0.5, 0.1
    network_s = (input_mb * 8) / upload_bw + (output_mb * 8) / download_bw + 2 * latency_ms / 1000.0
    return exec_s + network_s


def _expand_jobs_to_tasks(
    jobs: pd.DataFrame,
    sampler: DistributionSampler,
    options: PreprocessOptions,
    profile: ResourceProfile,
    rng: np.random.Generator,
    lognormal_params: Dict[str, Any] | None = None,
) -> tuple[List[Task], float]:
    """Expand job rows into task records (one task per instance) and derive metrics."""
    tasks: List[Task] = []
    offsets = lognormal_params or {}
    memory_sigma = float(offsets.get("memory_sigma", 0.45))
    mi_scale = options.reference_mips_per_gcu / options.mips_standard
    mips_ref_tier = max(
        float(spec["cpu_capacity_mips"]) / max(1, int(spec["cpu_cores"]))
        for spec in profile.tiers.values()
    ) / mi_scale

    for job_row in jobs.itertuples(index=False):
        runtimes: Sequence[float] = job_row.runtimes
        num_tasks = len(runtimes)
        if num_tasks == 0:
            continue
        arrival = float(job_row.arrival_time) - options.window_start_s
        if arrival < 0:
            continue
        job_id = f"job-{int(job_row.line_no):07d}"
        for instance_index, runtime in enumerate(runtimes):
            if len(tasks) >= options.max_tasks:
                return tasks, mi_scale
            if runtime <= 0:
                continue
            runtime = min(float(runtime), options.runtime_cap_s)
            # Tasks of one job are submitted together; give each a small deterministic
            # stagger so per-task records are distinguishable (does not change the load).
            arrival_task = arrival + 0.001 * instance_index
            mi = fm.runtime_to_mi(runtime, gcu=options.reference_gcu) / options.work_scale

            # Memory: draw from the empirical distribution, then apply per-task noise.
            memory_mb = sampler.sample_memory_mb(rng) * float(
                np.exp(rng.normal(0.0, memory_sigma * 0.25))
            )
            memory_mb = float(np.clip(memory_mb, fm.MIN_MEMORY_MB, 32768.0))

            raw_priority = 200  # production jobs in the source file; class resampled below
            category = fm.category_from_trace(
                scheduling_class=None, raw_priority=raw_priority, runtime_seconds=runtime
            )
            network_sensitivity, cost_sensitivity = fm.category_sensitivity(category)
            input_mb, output_mb = fm.sample_io_sizes(category, rng)

            best_case = estimate_best_case_response(mi, profile, mips_override=mips_ref_tier)
            deadline, _ = fm.derive_deadline(
                arrival_task,
                best_case,
                slack_factor=options.slack_factor,
                jitter=options.deadline_jitter,
                rng=rng,
            )
            priority = sampler.sample_priority(rng)

            tasks.append(
                Task(
                    task_id=f"t{int(job_row.line_no):07d}-{instance_index:04d}",
                    job_id=job_id,
                    arrival_time=float(arrival_task),
                    mi=float(mi),
                    memory_mb=memory_mb,
                    input_mb=float(input_mb),
                    output_mb=float(output_mb),
                    deadline=float(deadline),
                    priority=priority,
                    category=category,
                    provenance=dict(PROVENANCE_MAP),
                    source_dataset=options.source_dataset,
                    source_record_id=f"{int(job_row.line_no)}:{instance_index}",
                    network_sensitivity=network_sensitivity,
                    cost_sensitivity=cost_sensitivity,
                )
            )
    return tasks, mi_scale


def tasks_to_frame(tasks: Iterable[Task]) -> pd.DataFrame:
    """Flatten tasks into the internal tabular schema (Parquet friendly)."""
    rows = []
    for t in tasks:
        rows.append(
            {
                "task_id": t.task_id,
                "job_id": t.job_id,
                "arrival_time": t.arrival_time,
                "mi": t.mi,
                "memory_mb": t.memory_mb,
                "input_mb": t.input_mb,
                "output_mb": t.output_mb,
                "deadline": t.deadline,
                "priority": t.priority,
                "category": t.category.value,
                "network_sensitivity": t.network_sensitivity,
                "cost_sensitivity": t.cost_sensitivity,
                "source_dataset": t.source_dataset,
                "source_record_id": t.source_record_id,
                "provenance": json.dumps(t.provenance, sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def frame_to_tasks(frame: pd.DataFrame) -> List[Task]:
    """Rebuild :class:`Task` objects from the internal tabular schema."""
    tasks: List[Task] = []
    for row in frame.itertuples(index=False):
        provenance = row.provenance
        if isinstance(provenance, str):
            provenance = json.loads(provenance)
        tasks.append(
            Task(
                task_id=str(row.task_id),
                job_id=str(row.job_id),
                arrival_time=float(row.arrival_time),
                mi=float(row.mi),
                memory_mb=float(row.memory_mb),
                input_mb=float(row.input_mb),
                output_mb=float(row.output_mb),
                deadline=float(row.deadline),
                priority=int(row.priority),
                category=TaskCategory(str(row.category)),
                provenance=dict(provenance),
                source_dataset=str(row.source_dataset),
                source_record_id=str(row.source_record_id),
                network_sensitivity=float(row.network_sensitivity),
                cost_sensitivity=float(row.cost_sensitivity),
            )
        )
    return tasks


def preprocess(
    config: ConfigBundle,
    *,
    jobs_source: str | Path = DEFAULT_JOBS_SOURCE,
    instance_source: str | Path | None = DEFAULT_INSTANCE_SOURCE,
    options: PreprocessOptions | None = None,
    resource_profile: str = "cloud_dominant_8c_2e",
    output_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    write: bool = True,
) -> tuple[List[Task], Dict[str, Any]]:
    """Run the preprocessing pipeline and return ``(tasks, manifest)``."""
    opts = options or PreprocessOptions()
    profile = config.resources.profile(resource_profile)
    rng = np.random.default_rng(opts.seed)

    records: List[SourceRecord] = []
    jobs, jobs_record = load_wilkes_jobs(
        jobs_source,
        min_arrival=opts.window_start_s,
        max_arrival=opts.window_start_s + opts.window_span_s,
        max_lines=opts.max_jobs,
    )
    records.append(jobs_record)

    sampler = DistributionSampler()
    instance_summary: Dict[str, Any] = {"used": False}
    if opts.use_instance_sample and instance_source and Path(instance_source).exists():
        frame, inst_record = load_instance_sample(instance_source)
        records.append(inst_record)
        sampler = DistributionSampler.from_instance_sample(frame)
        instance_summary = {
            "used": True,
            "n_rows": int(len(frame)),
            "file": inst_record.path,
            "priority_class_mix": sampler.as_dict()["priority_class_probabilities"],
            "observed_failure_rate": float(frame["failed"].mean())
            if "failed" in frame.columns else None,
        }

    jobs = jobs.sort_values("arrival_time").reset_index(drop=True)
    total_instances = int(jobs["num_tasks"].clip(lower=0).sum())
    if jobs.empty:
        raise ValueError("no jobs in the selected window; widen --window-s or --window-start")

    capped = 0
    for runtimes in jobs["runtimes"]:
        capped += int(sum(1 for r in runtimes if r > opts.runtime_cap_s))

    tasks, mi_scale = _expand_jobs_to_tasks(jobs, sampler, opts, profile, rng)
    if not tasks:
        raise ValueError("task expansion produced no tasks")
    tasks.sort(key=lambda t: (t.arrival_time, t.task_id))

    validate_tasks(tasks, strict=True)
    frame = tasks_to_frame(tasks)
    validate_task_frame(frame, strict=True)

    from src.data.dataset_loader import sha256_file  # local import to avoid cycles

    manifest: Dict[str, Any] = {
        "generated_by": "src/data/dataset_preprocessor.py",
        "options": opts.as_dict(),
        "resource_profile": profile.name,
        "assumptions": {
            "reference_mips_per_gcu": opts.reference_mips_per_gcu,
            "mips_standard": opts.mips_standard,
            "mi_scale": mi_scale,
            "work_scale": opts.work_scale,
            "note_on_mi": "mi = measured_runtime_s * 1000 / work_scale (standard MIPS-seconds, "
                          "time-compressed by work_scale); simulator uses ET = mi / MIPS_j * mi_scale",
            "normalised_ram_to_mb": fm.NORMALISED_RAM_TO_MB,
            "priority_thresholds": {
                "low_max": fm.PRIORITY_LOW_MAX,
                "medium_max": fm.PRIORITY_MEDIUM_MAX,
            },
            "category_rules": "docs/dataset_documentation.md §5",
            "note": "deadline, io sizes and instruction counts are derived/synthetic; "
                    "only arrivals, job ids and measured runtimes come from the trace",
        },
        "provenance_map": PROVENANCE_MAP,
        "sources": describe_sources(records),
        "instance_sample": instance_summary,
        "selection": {
            "jobs_in_window": int(len(jobs)),
            "task_instances_in_window": total_instances,
            "task_instances_used": int(len(tasks)),
            "runtimes_capped": capped,
            "runtime_cap_s": float(opts.runtime_cap_s),
        },
        "statistics": summarize_tasks(tasks),
        "config_hash": config.hash,
        "extra": {},
    }

    if write:
        out = Path(output_path) if output_path else PROCESSED_DIR / "borg2019_tasks_sample.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out, index=False)
        manifest["output"] = {"path": str(out), "sha256": sha256_file(out), "rows": int(len(frame))}
        mpath = Path(manifest_path) if manifest_path else PROCESSED_DIR / "dataset_manifest.json"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, default=str))
        LOGGER.info("wrote %s (%d tasks) and %s", out, len(frame), mpath)
    return tasks, manifest


def load_processed_tasks(path: str | Path) -> List[Task]:
    """Load and validate a processed task table."""
    frame = pd.read_parquet(path)
    validate_task_frame(frame, strict=True)
    return frame_to_tasks(frame)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Borg-2019 data into tasks")
    parser.add_argument("--window-start", type=float, default=3600.0)
    parser.add_argument("--window-s", type=float, default=7200.0)
    parser.add_argument("--max-tasks", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20240517)
    parser.add_argument("--profile", default="cloud_dominant_8c_2e")
    parser.add_argument("--jobs-source", default=str(DEFAULT_JOBS_SOURCE))
    parser.add_argument("--instance-source", default=str(DEFAULT_INSTANCE_SOURCE))
    parser.add_argument("--out", default=str(PROCESSED_DIR / "borg2019_tasks_sample.parquet"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    tasks, manifest = preprocess(
        config,
        jobs_source=args.jobs_source,
        instance_source=args.instance_source,
        options=PreprocessOptions(
            window_start_s=args.window_start,
            window_span_s=args.window_s,
            max_tasks=args.max_tasks,
            seed=args.seed,
        ),
        resource_profile=args.profile,
        output_path=args.out,
    )
    stats = manifest["statistics"]
    print(json.dumps({"n_tasks": stats["n_tasks"], "n_jobs": stats["n_jobs"],
                      "mi_median": stats["mi"]["median"],
                      "memory_median_mb": stats["memory_mb"]["median"],
                      "priority_counts": stats["priority_counts"],
                      "category_counts": stats["category_counts"]}, indent=2))


if __name__ == "__main__":
    _cli()
