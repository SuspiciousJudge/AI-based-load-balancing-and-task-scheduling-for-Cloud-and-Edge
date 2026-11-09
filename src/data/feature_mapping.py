"""Mapping rules between raw Borg trace fields and the internal task schema.

Every function here implements a *documented* transformation from
``docs/dataset_documentation.md`` §5. Nothing is guessed at runtime: constants are
named, and each rule states whether its output is original, derived or synthetic.

Reference assumptions (documented, configurable where it matters):

``REFERENCE_MIPS_PER_GCU``
    Borg 2019 normalises CPU into Google Compute Units (GCU) whose absolute speed
    depends on the machine platform, which the trace does not reveal. We declare that
    one GCU corresponds to **one reference core = 1 000 MIPS**, which is exactly the
    per-core capacity of the Cloud VM tiers in ``config/resources.yaml``. This is a
    simulator assumption, not a trace property. Its purpose is that a task's
    execution time on a reference core reproduces the runtime measured in the trace,
    which keeps the workload realistic in absolute terms.
``NORMALISED_RAM_TO_MB``
    ``resource_request.memory`` is a normalized RAM quantity. Mapping factor is
    anchored on the empirical p99 of the published instance sample (0.104 -> 8 GB),
    i.e. 1.0 -> 79 000 MB; see the constant definition for the full reasoning.
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, Tuple

from src.models.task import ProvenanceSource, TaskCategory

REFERENCE_MIPS_PER_GCU: float = 1000.0

# Memory conversion. The trace exposes ``resource_request.memory`` normalized so that
# 1.0 corresponds to the reference machine's RAM. The published Kaggle sample of the
# same trace has a maximum normalized request of 0.286 (see
# results/tables/phase1_dataset_profile.md), so treating 1.0 as 1024 MB would make the
# largest real request ~293 MB -- far too small for the 4-16 GB VMs in the resource
# configuration. We therefore map normalized RAM to MB with a divisor empirically
# anchored on the sample's 99th percentile: p99 = 0.104 maps to 8 GB, i.e.
# 1 normalized unit = 79 GB. With sigma ~0.35 around it this yields a median of a few
# hundred MB and a tail that exercises the large VMs, which is the memory profile the
# scheduler has to handle. This is a documented *assumption*, not a trace fact.
NORMALISED_RAM_TO_MB: float = 79_000.0

MIN_MEMORY_MB: float = 8.0
MAX_MEMORY_MB: float = 16384.0
MIN_INPUT_MB: float = 0.01
MAX_INPUT_MB: float = 512.0

# Borg priority thresholds. The trace uses integer priorities from 0 (lowest,
# best-effort/free tier) up to 450 (highest). Documented classes used here:
#   p < 100  -> low      (best-effort / batch, includes priority 0)
#   100 <= p < 200 -> medium (normal production services)
#   p >= 200 -> high     (production / latency sensitive / monitoring)
PRIORITY_LOW_MAX: int = 99
PRIORITY_MEDIUM_MAX: int = 199

# Category rules use latency sensitivity (scheduling_class 0..3) when available,
# otherwise priority + runtime shape. Category -> (network sensitivity, cost sensitivity).
CATEGORY_SENSITIVITY: Dict[TaskCategory, Tuple[float, float]] = {
    TaskCategory.INTERACTIVE: (0.90, 0.35),
    TaskCategory.BATCH: (0.20, 0.55),
    TaskCategory.DATA_INTENSIVE: (0.75, 0.70),
    TaskCategory.BEST_EFFORT: (0.10, 0.90),
}

# Input size ranges (MB, log-normal median) per category. These are *synthetic*
# scenario parameters chosen so that transfer time stays well below runtime at the
# reference bandwidth of the configured resources.
CATEGORY_IO_PROFILE: Dict[TaskCategory, Tuple[float, float, float]] = {
    # category: (median input MB, sigma of log, output/input ratio)
    TaskCategory.INTERACTIVE: (0.25, 0.60, 0.30),
    TaskCategory.BATCH: (8.0, 1.00, 0.10),
    TaskCategory.DATA_INTENSIVE: (64.0, 0.80, 0.05),
    TaskCategory.BEST_EFFORT: (2.0, 0.90, 0.20),
}


def priority_class(raw_priority: int) -> int:
    """Map a Borg priority value to the 3-class internal priority {0,1,2}."""
    if raw_priority <= PRIORITY_LOW_MAX:
        return 0
    if raw_priority <= PRIORITY_MEDIUM_MAX:
        return 1
    return 2


def priority_class_name(value: int) -> str:
    """Human readable priority class label."""
    return {0: "low", 1: "medium", 2: "high"}.get(value, "unknown")


def runtime_to_mi(runtime_seconds: float, gcu: float = 1.0) -> float:
    """Derive the instruction count (MI) from a measured runtime.

    ``MI = runtime_s * REFERENCE_MIPS_PER_GCU * gcu`` where ``gcu`` is the task's
    requested CPU in GCU (default 1.0 when the source has no CPU request, as is the
    case for the production-job workload file).
    """
    if runtime_seconds <= 0:
        raise ValueError(f"runtime must be positive to derive MI (got {runtime_seconds})")
    if gcu <= 0:
        raise ValueError(f"gcu must be positive (got {gcu})")
    return float(runtime_seconds) * REFERENCE_MIPS_PER_GCU * float(gcu)


def normalized_ram_to_mb(normalized_memory: float, *, gcu: float = 1.0) -> float:
    """Convert normalized trace RAM to MB, with a floor.

    When the source provides no memory request, ``gcu`` is used as a proxy with the
    documented assumption that 1 GCU of request implies ~1 GB of memory request
    (the ratio observed in the instance sample: median request ~0.0033 CPU vs
    ~0.0033 memory, i.e. roughly 1:1).
    """
    value = float(normalized_memory)
    if value <= 0:
        value = float(gcu) if gcu > 0 else MIN_MEMORY_MB / NORMALISED_RAM_TO_MB
    return min(MAX_MEMORY_MB, max(MIN_MEMORY_MB, value * NORMALISED_RAM_TO_MB))


def category_from_trace(
    *,
    scheduling_class: int | None,
    raw_priority: int,
    runtime_seconds: float,
) -> TaskCategory:
    """Rule-based task category (a label of convenience, not a Google label).

    Rules (documented simulation rules, applied in order):

    * latency-sensitive scheduling class (>= 2) -> ``interactive``
    * runtime < 30 s -> ``interactive`` (short, latency-sensitive shape)
    * runtime >= 600 s -> ``data_intensive`` (long-running transfer-heavy shape)
    * low priority (<= 99) -> ``best_effort``
    * otherwise -> ``batch``

    The production-job source only contains priority-200 jobs, so ``best_effort`` is
    reached mainly when the priority class is resampled from the instance sample; the
    class is therefore documented as *derived*, not measured.
    """
    if scheduling_class is not None and scheduling_class >= 2:
        return TaskCategory.INTERACTIVE
    if runtime_seconds < 30.0:
        return TaskCategory.INTERACTIVE
    if runtime_seconds >= 600.0:
        return TaskCategory.DATA_INTENSIVE
    if raw_priority <= PRIORITY_LOW_MAX:
        return TaskCategory.BEST_EFFORT
    return TaskCategory.BATCH


def category_sensitivity(category: TaskCategory) -> Tuple[float, float]:
    """Return ``(network_sensitivity, cost_sensitivity)`` for a category."""
    return CATEGORY_SENSITIVITY[category]


def sample_io_sizes(
    category: TaskCategory, rng, *, cap_mb: float = MAX_INPUT_MB
) -> Tuple[float, float]:
    """Draw synthetic input/output sizes for a category (log-normal around the median)."""
    median, sigma, ratio = CATEGORY_IO_PROFILE[category]
    draw = rng.lognormal(mean=math.log(median), sigma=sigma)
    input_mb = max(MIN_INPUT_MB, min(cap_mb, draw))
    output_mb = max(MIN_INPUT_MB, input_mb * ratio)
    return float(input_mb), float(output_mb)


def derive_deadline(
    arrival_time: float,
    best_case_response: float,
    *,
    slack_factor: float,
    jitter: float,
    rng,
) -> Tuple[float, float]:
    """Synthetic relative deadline: ``A_i + slack_factor * R^min_i * (1 + jitter*U)``.

    Returns ``(deadline, used_slack_factor)``. ``U`` is uniform in [-1, 1], so the
    jitter is symmetric. ``best_case_response`` is the minimum achievable response
    time on the configured infrastructure, which keeps deadlines *tight but
    achievable* instead of arbitrary.
    """
    if best_case_response <= 0:
        raise ValueError("best_case_response must be positive")
    if slack_factor <= 1.0:
        raise ValueError("slack_factor must be > 1 so that the deadline is after arrival")
    draw = 1.0 + jitter * rng.uniform(-1.0, 1.0)
    factor = max(1.01, slack_factor * draw)
    return arrival_time + factor * best_case_response, factor


def provenance_tag(source: ProvenanceSource) -> str:
    """String form of a provenance tag (stable in Parquet/JSON output)."""
    return source.value


def stable_record_id(*parts: object) -> str:
    """Short, stable hash used as ``source_record_id`` when no line number exists."""
    joined = "|".join(str(p) for p in parts)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:16]


def task_category_from_string(value: str) -> TaskCategory:
    """Parse a category name, raising a clear error for unknown values."""
    try:
        return TaskCategory(value)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"unknown task category '{value}'") from exc
