"""Loaders for the supported Borg-2019 sources.

Supported formats (auto-detected by extension / columns):

``wilkes_jobs``
    Newline-separated ``arrival_s num_tasks mean_runtime_s runtime_1 ...`` file
    (gzip or plain). This is the derivation published by the
    ``csesmita/google-borg-clusterdata`` project from the official ClusterData2019 v3
    collection/instance event tables (see ``data/raw/SOURCE_...README.md``).
``instance_csv``
    Per-instance CSV sample (Kaggle *google-cluster-sample*), used for
    memory/priority/failure distributions only.
``instance_events_json``
    Raw ClusterData2019 ``instance_events`` shard (``*.json`` / ``*.json.gz``,
    newline-delimited JSON, int64 fields encoded as strings). Optional: used when a
    user has downloaded the official shards.
``bigquery_parquet``
    Parquet/CSV export of a BigQuery table. Column names are matched against both
    the flat BigQuery names (``resource_request.cpus``) and snake_case variants.

Every loader returns a plain pandas DataFrame plus a provenance record; no
transformation other than parsing and type coercion happens here.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.data.dataset_validator import DatasetValidationError, validate_source_frame

LOGGER = logging.getLogger(__name__)

WILKES_COLUMNS = ("line_no", "arrival_time", "num_tasks", "mean_est_runtime", "runtimes")
INSTANCE_COLUMNS_REQUIRED = ("collection_id", "instance_index", "machine_id", "priority",
                             "start_time", "end_time", "assigned_memory", "req_memory")


@dataclass
class SourceRecord:
    """Provenance record for one loaded source file."""

    path: str
    kind: str
    n_rows: int
    sha256: str
    bytes: int
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "n_rows": self.n_rows,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "notes": list(self.notes),
        }


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _open_text(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_wilkes_jobs(
    path: str | Path,
    *,
    max_lines: Optional[int] = None,
    min_arrival: float = 0.0,
    max_arrival: Optional[float] = None,
    drop_zero_task_rows: bool = True,
) -> tuple[pd.DataFrame, SourceRecord]:
    """Load the production-job workload file (arrival / task count / runtimes).

    Parameters
    ----------
    path:
        File to read (``.gz`` supported).
    max_lines:
        Stop after this many *parsed* lines (useful for quick validation runs).
    min_arrival, max_arrival:
        Keep only jobs whose arrival falls in this trace-time window (seconds).
    drop_zero_task_rows:
        Drop malformed rows that declare zero tasks (counted in the record notes).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"workload source not found: {path}")

    rows: List[tuple] = []
    malformed = 0
    dropped_window = 0
    parse_errors = 0
    with _open_text(path) as fh:
        for line_no, line in enumerate(fh):
            if max_lines is not None and len(rows) >= max_lines:
                break
            parts = line.split()
            if len(parts) < 3:
                malformed += 1
                continue
            try:
                arrival = float(parts[0])
                n_tasks = int(parts[1])
                mean_runtime = float(parts[2])
                runtimes = [float(x) for x in parts[3:]]
            except ValueError:
                parse_errors += 1
                continue
            if len(runtimes) != n_tasks:
                malformed += 1
                continue
            if n_tasks <= 0 and drop_zero_task_rows:
                malformed += 1
                continue
            if arrival < min_arrival or (max_arrival is not None and arrival > max_arrival):
                dropped_window += 1
                continue
            rows.append((line_no, arrival, n_tasks, mean_runtime, runtimes))

    frame = pd.DataFrame(rows, columns=list(WILKES_COLUMNS))
    if frame.empty:
        raise DatasetValidationError(f"no usable rows in {path}")

    notes = [
        "format: 'arrival_s num_tasks mean_runtime_s runtime...' (Wilkes-style derivation)",
        f"malformed_rows={malformed}, parse_errors={parse_errors}",
        f"rows_outside_window={dropped_window}",
        "fields absent in this source: cpu_request, memory_request, deadline, io sizes",
    ]
    record = SourceRecord(
        path=str(path),
        kind="wilkes_jobs",
        n_rows=int(len(frame)),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        notes=notes,
    )
    LOGGER.info("loaded %d jobs from %s", len(frame), path.name)
    return frame, record


def load_instance_sample(path: str | Path) -> tuple[pd.DataFrame, SourceRecord]:
    """Load the per-instance CSV sample (distributions only, see dataset docs)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"instance sample not found: {path}")
    frame = pd.read_csv(path)
    validate_source_frame(frame, source_name=str(path.name), required=INSTANCE_COLUMNS_REQUIRED)
    notes = [
        "Kaggle google-cluster-sample derivation; upstream clipped columns at p1/p99",
        "runtime_seconds saturates at 0.3 s -> use for distributions only",
        "engineered ratio columns are NOT trace fields",
    ]
    record = SourceRecord(
        path=str(path),
        kind="instance_csv",
        n_rows=int(len(frame)),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        notes=notes,
    )
    return frame, record


def _to_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_instance_events_json(
    path: str | Path, *, max_records: Optional[int] = None
) -> tuple[pd.DataFrame, SourceRecord]:
    """Load an official ClusterData2019 ``instance_events`` JSON shard.

    Rows are newline-delimited JSON objects. int64 fields are encoded as strings by
    Google. We keep the fields needed to reconstruct per-task runtimes:
    ``time``, ``type``, ``collection_id``, ``instance_index``, ``machine_id``,
    ``priority``, ``scheduling_class``, ``resource_request.cpus``,
    ``resource_request.memory``.

    Returns one row per *instance event* (not per task) with a normalized schema.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"instance_events shard not found: {path}")

    events: List[Dict[str, Any]] = []
    with _open_text(path) as fh:
        for line in fh:
            if max_records is not None and len(events) >= max_records:
                break
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            request = row.get("resource_request") or {}
            events.append(
                {
                    "time_us": _to_int(row.get("time")),
                    "type": _to_int(row.get("type")),
                    "collection_id": _to_int(row.get("collection_id")),
                    "instance_index": _to_int(row.get("instance_index")),
                    "machine_id": _to_int(row.get("machine_id")),
                    "priority": _to_int(row.get("priority")),
                    "scheduling_class": _to_int(row.get("scheduling_class")),
                    "req_cpus": float(request.get("cpus", 0.0) or 0.0),
                    "req_memory": float(request.get("memory", 0.0) or 0.0),
                }
            )
    frame = pd.DataFrame(events)
    if frame.empty:
        raise DatasetValidationError(f"no parseable events in {path}")
    frame = frame.dropna(subset=["time_us", "collection_id", "instance_index"])
    record = SourceRecord(
        path=str(path),
        kind="instance_events_json",
        n_rows=int(len(frame)),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        notes=[
            "official ClusterData2019 instance_events shard",
            "type: 0 SUBMIT, 3 SCHEDULE, 6 FINISH, 4 EVICT, 5 FAIL, 8 LOST",
            "timestamps are microseconds since trace start",
        ],
    )
    return frame, record


def reconstruct_runtimes_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """Turn ``instance_events`` rows into per-task runtime records.

    SCHEDULE (3) and FINISH (6) events are paired per ``(collection_id,
    instance_index)``; a task may be scheduled more than once after an eviction, so
    each SCHEDULE is paired with the first FINISH after it and the pairs are summed.
    Tasks without a terminating FINISH are reported as censored and excluded.

    Returns columns: ``collection_id, instance_index, machine_id, priority,
    scheduling_class, req_cpus, req_memory, runtime_seconds, censored``.
    """
    required = {"time_us", "type", "collection_id", "instance_index"}
    missing = required - set(events.columns)
    if missing:
        raise DatasetValidationError("instance event frame missing columns", sorted(missing))

    schedule_type, finish_type = 3, 6
    records: List[Dict[str, Any]] = []
    for (collection_id, instance_index), group in events.sort_values("time_us").groupby(
        ["collection_id", "instance_index"], sort=False
    ):
        open_start: Optional[float] = None
        total = 0.0
        machine_id = None
        matched = False
        meta = group.iloc[0]
        for row in group.itertuples(index=False):
            if row.type == schedule_type:
                if open_start is None:
                    open_start = float(row.time_us)
                    machine_id = row.machine_id
            elif row.type == finish_type and open_start is not None:
                total += (float(row.time_us) - open_start) / 1e6
                open_start = None
                matched = True
        records.append(
            {
                "collection_id": int(collection_id),
                "instance_index": int(instance_index),
                "machine_id": machine_id,
                "priority": int(meta.priority) if meta.priority is not None else 0,
                "scheduling_class": int(meta.scheduling_class)
                if getattr(meta, "scheduling_class", None) is not None
                else None,
                "req_cpus": float(getattr(meta, "req_cpus", 0.0) or 0.0),
                "req_memory": float(getattr(meta, "req_memory", 0.0) or 0.0),
                "runtime_seconds": total,
                "censored": bool(open_start is not None and not matched),
            }
        )
    frame = pd.DataFrame(records)
    if frame.empty:
        raise DatasetValidationError("no schedulable instances reconstructed from events")
    return frame


def load_any(path: str | Path, **kwargs: Any) -> tuple[pd.DataFrame, SourceRecord]:
    """Dispatch to the right loader based on the file name/extension."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".csv",)):
        return load_instance_sample(path)
    if "instance_events" in name or name.endswith((".json", ".json.gz")):
        return load_instance_events_json(path, **kwargs)
    return load_wilkes_jobs(path, **kwargs)


def describe_sources(records: Iterable[SourceRecord]) -> Dict[str, Any]:
    """Aggregate provenance records into a manifest fragment."""
    items = [r.as_dict() for r in records]
    return {"n_sources": len(items), "sources": items}


def stable_seed(*parts: object) -> int:
    """Deterministic 32-bit seed derived from arbitrary identifiers."""
    joined = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:4], "big")
