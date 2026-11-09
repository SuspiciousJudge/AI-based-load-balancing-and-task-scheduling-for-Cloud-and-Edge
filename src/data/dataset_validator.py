"""Validation of raw dataset sources and of generated workloads.

Two levels:

1. :func:`validate_source_columns` / :func:`validate_source_frame` check that a raw
   source contains the columns it claims to have, before any transformation.
2. :func:`validate_tasks` / :func:`validate_task_frame` check the internal task
   representation (one :class:`~src.models.task.Task` per row) against the schema.

Validation never repairs data silently: it either raises
:class:`DatasetValidationError` with an actionable message, or returns a report of
non-fatal findings (e.g. how many rows were rejected and why).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Sequence

from src.models.task import Task

INTERNAL_TASK_COLUMNS: tuple[str, ...] = (
    "task_id",
    "job_id",
    "arrival_time",
    "mi",
    "memory_mb",
    "input_mb",
    "output_mb",
    "deadline",
    "priority",
    "category",
    "network_sensitivity",
    "cost_sensitivity",
    "source_dataset",
    "source_record_id",
    "provenance",
)

INTEGER_COLUMNS = ("priority",)
FLOAT_COLUMNS = (
    "arrival_time",
    "mi",
    "memory_mb",
    "input_mb",
    "output_mb",
    "deadline",
    "network_sensitivity",
    "cost_sensitivity",
)
REQUIRED_STRING_COLUMNS = ("task_id", "job_id", "category", "source_dataset", "source_record_id")


class DatasetValidationError(ValueError):
    """Raised when a dataset violates the documented contract."""

    def __init__(self, message: str, findings: Sequence[str] | None = None) -> None:
        self.findings = list(findings or [])
        detail = message if not self.findings else f"{message}: " + "; ".join(self.findings[:8])
        super().__init__(detail)


@dataclass
class ValidationReport:
    """Outcome of a non-fatal validation pass."""

    n_checked: int = 0
    n_rejected: int = 0
    reasons: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def reject(self, reason: str) -> None:
        self.n_rejected += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    @property
    def ok(self) -> bool:
        return self.n_rejected == 0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_checked": self.n_checked,
            "n_rejected": self.n_rejected,
            "reasons": dict(self.reasons),
            "warnings": list(self.warnings),
        }


def validate_source_columns(
    columns: Iterable[str], *, required: Sequence[str], source_name: str
) -> None:
    """Ensure a raw source contains its documented columns."""
    present = set(columns)
    missing = [c for c in required if c not in present]
    if missing:
        raise DatasetValidationError(
            f"source '{source_name}' is missing required columns",
            [f"missing: {', '.join(missing)}", f"present: {', '.join(sorted(present))}"],
        )


def validate_source_frame(df, *, source_name: str, required: Sequence[str]) -> Dict[str, Any]:
    """Validate a raw source frame without modifying it; returns a summary dict."""
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError(f"source '{source_name}' must be a pandas DataFrame")
    if df.empty:
        raise DatasetValidationError(f"source '{source_name}' is empty")
    validate_source_columns(df.columns, required=required, source_name=source_name)
    summary: Dict[str, Any] = {
        "source": source_name,
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "null_counts": {str(c): int(df[c].isna().sum()) for c in df.columns},
    }
    duplicated = int(df.duplicated().sum())
    if duplicated:
        summary["duplicate_rows"] = duplicated
    return summary


def validate_task(task: Task, report: ValidationReport | None = None) -> List[str]:
    """Validate a single task; optionally accumulate findings in ``report``."""
    errors = task.validate()
    if report is not None:
        report.n_checked += 1
        for err in errors:
            report.reject(err.split(": ", 1)[-1] if ": " in err else err)
    return errors


def validate_tasks(tasks: Sequence[Task], *, strict: bool = True) -> ValidationReport:
    """Validate a collection of tasks.

    With ``strict=True`` any invalid task raises; with ``strict=False`` invalid tasks
    are counted in the report and the caller decides what to do with them.
    """
    report = ValidationReport()
    ids: set[str] = set()
    for task in tasks:
        report.n_checked += 1
        errors = task.validate()
        if errors:
            for err in errors:
                report.reject(err)
            if strict:
                raise DatasetValidationError(f"invalid task {task.task_id}", errors)
        if task.task_id in ids:
            report.reject(f"duplicate task_id {task.task_id}")
            if strict:
                raise DatasetValidationError(f"duplicate task_id {task.task_id}")
        ids.add(task.task_id)
    if not tasks:
        raise DatasetValidationError("task collection is empty")
    return report


def validate_task_frame(df, *, strict: bool = True) -> ValidationReport:
    """Validate the tabular form of the internal task schema."""
    import numpy as np
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError("task table must be a pandas DataFrame")
    if df.empty:
        raise DatasetValidationError("task table is empty")
    missing = [c for c in INTERNAL_TASK_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetValidationError("task table is missing internal columns", missing)

    report = ValidationReport()
    report.n_checked = int(len(df))
    for column in REQUIRED_STRING_COLUMNS:
        bad = df[column].isna() | (df[column].astype(str).str.len() == 0)
        if bad.any():
            report.n_rejected += int(bad.sum())
            report.reject(f"{column}: empty or null")
    for column in FLOAT_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        non_finite = ~np.isfinite(values)
        if non_finite.any():
            report.n_rejected += int(non_finite.sum())
            report.reject(f"{column}: non-finite")
    for column in INTEGER_COLUMNS:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any():
            report.n_rejected += int(values.isna().sum())
            report.reject(f"{column}: not numeric")

    invalid_rows = (df["mi"] <= 0) | (df["memory_mb"] <= 0) | (df["arrival_time"] < 0)
    if invalid_rows.any():
        report.n_rejected += int(invalid_rows.sum())
        report.reject("non-positive mi/memory or negative arrival")
    late_deadline = df["deadline"] <= df["arrival_time"]
    if late_deadline.any():
        report.n_rejected += int(late_deadline.sum())
        report.reject("deadline not after arrival")
    duplicate_ids = int(df["task_id"].duplicated().sum())
    if duplicate_ids:
        report.n_rejected += duplicate_ids
        report.reject("duplicate task_id")
    out_of_range = (
        (df["network_sensitivity"] < 0)
        | (df["network_sensitivity"] > 1)
        | (df["cost_sensitivity"] < 0)
        | (df["cost_sensitivity"] > 1)
    )
    if out_of_range.any():
        report.n_rejected += int(out_of_range.sum())
        report.reject("sensitivity outside [0,1]")
    priorities = set(pd.to_numeric(df["priority"], errors="coerce").dropna().astype(int))
    if not priorities <= {0, 1, 2}:
        report.n_rejected += 1
        report.reject(f"unexpected priority classes: {sorted(priorities - {0, 1, 2})}")

    if report.n_rejected and strict:
        raise DatasetValidationError("task table failed validation", list(report.reasons))
    return report


def summarize_tasks(tasks: Sequence[Task]) -> Dict[str, Any]:
    """Descriptive statistics of a validated task collection (used in the manifest)."""
    import numpy as np

    if not tasks:
        raise DatasetValidationError("cannot summarise an empty task collection")
    mi = np.array([t.mi for t in tasks], dtype=float)
    mem = np.array([t.memory_mb for t in tasks], dtype=float)
    arr = np.array([t.arrival_time for t in tasks], dtype=float)
    slack = np.array([t.deadline - t.arrival_time for t in tasks], dtype=float)
    prio = np.array([t.priority for t in tasks], dtype=int)
    cats: Dict[str, int] = {}
    for t in tasks:
        cats[t.category.value] = cats.get(t.category.value, 0) + 1

    def q(values: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(values.min()),
            "p05": float(np.percentile(values, 5)),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }

    return {
        "n_tasks": len(tasks),
        "n_jobs": len({t.job_id for t in tasks}),
        "mi": q(mi),
        "memory_mb": q(mem),
        "arrival_time": q(arr),
        "deadline_slack_s": q(slack),
        "priority_counts": {str(p): int((prio == p).sum()) for p in (0, 1, 2)},
        "category_counts": cats,
        "sources": sorted({t.source_dataset for t in tasks}),
        "all_finite": bool(all(math.isfinite(v) for v in (mi.sum(), mem.sum(), arr.sum()))),
    }
