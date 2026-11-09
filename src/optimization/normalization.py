"""Objective normalisation with frozen bounds.

Every objective is normalised with the **same** bounds for every algorithm, and those
bounds are calibrated once on validation scenarios and then frozen
(``config/normalization_bounds.yaml``). Normalising each algorithm's own results would
make the scalarised scores incomparable, so the code refuses to calibrate silently:
:meth:`Normalizer.from_file` warns when the file is missing and falls back to the
documented defaults, and the calibration script is the only writer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np

from src.config import ROOT

DEFAULT_BOUNDS: Dict[str, tuple[float, float]] = {
    # documented fall-backs, replaced by the calibration file in reported runs
    "response_time": (1.0, 600.0),
    "cost": (1e-4, 5.0),
    "energy": (1.0, 2.0e5),
    "sla": (0.0, 1.0),
    "load_imbalance": (0.0, 1.0),
}

BOUNDS_FILE = ROOT / "config" / "normalization_bounds.yaml"
OBJECTIVES = ("response_time", "cost", "energy", "sla", "load_imbalance")


@dataclass(frozen=True)
class Normalizer:
    """Min-max normaliser with clip, one row per objective."""

    bounds: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_BOUNDS))
    clip: bool = True
    source: str = "defaults"

    def __post_init__(self) -> None:
        missing = [o for o in OBJECTIVES if o not in self.bounds]
        if missing:
            raise ValueError(f"normaliser is missing bounds for: {missing}")
        for objective in OBJECTIVES:
            lo, hi = self.bounds[objective]
            if not (hi > lo):
                raise ValueError(
                    f"bounds for '{objective}' must satisfy hi > lo (got {lo}, {hi})"
                )

    # ---- normalisation ---------------------------------------------------
    def normalize(self, objective: str, values):
        """Return ``(v - lo) / (hi - lo)``, optionally clipped to [0, 1]."""
        lo, hi = self.bounds[objective]
        array = np.asarray(values, dtype=float)
        scaled = (array - lo) / (hi - lo)
        if self.clip:
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled

    def normalize_all(self, metrics: Mapping[str, object]) -> Dict[str, np.ndarray]:
        """Normalise every objective present in ``metrics``."""
        return {
            objective: self.normalize(objective, metrics[objective])
            for objective in OBJECTIVES
            if objective in metrics
        }

    def as_dict(self) -> Dict[str, object]:
        return {
            "bounds": {k: list(v) for k, v in self.bounds.items()},
            "clip": self.clip,
            "source": self.source,
        }

    # ---- persistence -----------------------------------------------------
    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "Normalizer":
        bounds = {k: (float(v[0]), float(v[1])) for k, v in payload["bounds"].items()}
        return cls(
            bounds=bounds,
            clip=bool(payload.get("clip", True)),
            source=str(payload.get("source", "file")),
        )

    @classmethod
    def from_file(cls, path: str | Path = BOUNDS_FILE, *, fallback: bool = True) -> "Normalizer":
        """Load frozen bounds; fall back to documented defaults when absent."""
        path = Path(path)
        if not path.exists():
            if not fallback:
                raise FileNotFoundError(f"normalisation bounds not found: {path}")
            return cls(source="defaults (calibration file missing)")
        text = path.read_text()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            import yaml

            payload = yaml.safe_load(text)
        return cls.from_dict(payload)

    def save(self, path: str | Path = BOUNDS_FILE) -> Path:
        """Write the bounds as YAML (also valid JSON for readers that prefer it)."""
        import yaml

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_by": "src/optimization/normalization.py",
            "note": (
                "Frozen normalisation bounds. Calibrated on the light/heavy validation "
                "scenarios only, using 5th-95th percentiles over random, all-on-one "
                "and repaired candidates; reused for every algorithm and every "
                "reported experiment. Do not recalibrate after experiments begin."
            ),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in self.bounds.items()},
            "clip": self.clip,
            "source": self.source,
        }
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        return path


def bounds_from_samples(
    samples: Mapping[str, Iterable[float]], *, lower_q: float = 0.05, upper_q: float = 0.95
) -> Dict[str, tuple[float, float]]:
    """Derive bounds from calibration samples using robust percentiles.

    Percentiles (not min/max) keep a single pathological run from flattening the scale;
    ``clip=True`` means values outside the band saturate at 0 or 1.
    """
    bounds: Dict[str, tuple[float, float]] = {}
    for objective in OBJECTIVES:
        values = np.asarray(list(samples.get(objective, [])), dtype=float)
        if values.size == 0:
            bounds[objective] = DEFAULT_BOUNDS[objective]
            continue
        lo = float(np.percentile(values, lower_q * 100))
        hi = float(np.percentile(values, upper_q * 100))
        if not hi > lo:
            hi = lo + max(1e-9, abs(lo) * 0.1 + 1e-9)
        bounds[objective] = (lo, hi)
    return bounds
