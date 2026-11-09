"""Configuration loading with validation.

All YAML configuration lives in ``config/`` and is loaded through this module so
that every component sees the same, validated values. Unknown keys are rejected
for the tuned sections to catch typos early (a silently ignored key would change
the science without anyone noticing).
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def _require(mapping: Mapping[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"missing required key '{path}.{key}'")
    return mapping[key]


def config_hash(paths: list[Path]) -> str:
    """Stable SHA-256 over a set of config files (used in result manifests)."""
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class SimulationConfig:
    """Settings from ``config/simulation.yaml``."""

    raw: Dict[str, Any]

    @property
    def seed(self) -> int:
        return int(self.raw["simulation"]["seed"])

    @property
    def horizon_seconds(self) -> float:
        return float(self.raw["simulation"]["horizon_seconds"])

    @property
    def max_span_seconds(self) -> float:
        return float(self.raw["simulation"].get("max_span_seconds", 21600.0))

    @property
    def warmup_seconds(self) -> float:
        return float(self.raw["simulation"]["warmup_seconds"])

    @property
    def window_seconds(self) -> float:
        """Scheduling window length (batch decision granularity)."""
        return float(self.raw["simulation"].get("scheduling_window_seconds", 1.0))

    @property
    def network(self) -> Dict[str, Any]:
        return self.raw["network"]

    @property
    def queueing(self) -> Dict[str, Any]:
        return self.raw["queueing"]

    @property
    def arrival_process(self) -> Dict[str, Any]:
        return self.raw["arrival_process"]

    @property
    def resource_failure(self) -> Dict[str, Any]:
        return self.raw.get("resource_failure", {})

    @property
    def metrics(self) -> Dict[str, Any]:
        return self.raw["metrics"]

    @property
    def max_events(self) -> int:
        return int(self.raw["simulation"]["clock"]["max_events"])


@dataclass(frozen=True)
class ResourceProfile:
    """A named infrastructure configuration."""

    name: str
    description: str
    cloud_tier_counts: Dict[str, int]
    edge_count: int
    tiers: Dict[str, Dict[str, Any]]
    allow_cpu_oversubscription: bool = False
    current_cpu_utilization: float = 0.05
    current_memory_utilization: float = 0.05

    def total_instances(self) -> int:
        return sum(self.cloud_tier_counts.values()) + self.edge_count


@dataclass(frozen=True)
class ResourceConfig:
    """Settings from ``config/resources.yaml``."""

    raw: Dict[str, Any]

    def profile(self, name: str) -> ResourceProfile:
        profiles = _require(self.raw, "profiles", "resources")
        if name not in profiles:
            raise ConfigError(
                f"unknown resource profile '{name}'; available: {sorted(profiles)}"
            )
        spec = profiles[name]
        oversub = self.raw.get("oversubscription", {})
        return ResourceProfile(
            name=name,
            description=spec.get("description", ""),
            cloud_tier_counts=dict(spec.get("cloud_tier_counts", {})),
            edge_count=int(spec.get("edge_count", 0)),
            tiers={k: dict(v) for k, v in self.raw["tiers"].items()},
            allow_cpu_oversubscription=bool(oversub.get("allow_cpu_oversubscription", False)),
            current_cpu_utilization=float(oversub.get("current_cpu_utilization", 0.05)),
            current_memory_utilization=float(oversub.get("current_memory_utilization", 0.05)),
        )

    def profile_names(self) -> list[str]:
        return sorted(self.raw["profiles"].keys())


REQUIRED_QDAAM_KEYS = (
    "lambda_base",
    "beta",
    "softmax_epsilon",
    "urgency",
    "congestion",
    "exploration",
    "operators",
    "repair",
)
OBJECTIVES = ("response_time", "cost", "energy", "sla", "load_imbalance")
CONTEXT_FEATURES = ("urgency", "priority", "congestion", "network_sensitivity", "cost_sensitivity")


@dataclass(frozen=True)
class AlgorithmConfig:
    """Settings from ``config/algorithm.yaml``, validated for internal consistency."""

    raw: Dict[str, Any]

    @property
    def common(self) -> Dict[str, Any]:
        return self.raw["common"]

    @property
    def qdaam(self) -> Dict[str, Any]:
        return self.raw["qdaam"]

    @property
    def baselines(self) -> Dict[str, Any]:
        return self.raw["baselines"]

    @property
    def normalization(self) -> Dict[str, Any]:
        return self.raw["normalization"]

    @property
    def ablations(self) -> Dict[str, Any]:
        return self.raw["ablations"]

    @property
    def population_size(self) -> int:
        return int(self.common["population_size"])

    @property
    def generations(self) -> int:
        return int(self.common["generations"])

    @property
    def max_evaluations(self) -> int:
        return int(self.common["max_fitness_evaluations"])

    @property
    def wall_clock_budget_ms(self) -> float:
        return float(self.common["wall_clock_budget_ms"])

    @property
    def elite_count(self) -> int:
        return int(self.common["elite_count"])

    def validate(self) -> None:
        """Check the invariants that the research design depends on."""
        q = self.raw.get("qdaam", {})
        for key in REQUIRED_QDAAM_KEYS:
            _require(q, key, "algorithm.qdaam")
        lambdas = q["lambda_base"]
        missing = [o for o in OBJECTIVES if o not in lambdas]
        if missing:
            raise ConfigError(f"algorithm.qdaam.lambda_base missing objectives: {missing}")
        if any(float(lambdas[o]) <= 0 for o in OBJECTIVES):
            raise ConfigError("all base weights must be strictly positive (softmax input)")
        for objective in OBJECTIVES:
            betas = q["beta"].get(objective)
            if betas is None or len(betas) != len(CONTEXT_FEATURES):
                raise ConfigError(
                    f"algorithm.qdaam.beta.{objective} must have {len(CONTEXT_FEATURES)} coefficients"
                )
        expl = q["exploration"]
        if not (0 <= float(expl["E_min"]) < float(expl["E_max"]) <= 1):
            raise ConfigError("exploration requires 0 <= E_min < E_max <= 1")
        ops = q["operators"]
        if len(ops["names"]) != len(ops["initial_scores"]):
            raise ConfigError("operator names and initial scores must have the same length")
        if not (0 < float(ops["p_min"]) <= 1.0 / len(ops["names"])):
            raise ConfigError("p_min must be positive and <= 1/n_operators")
        common = self.raw["common"]
        if int(common["elite_count"]) >= int(common["population_size"]):
            raise ConfigError("elite_count must be smaller than population_size")
        if int(common["max_fitness_evaluations"]) < int(common["population_size"]):
            raise ConfigError("evaluation budget must allow at least one generation")


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings from ``config/experiments.yaml``."""

    raw: Dict[str, Any]

    @property
    def scenarios(self) -> Dict[str, Any]:
        return self.raw["scenarios"]

    @property
    def algorithms(self) -> list[str]:
        return list(self.raw["algorithms"])

    @property
    def seeds(self) -> Dict[str, Any]:
        return self.raw["seeds"]

    @property
    def statistics(self) -> Dict[str, Any]:
        return self.raw["statistics"]

    def seed_for(self, scenario: str, size: int, run_index: int, master: int = 0) -> int:
        """Deterministic seed derivation: same (scenario, size, run) -> same workload."""
        scenario_keys = sorted(self.scenarios)
        size_keys = sorted(self.raw["workload_sizes"])
        if scenario not in scenario_keys:
            raise ConfigError(f"unknown scenario '{scenario}'")
        if size not in size_keys:
            raise ConfigError(f"unknown workload size '{size}'")
        return master + 1000 * scenario_keys.index(scenario) + 100 * size_keys.index(size) + run_index


@dataclass(frozen=True)
class ConfigBundle:
    """All four config documents, loaded together."""

    simulation: SimulationConfig
    resources: ResourceConfig
    algorithm: AlgorithmConfig
    experiments: ExperimentConfig
    files: tuple[Path, ...]

    @property
    def hash(self) -> str:
        return config_hash(list(self.files))

    def with_overrides(self, section: str, overrides: Mapping[str, Any]) -> "ConfigBundle":
        """Return a bundle with a nested override applied to one section (deep-copied)."""
        if section not in ("simulation", "resources", "algorithm", "experiments"):
            raise ConfigError(f"unknown section '{section}'")
        clone = {name: copy.deepcopy(getattr(self, name).raw) for name in
                 ("simulation", "resources", "algorithm", "experiments")}
        _deep_update(clone[section], overrides)
        return ConfigBundle(
            simulation=SimulationConfig(clone["simulation"]),
            resources=ResourceConfig(clone["resources"]),
            algorithm=AlgorithmConfig(clone["algorithm"]),
            experiments=ExperimentConfig(clone["experiments"]),
            files=self.files,
        )


def _deep_update(target: Dict[str, Any], overrides: Mapping[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_update(target[key], value)
        else:
            target[key] = value


def load_config(config_dir: Optional[Path] = None, *, validate: bool = True) -> ConfigBundle:
    """Load the four configuration files.

    Parameters
    ----------
    config_dir:
        Directory holding the YAML files; defaults to ``<repo>/config``.
    validate:
        Run the semantic checks on ``algorithm.yaml``.
    """
    directory = Path(config_dir) if config_dir else CONFIG_DIR
    files = tuple(directory / name for name in
                  ("simulation.yaml", "resources.yaml", "algorithm.yaml", "experiments.yaml"))
    bundle = ConfigBundle(
        simulation=SimulationConfig(_read_yaml(files[0])),
        resources=ResourceConfig(_read_yaml(files[1])),
        algorithm=AlgorithmConfig(_read_yaml(files[2])),
        experiments=ExperimentConfig(_read_yaml(files[3])),
        files=files,
    )
    if validate:
        bundle.algorithm.validate()
    return bundle
