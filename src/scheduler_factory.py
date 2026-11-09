"""Scheduler registry: maps algorithm names from the configs to concrete classes.

Every scheduler is constructed through :func:`build_scheduler` so that all
metaheuristics share exactly the same ``SchedulerSettings`` (seed, normaliser,
search budget) and therefore cannot be accused of unequal tuning.

Registered names (``config/experiments.yaml -> algorithms``):

===================  ==========================================================
``fcfs``             first come, first served
``round_robin``      round robin
``least_loaded``     least loaded (minimum estimated completion time)
``min_min``          Min-Min (windowed)
``ga``               standard GA, fixed scalarisation weights
``pso``              standard discrete PSO, fixed scalarisation weights
``adaptive_weight_ga``  GA search + QDAAM adaptive weights (ablation control)
``qdaam``            the proposed scheduler (Phase 5; not yet registered)
===================  ==========================================================
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from src.baselines.common import SchedulerSettings
from src.baselines.fcfs import FCFSScheduler
from src.baselines.genetic_algorithm import AdaptiveWeightGAScheduler, GeneticAlgorithmScheduler
from src.baselines.least_loaded import LeastLoadedScheduler
from src.baselines.min_min import MinMinScheduler
from src.baselines.particle_swarm import ParticleSwarmScheduler
from src.baselines.round_robin import RoundRobinScheduler
from src.config import ConfigBundle, load_config
from src.optimization.normalization import Normalizer
from src.simulation.scheduler_interface import BaseScheduler, SchedulerRegistry


def default_settings(
    config: Optional[ConfigBundle] = None,
    *,
    seed: int = 0,
    normalizer: Optional[Normalizer] = None,
) -> SchedulerSettings:
    """Build :class:`SchedulerSettings` with the frozen calibration bounds."""
    return SchedulerSettings(
        config=config or load_config(),
        seed=seed,
        normalizer=normalizer or Normalizer.from_file(),
    )


def register_baselines(registry: SchedulerRegistry) -> SchedulerRegistry:
    """Register every baseline scheduler (QDAAM is added in Phase 5)."""
    settings_box: Dict[str, SchedulerSettings] = {}

    def make(name: str, factory):
        # The simulator calls the scheduler factory with no arguments, so the
        # per-episode settings (seed, config) are captured in a closure that
        # ``build_episode_scheduler`` rebuilds for each episode.
        def _create(**kwargs: Any) -> BaseScheduler:
            return factory(settings_box[name], **kwargs)

        return _create

    registry.register("fcfs", make("fcfs", FCFSScheduler))
    registry.register("round_robin", make("round_robin", RoundRobinScheduler))
    registry.register("least_loaded", make("least_loaded", LeastLoadedScheduler))
    registry.register("min_min", make("min_min", MinMinScheduler))
    registry.register("ga", make("ga", GeneticAlgorithmScheduler))
    registry.register("pso", make("pso", ParticleSwarmScheduler))
    registry.register("adaptive_weight_ga", make("adaptive_weight_ga", AdaptiveWeightGAScheduler))

    # expose the mutable box so callers can re-bind settings per episode
    registry.settings_box = settings_box  # type: ignore[attr-defined]
    for name in registry.names():
        settings_box.setdefault(name, default_settings())
    return registry


BASELINE_CLASSES = {
    "fcfs": FCFSScheduler,
    "round_robin": RoundRobinScheduler,
    "least_loaded": LeastLoadedScheduler,
    "min_min": MinMinScheduler,
    "ga": GeneticAlgorithmScheduler,
    "pso": ParticleSwarmScheduler,
    "adaptive_weight_ga": AdaptiveWeightGAScheduler,
}


def build_scheduler(
    name: str,
    config: Optional[ConfigBundle] = None,
    *,
    seed: int = 0,
    normalizer: Optional[Normalizer] = None,
    **kwargs: Any,
) -> BaseScheduler:
    """Construct a single scheduler instance.

    Raises:
        KeyError: if ``name`` is not a known algorithm.
    """
    if name not in BASELINE_CLASSES:
        raise KeyError(
            f"unknown scheduler '{name}'; known: {sorted(BASELINE_CLASSES)} "
            "(QDAAM itself is registered in Phase 5)"
        )
    settings = default_settings(config, seed=seed, normalizer=normalizer)
    return BASELINE_CLASSES[name](settings, **kwargs)


def scheduler_factory(
    name: str,
    config: Optional[ConfigBundle] = None,
    *,
    seed: int = 0,
    normalizer: Optional[Normalizer] = None,
    **kwargs: Any,
):
    """Return a zero-argument factory (the shape ``SimulationEngine`` expects)."""
    return lambda: build_scheduler(name, config, seed=seed, normalizer=normalizer, **kwargs)


def build_all(config: Optional[ConfigBundle] = None, *, seed: int = 0):
    """Return ``{name: scheduler}`` for every registered baseline."""
    return {name: build_scheduler(name, config, seed=seed) for name in BASELINE_CLASSES}
