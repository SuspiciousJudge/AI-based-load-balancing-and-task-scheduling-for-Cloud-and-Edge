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
``qdaam``            the proposed scheduler, variant ``full``
``qdaam_<variant>``  the five ablation variants (``fixed_weights``, ``no_search_adapt``,
                     ``no_congestion``, ``no_urgency``, ``no_intelligent_init``)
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
from src.schedulers.qdaam_scheduler import VARIANT_NAMES, QDAAMScheduler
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
    for variant, name in VARIANT_NAMES.items():
        registry.register(
            name,
            make(name, lambda settings, _v=variant, **kw: QDAAMScheduler(settings, variant=_v, **kw)),
        )

    # expose the mutable box so callers can re-bind settings per episode
    registry.settings_box = settings_box  # type: ignore[attr-defined]
    for name in registry.names():
        settings_box.setdefault(name, default_settings())
    return registry


#: QDAAM variants exposed as schedulers (``qdaam`` is the full system).
QDAAM_VARIANTS = dict(VARIANT_NAMES)

BASELINE_CLASSES = {
    "fcfs": FCFSScheduler,
    "round_robin": RoundRobinScheduler,
    "least_loaded": LeastLoadedScheduler,
    "min_min": MinMinScheduler,
    "ga": GeneticAlgorithmScheduler,
    "pso": ParticleSwarmScheduler,
    "adaptive_weight_ga": AdaptiveWeightGAScheduler,
}


def _qdaam_variant(name: str) -> Optional[str]:
    for variant, scheduler_name in VARIANT_NAMES.items():
        if scheduler_name == name:
            return variant
    return None


def build_scheduler(
    name: str,
    config: Optional[ConfigBundle] = None,
    *,
    seed: int = 0,
    normalizer: Optional[Normalizer] = None,
    variant: Optional[str] = None,
    **kwargs: Any,
) -> BaseScheduler:
    """Construct a single scheduler instance.

    ``variant`` selects a QDAAM ablation; it is inferred from the scheduler name when
    ``name`` is one of ``qdaam``/``qdaam_<variant>``.

    Raises:
        KeyError: if ``name`` is not a known algorithm.
    """
    settings = default_settings(config, seed=seed, normalizer=normalizer)
    if name in BASELINE_CLASSES:
        return BASELINE_CLASSES[name](settings, **kwargs)
    resolved = variant or _qdaam_variant(name)
    if resolved is not None:
        return QDAAMScheduler(settings, variant=resolved, **kwargs)
    raise KeyError(
        f"unknown scheduler '{name}'; known: "
        f"{sorted(list(BASELINE_CLASSES) + list(VARIANT_NAMES.values()))}"
    )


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


def build_all(config: Optional[ConfigBundle] = None, *, seed: int = 0, include_qdaam: bool = True):
    """Return ``{name: scheduler}`` for every registered algorithm."""
    names = list(BASELINE_CLASSES) + (list(VARIANT_NAMES.values()) if include_qdaam else [])
    return {name: build_scheduler(name, config, seed=seed) for name in names}
