"""QDAAM as the simulator sees it: a :class:`~src.baselines.common.MetaheuristicScheduler`.

The split is deliberate:

* :class:`~src.optimization.qdaam.QDAAM` owns the *search* (population, operators,
  adaptation) and knows nothing about the simulator;
* :class:`QDAAMScheduler` owns the *scheduling contract* — it converts the request into
  tensors, builds the weighter/objective, runs the search and returns a ``Schedule`` with
  per-task predictions, the weight vector, the decision trace and an explanation.

Exploration adaptivity needs one input the surrogate does not carry: workload volatility.
It is supplied here by the scheduler itself, from the window sizes it has observed
(``volatility_window`` windows, identical for every QDAAM variant), so the adaptation
cannot see anything the other algorithms do not also see.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import numpy as np

from src.baselines.common import MetaheuristicScheduler, SchedulerSettings
from src.optimization.adaptive_weights import AdaptiveWeighter, WeightConfig, context_matrix
from src.optimization.congestion_model import system_congestion
from src.optimization.objective_function import ObjectiveFunction
from src.optimization.problem import ProblemTensors, evaluate
from src.optimization.qdaam import QDAAM, QDAAMConfig, SearchTelemetry
from src.optimization.search import SearchBudget

#: ``VARIANT`` -> scheduler name used in results and the dashboard.
VARIANT_NAMES = {
    "full": "qdaam",
    "fixed_weights": "qdaam_fixed_weights",
    "no_search_adapt": "qdaam_no_search_adapt",
    "no_congestion": "qdaam_no_congestion",
    "no_urgency": "qdaam_no_urgency",
    "no_intelligent_init": "qdaam_no_intelligent_init",
}


class QDAAMScheduler(MetaheuristicScheduler):
    """Queue- and Deadline-Aware Adaptive Metaheuristic."""

    name = "qdaam"

    def __init__(
        self,
        settings: SchedulerSettings,
        *,
        variant: str = "full",
        rng_offset: int = 3,
    ) -> None:
        algorithm = settings.config.algorithm
        qdaam_raw = dict(algorithm.qdaam)
        # ``QDAAMConfig.from_config`` needs the ablations table; keep it alongside.
        qdaam_raw["ablations"] = dict(algorithm.ablations)
        self.qdaam_config = QDAAMConfig.from_config(qdaam_raw, variant=variant)
        self.variant = variant
        self.name = VARIANT_NAMES.get(variant, f"qdaam_{variant}")

        super().__init__(
            settings,
            adaptive_weights=self.qdaam_config.adaptive_weights,
            weight_overrides=self.qdaam_config.weight_overrides(),
            rng_offset=rng_offset,
        )
        # Restore the QDAAM base priors for the ``fixed_weights`` ablation: the
        # ``MetaheuristicScheduler`` would otherwise substitute the GA's fixed vector,
        # which would confound "adaptive weights" with "different prior".
        if not self.qdaam_config.adaptive_weights:
            self.weight_config = WeightConfig.from_config(
                qdaam_raw,
                adaptive=False,
                overrides={
                    **self.qdaam_config.weight_overrides(),
                    "lambda_base": dict(settings.config.algorithm.qdaam["lambda_base"]),
                },
            )
            self.weighter = AdaptiveWeighter(self.weight_config)

        self._window_sizes: List[int] = []
        self.engine = QDAAM(self.qdaam_config, self.rng, arrival_history=[])

    # -- telemetry ---------------------------------------------------------
    @property
    def telemetry(self) -> SearchTelemetry:
        return self.engine.telemetry

    def reset(self) -> None:
        super().reset()
        self._window_sizes.clear()
        self.engine.reset()

    # -- search hook -------------------------------------------------------
    def search(
        self, problem: ProblemTensors, objective: ObjectiveFunction, budget: SearchBudget
    ) -> tuple:
        history = self._window_sizes[-self.qdaam_config.exploration.volatility_window :]
        self.engine.arrival_history = list(history)
        self.weighter.weights_for(problem)  # populates the EMA/context state
        context = context_matrix(problem, self.weight_config)
        congestion = system_congestion(problem, self.qdaam_config.congestion)["mean"]
        best, trace = self.engine.search(
            problem,
            objective,
            budget,
            context=context,
            system_congestion_value=congestion,
        )
        self._window_sizes.append(problem.n_tasks)
        return best, trace

    # -- explanation -------------------------------------------------------
    def explain(
        self,
        request,
        problem: ProblemTensors,
        repaired,
        ev,
        weights: Mapping[str, np.ndarray],
        trace: Mapping[str, object],
    ) -> str:
        telemetry = self.engine.telemetry
        mean_rt = float(np.mean(ev.per_task_response))
        sla = float(1.0 - np.mean(ev.per_task_deadline_met))
        counts = telemetry.operator_counts or {}
        spread = ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "n/a"
        return (
            f"{self.name} ({self.variant}): {trace.get('generations', 0)} generations, "
            f"{trace.get('evaluations', '?')} evaluations; predicted mean response "
            f"{mean_rt:.2f}s, predicted deadline miss rate {sla:.1%}. Exploration "
            f"{np.mean(telemetry.exploration) if telemetry.exploration else 0.0:.2f}, "
            f"congestion {telemetry.congestion:.2f}, operator usage [{spread}]; "
            f"{len(repaired.records)} repair(s)."
        )


def build_qdaam_scheduler(
    config,
    *,
    variant: str = "full",
    seed: int = 0,
    normalizer=None,
    **kwargs,
) -> QDAAMScheduler:
    """Convenience constructor used by the experiment runner and the tests."""
    from src.scheduler_factory import default_settings

    settings = default_settings(config, seed=seed, normalizer=normalizer)
    return QDAAMScheduler(settings, variant=variant, **kwargs)
