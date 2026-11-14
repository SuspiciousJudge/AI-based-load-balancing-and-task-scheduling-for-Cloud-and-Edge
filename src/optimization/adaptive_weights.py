"""Context-adaptive objective weighting (``docs/mathematical_model.md`` §10.1–10.2).

    z_ik(t)      = log(lambda_k_base + eps) + beta_k^T Z_i(t)
    lambda_ik(t) = softmax_k( z_ik(t) / T )

Numerically stable (row-max subtracted), strictly positive in exact arithmetic, and
normalised to sum to one. Two weight modes are supported:

``adaptive``
    the softmax above — one weight vector per task (used by QDAAM and the
    adaptive-weight GA baseline).
``fixed``
    ``lambda_ik = lambda_base / sum(lambda_base)`` — used by the standard GA/PSO
    baselines and by the ``fixed_weights`` ablation.

The context vector ``Z_i`` is built from documented, reproducible sources only
(urgency model, task priority, system congestion, category sensitivity), so the same
task gets the same context under every algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from src.optimization.congestion_model import CongestionConfig, congestion_vector
from src.optimization.problem import ProblemTensors
from src.optimization.urgency_model import UrgencyConfig, compute_urgency

OBJECTIVES = ("response_time", "cost", "energy", "sla", "load_imbalance")
CONTEXT_FEATURES = ("urgency", "priority", "congestion", "network_sensitivity", "cost_sensitivity")


@dataclass(frozen=True)
class WeightConfig:
    """Configuration of the adaptive weighting scheme."""

    lambda_base: Mapping[str, float]
    beta: Mapping[str, Sequence[float]]
    epsilon: float = 1e-6
    temperature: float = 1.0
    adaptive: bool = True
    centre_context: bool = False
    urgency: UrgencyConfig = field(default_factory=UrgencyConfig)
    congestion: CongestionConfig = field(default_factory=CongestionConfig)

    def validate(self) -> None:
        for objective in OBJECTIVES:
            if objective not in self.lambda_base:
                raise ValueError(f"lambda_base missing objective '{objective}'")
            if float(self.lambda_base[objective]) <= 0:
                raise ValueError(f"lambda_base['{objective}'] must be positive")
            betas = self.beta.get(objective)
            if betas is None or len(betas) != len(CONTEXT_FEATURES):
                raise ValueError(
                    f"beta['{objective}'] must have {len(CONTEXT_FEATURES)} coefficients"
                )
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive")

    @classmethod
    def from_config(cls, algorithm_raw: Mapping[str, object], *, adaptive: bool = True,
                    overrides: Optional[Mapping[str, object]] = None) -> "WeightConfig":
        """Build from the ``qdaam`` section of ``algorithm.yaml`` with optional overrides."""
        raw = dict(algorithm_raw)
        if overrides:
            raw = {**raw, **overrides}
        urgency_raw = raw.get("urgency", {}) or {}
        congestion_raw = raw.get("congestion", {}) or {}
        return cls(
            lambda_base={k: float(v) for k, v in raw["lambda_base"].items()},
            beta={k: [float(x) for x in v] for k, v in raw["beta"].items()},
            epsilon=float(raw.get("softmax_epsilon", 1e-6)),
            temperature=float(raw.get("weight_temperature", 1.0)),
            adaptive=bool(adaptive) and not bool(raw.get("disable_adaptive_weights", False)),
            centre_context=bool(raw.get("centre_context", False)),
            urgency=UrgencyConfig(
                horizon_ratio=float(urgency_raw.get("horizon_ratio", 0.5)),
                min_urgency=float(urgency_raw.get("min_urgency", 0.0)),
                max_urgency=float(urgency_raw.get("max_urgency", 1.0)),
                disabled=bool(raw.get("disable_urgency_context", False)),
            ),
            congestion=CongestionConfig(
                alpha_cpu=float(congestion_raw.get("alpha_cpu", 0.6)),
                queue_reference_tasks=float(congestion_raw.get("queue_reference_tasks", 32.0)),
                ema_decay=float(congestion_raw.get("ema_decay", 0.7)),
            ),
        )


def stable_softmax(scores: np.ndarray, *, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax along ``axis``."""
    scaled = np.asarray(scores, dtype=float) / temperature
    shifted = scaled - scaled.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


def context_matrix(
    problem: ProblemTensors, config: WeightConfig, *, system_congestion: Optional[float] = None
) -> np.ndarray:
    """Build ``Z`` of shape ``(N, 5)``.

    Columns follow ``CONTEXT_FEATURES``:

    0. urgency (urgency model, pinned to 0 in the ``no_urgency`` ablation),
    1. priority class / 2,
    2. system congestion ``C(t)`` (same for every task in the batch),
    3. network sensitivity of the task category,
    4. cost sensitivity of the task category.
    """
    urgency = compute_urgency(problem, config.urgency)
    # Borg 2019 priorities range 0–450; normalize to [0, 1] properly.
    priority = np.clip(problem.priority / 450.0, 0.0, 1.0)
    if system_congestion is None:
        system_congestion = float(congestion_vector(problem, config.congestion).mean())
    congestion = np.full(problem.n_tasks, float(np.clip(system_congestion, 0.0, 1.0)))
    network_sensitivity = np.clip(problem.network_sensitivity, 0.0, 1.0)
    cost_sensitivity = np.clip(problem.cost_sensitivity, 0.0, 1.0)
    return np.column_stack([urgency, priority, congestion, network_sensitivity, cost_sensitivity])


def compute_weights(
    context: np.ndarray, config: WeightConfig
) -> Dict[str, np.ndarray]:
    """Return ``{objective: lambda[:, ]}`` for the given context matrix."""
    config.validate()
    context = np.atleast_2d(np.asarray(context, dtype=float))
    n = context.shape[0]
    if context.shape[1] != len(CONTEXT_FEATURES):
        raise ValueError(f"context must have {len(CONTEXT_FEATURES)} columns")

    base = np.array([config.lambda_base[o] for o in OBJECTIVES], dtype=float)
    if not config.adaptive:
        normalised = base / base.sum()
        return {o: np.full(n, normalised[k]) for k, o in enumerate(OBJECTIVES)}

    beta = np.array([config.beta[o] for o in OBJECTIVES], dtype=float)  # (5, 5)
    features = context
    if config.centre_context:
        features = features - features.mean(axis=0, keepdims=True)
    log_prior = np.log(base + config.epsilon)                            # (5,)
    logits = log_prior[None, :] + features @ beta.T                       # (N, 5)
    weights = stable_softmax(logits, axis=1, temperature=config.temperature)
    return {o: weights[:, k] for k, o in enumerate(OBJECTIVES)}


class AdaptiveWeighter:
    """Stateful helper that builds contexts and weights for a schedule decision."""

    def __init__(self, config: WeightConfig) -> None:
        config.validate()
        self.config = config
        self.history: list[Dict[str, float]] = []

    def weights_for(
        self, problem: ProblemTensors, *, system_congestion: Optional[float] = None
    ) -> Dict[str, np.ndarray]:
        """Context + weights for one scheduling instance."""
        context = context_matrix(problem, self.config, system_congestion=system_congestion)
        return compute_weights(context, self.config)

    def mean_weights(self, weights: Mapping[str, np.ndarray]) -> Dict[str, float]:
        """Batch-level mean weight per objective (for logs and the dashboard)."""
        means = {objective: float(np.mean(values)) for objective, values in weights.items()}
        total = sum(means.values())
        means = {k: v / total for k, v in means.items()} if total > 0 else means
        self.history.append(dict(means))
        return means

    def record(self, entry: Mapping[str, float]) -> None:
        """Append a custom history entry (e.g. with context features)."""
        self.history.append({k: float(v) for k, v in entry.items()})


def weight_sum_error(weights: Mapping[str, np.ndarray]) -> float:
    """Maximum deviation of any task's weight vector from summing to one."""
    stacked = np.column_stack([np.asarray(weights[o], dtype=float) for o in OBJECTIVES])
    return float(np.max(np.abs(stacked.sum(axis=1) - 1.0)))
