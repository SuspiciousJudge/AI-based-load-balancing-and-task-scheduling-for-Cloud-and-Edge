"""Adaptive search-control mechanisms of QDAAM (``docs/mathematical_model.md`` §11).

Two independent controllers live here, both driven by *measured* state rather than by a
fixed schedule:

:class:`ExplorationController`
    ``E(g,t) = clip(E_min + a*sigma(g) + b*omega~(t) + c*C(t), E_min, E_max)``

    ``sigma(g)`` is stagnation pressure (generations since the last strict improvement) and
    ``omega~(t)`` is clipped arrival volatility. When the search stalls, or the platform is
    congested, or the workload is volatile, exploration rises; when it is still making
    progress on a calm system, it falls back towards ``E_min``.

:class:`OperatorSelector`
    EWMA reward + softmax-with-floor operator probabilities::

        s_o <- (1 - eta) * s_o + eta * dF_o / (dF_o + 1e-2)
        p_o  = max(p_min, softmax(s / tau))_o, renormalised

    The ``p_min`` floor is what stops the selector from permanently eliminating an
    operator — a property that has its own unit test.

Both classes are pure: they take numbers, return numbers, and hold no RNG. That keeps the
adaptation reproducible from the decision trace alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

import numpy as np


# --------------------------------------------------------------------------- exploration
@dataclass(frozen=True)
class ExplorationConfig:
    """Parameters of the adaptive exploration probability (§11)."""

    e_min: float = 0.05
    e_max: float = 0.45
    a_stagnation: float = 0.25
    b_volatility: float = 0.20
    c_congestion: float = 0.20
    stagnation_window: int = 5
    volatility_window: int = 20
    enabled: bool = True

    def validate(self) -> None:
        if not (0.0 <= self.e_min <= self.e_max <= 1.0):
            raise ValueError("exploration bounds must satisfy 0 <= E_min <= E_max <= 1")
        for name, value in (
            ("a_stagnation", self.a_stagnation),
            ("b_volatility", self.b_volatility),
            ("c_congestion", self.c_congestion),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.stagnation_window < 1:
            raise ValueError("stagnation_window must be >= 1")

    @classmethod
    def from_config(
        cls, raw: Mapping[str, object], *, enabled: bool = True
    ) -> "ExplorationConfig":
        raw = raw or {}
        return cls(
            e_min=float(raw.get("E_min", raw.get("e_min", 0.05))),
            e_max=float(raw.get("E_max", raw.get("e_max", 0.45))),
            a_stagnation=float(raw.get("a_stagnation", 0.25)),
            b_volatility=float(raw.get("b_volatility", 0.20)),
            c_congestion=float(raw.get("c_congestion", 0.20)),
            stagnation_window=int(raw.get("stagnation_window", 5)),
            volatility_window=int(raw.get("volatility_window", 20)),
            enabled=enabled,
        )


def clipped_volatility(arrivals: np.ndarray, window_seconds: float = 5.0) -> float:
    """Arrival volatility ``omega~(t) = min(1, omega/2)`` in ``[0, 1]``.

    ``omega`` is the mean absolute relative change of the arrival counts of consecutive
    windows of ``window_seconds``. At least two non-empty windows are needed; otherwise
    volatility is 0 (a burst cannot be detected from a single observation).
    """
    counts = np.asarray(arrivals, dtype=float).ravel()
    if counts.size < 2:
        return 0.0
    previous = counts[:-1]
    following = counts[1:]
    safe = np.maximum(previous, 1e-9)
    relative = np.abs(following / safe - 1.0)
    omega = float(np.mean(relative))
    return float(np.clip(omega / 2.0, 0.0, 1.0))


@dataclass
class ExplorationController:
    """Tracks stagnation and computes the exploration probability per generation."""

    config: ExplorationConfig = field(default_factory=ExplorationConfig)
    best_fitness: float = float("inf")
    last_improvement_generation: int = 0
    stagnated_generations: int = 0
    volatility: float = 0.0
    congestion: float = 0.0
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.config.validate()
        self.config = ExplorationConfig(
            e_min=self.config.e_min,
            e_max=self.config.e_max,
            a_stagnation=0.0 if not self.config.enabled else self.config.a_stagnation,
            b_volatility=0.0 if not self.config.enabled else self.config.b_volatility,
            c_congestion=0.0 if not self.config.enabled else self.config.c_congestion,
            stagnation_window=self.config.stagnation_window,
            volatility_window=self.config.volatility_window,
            enabled=self.config.enabled,
        )
        if not self.config.enabled:
            # ``no_search_adapt`` ablation: E is pinned at the midpoint of the band.
            self.fixed_value = 0.5 * (self.config.e_min + self.config.e_max)
        else:
            self.fixed_value = float("nan")

    # -- inputs ------------------------------------------------------------
    def observe_workload(self, arrivals: np.ndarray, window_seconds: float = 5.0) -> float:
        """Update the volatility estimate from recent arrival counts."""
        self.volatility = clipped_volatility(arrivals, window_seconds)
        return self.volatility

    def observe_congestion(self, congestion: float) -> float:
        """Set the system congestion ``C(t)`` used by the next generation."""
        self.congestion = float(np.clip(congestion, 0.0, 1.0))
        return self.congestion

    # -- adaptation --------------------------------------------------------
    def stagnation_pressure(self, generation: int) -> float:
        """``sigma(g) = min(1, (g - g_last) / g_stag)``."""
        elapsed = max(0, generation - self.last_improvement_generation)
        return float(min(1.0, elapsed / max(1, self.config.stagnation_window)))

    def update(self, generation: int, generation_best: float) -> bool:
        """Record the generation's best fitness; return whether it improved."""
        improved = generation_best < self.best_fitness - 1e-12
        if improved:
            self.best_fitness = float(generation_best)
            self.last_improvement_generation = generation
            self.stagnated_generations = 0
        else:
            self.stagnated_generations += 1
        return improved

    def probability(self, generation: int) -> float:
        """The exploration probability for the next generation."""
        if not self.config.enabled:
            return float(np.clip(self.fixed_value, self.config.e_min, self.config.e_max))
        sigma = self.stagnation_pressure(generation)
        value = (
            self.config.e_min
            + self.config.a_stagnation * sigma
            + self.config.b_volatility * self.volatility
            + self.config.c_congestion * self.congestion
        )
        return float(np.clip(value, self.config.e_min, self.config.e_max))

    def record(self, generation: int, probability: float, improved: bool) -> None:
        self.history.append(
            {
                "generation": float(generation),
                "exploration": float(probability),
                "sigma": self.stagnation_pressure(generation),
                "volatility": float(self.volatility),
                "congestion": float(self.congestion),
                "improved": float(bool(improved)),
            }
        )

    def path(self, key: str = "exploration") -> np.ndarray:
        return np.asarray([row[key] for row in self.history], dtype=float)


# ------------------------------------------------------------------------ operator choice
@dataclass(frozen=True)
class OperatorConfig:
    """Parameters of the adaptive operator selection (§11)."""

    names: tuple = ("local_reassignment", "congestion_mutation", "random_exploration")
    initial_scores: tuple = (1.0, 1.0, 1.0)
    ema_alpha: float = 0.3
    reward_floor: float = 0.01
    p_min: float = 0.10
    selection_temperature: float = 1.0
    #: Centre the reward of each generation around its own mean before the EMA update.
    #: Without centring, the many generations that produce no improvement drive *every*
    #: score towards zero, the scores underflow, and the selector loses the information
    #: it was supposed to accumulate. Centring keeps the scores bounded and turns them
    #: into a *relative* quality estimate, which is what the selection needs.
    centre_rewards: bool = True

    def validate(self) -> None:
        if len(self.names) != len(self.initial_scores):
            raise ValueError("initial_scores must have one entry per operator")
        if not (0.0 < self.ema_alpha <= 1.0):
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.reward_floor <= 0:
            raise ValueError("reward_floor must be positive")
        if not (0.0 <= self.p_min < 1.0 / max(1, len(self.names))):
            # p_min is only meaningful while min*p_min <= 1
            raise ValueError("p_min must be < 1/|operators|")
        if self.selection_temperature <= 0:
            raise ValueError("selection_temperature must be positive")

    @classmethod
    def from_config(cls, raw: Mapping[str, object]) -> "OperatorConfig":
        raw = raw or {}
        names = tuple(raw.get("names") or ("local_reassignment", "congestion_mutation", "random_exploration"))
        return cls(
            names=names,
            initial_scores=tuple(float(v) for v in raw.get("initial_scores", [1.0] * len(names))),
            ema_alpha=float(raw.get("ema_alpha", 0.3)),
            reward_floor=float(raw.get("reward_floor", 0.01)),
            p_min=float(raw.get("p_min", 0.10)),
            selection_temperature=float(raw.get("selection_temperature", 1.0)),
            centre_rewards=bool(raw.get("centre_rewards", True)),
        )


def softmax_with_floor(scores: np.ndarray, p_min: float, temperature: float = 1.0) -> np.ndarray:
    """``p_o = max(p_min, softmax(s/tau))`` renormalised to sum to one."""
    values = np.asarray(scores, dtype=float)
    if values.size == 0:
        raise ValueError("cannot select from zero operators")
    scaled = values / temperature
    weights = np.exp(scaled - scaled.max())
    probabilities = weights / weights.sum()
    floored = np.maximum(probabilities, p_min)
    return floored / floored.sum()


@dataclass
class OperatorSelector:
    """EWMA-scored operator selection with a guaranteed exploration floor."""

    config: OperatorConfig = field(default_factory=OperatorConfig)
    scores: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    history: List[Dict[str, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.config.validate()
        self.scores = {
            name: float(score)
            for name, score in zip(self.config.names, self.config.initial_scores)
        }
        self.counts = {name: 0 for name in self.config.names}

    # -- selection ---------------------------------------------------------
    def _score_vector(self) -> np.ndarray:
        return np.asarray([self.scores[n] for n in self.config.names], dtype=float)

    def probabilities(self) -> Dict[str, float]:
        values = self._score_vector()
        probabilities = softmax_with_floor(values, self.config.p_min, self.config.selection_temperature)
        return {name: float(p) for name, p in zip(self.config.names, probabilities)}

    @property
    def probability_array(self) -> np.ndarray:
        """The same probabilities as an array in ``config.names`` order (hot path)."""
        values = self._score_vector()
        return softmax_with_floor(values, self.config.p_min, self.config.selection_temperature)

    def choose_index(self, rng: np.random.Generator) -> int:
        """Sample an operator index according to the current probabilities (hot path).

        Inverse-CDF sampling on a single uniform draw: ``rng.choice(n, p=...)`` is
        measurably slower (it validates and normalises ``p`` on every call) and this is
        called once per offspring in the scheduler's inner loop.
        """
        probabilities = self.probability_array
        cumulative = np.cumsum(probabilities)
        draw = rng.random() * cumulative[-1]
        index = int(np.searchsorted(cumulative, draw, side="right"))
        return min(index, probabilities.shape[0] - 1)

    def choose(self, rng: np.random.Generator, *, exclude: Optional[str] = None) -> str:
        """Sample an operator name according to the current probabilities."""
        if exclude is None:
            return self.config.names[self.choose_index(rng)]
        probabilities = self.probabilities()
        names = [n for n in self.config.names if n != exclude] or list(self.config.names)
        values = np.array([probabilities[n] for n in names], dtype=float)
        values = values / values.sum()
        return names[int(rng.choice(len(names), p=values))]

    # -- learning ----------------------------------------------------------
    def reward(self, relative_gain: float) -> float:
        """``dF / (dF + floor)`` — squashes any gain into ``[0, 1)``."""
        gain = max(0.0, float(relative_gain))
        return gain / (gain + self.config.reward_floor)

    def update_batch(self, gains: Mapping[str, float]) -> Dict[str, float]:
        """Update several operators at once with centred rewards.

        ``gains`` holds the raw relative gain ``dF_o`` of every operator that ran in the
        generation. Each gain is squashed by ``dF/(dF+floor)`` and then centred on the
        generation's mean (``centre_rewards``), so an operator is rewarded for being
        *better than its peers in the same generation* rather than for a lucky window.
        """
        rewards = {name: self.reward(gain) for name, gain in gains.items()}
        if len(rewards) > 1 and float(np.ptp(list(rewards.values()))) < 1e-12:
            # No operator distinguished itself in this generation (typically a window of
            # one or two tasks where nothing can improve). Updating on identical rewards
            # carries no information and, with centred rewards, would decay every score
            # towards zero over the thousands of generations of one episode. Skip it.
            return rewards
        if self.config.centre_rewards and len(rewards) > 1:
            mean_reward = float(np.mean(list(rewards.values())))
            rewards = {name: value - mean_reward for name, value in rewards.items()}
        eta = self.config.ema_alpha
        for name, reward in rewards.items():
            if name not in self.scores:
                raise KeyError(f"unknown operator '{name}'")
            self.scores[name] = (1.0 - eta) * self.scores[name] + eta * reward
            self.counts[name] += 1
        return rewards

    def update(self, operator: str, relative_gain: float) -> float:
        """Fold one observation of ``operator`` into its EWMA score."""
        if operator not in self.scores:
            raise KeyError(f"unknown operator '{operator}'")
        reward = self.reward(relative_gain)
        eta = self.config.ema_alpha
        self.scores[operator] = (1.0 - eta) * self.scores[operator] + eta * reward
        self.counts[operator] += 1
        return reward

    def record(self) -> None:
        row = {"scores": dict(self.scores), **{f"p_{k}": v for k, v in self.probabilities().items()}}
        self.history.append(row)

    def distribution_path(self, operator: str) -> np.ndarray:
        return np.asarray([row[f"p_{operator}"] for row in self.history], dtype=float)

    def summary(self) -> Dict[str, object]:
        return {
            "scores": {k: round(float(v), 6) for k, v in self.scores.items()},
            "counts": dict(self.counts),
            "probabilities": {k: round(float(v), 6) for k, v in self.probabilities().items()},
        }
