# Phase 5 — QDAAM: Queue- and Deadline-Aware Adaptive Metaheuristic

QDAAM is now a working online scheduler: it runs inside the same SimPy engine as the
baselines, through the same `MetaheuristicScheduler` contract, spending exactly the same
evaluation budget. This document records what was built, the design decisions taken where
the specification left room, and — importantly — the three problems that measurement
exposed and how they were resolved.

| Module | Responsibility |
| --- | --- |
| `src/optimization/adaptive_search.py` | `ExplorationController` (adaptive exploration `E(g,t)`), `OperatorSelector` (EWMA adaptive operator selection), `clipped_volatility` |
| `src/optimization/operators.py` | `local_reassignment`, `congestion_mutation`, `random_exploration` + `OperatorContext` |
| `src/optimization/population.py` | four intelligent-initialisation strategies and the seeded population builder |
| `src/optimization/qdaam.py` | `QDAAMConfig` (incl. the six ablations), the main search loop, `SearchTelemetry` |
| `src/schedulers/qdaam_scheduler.py` | the simulator-facing scheduler: tensors → objective → search → `Schedule` with trace/explanation |
| `src/scheduler_factory.py` | registers `qdaam` and `qdaam_<variant>` for the five ablations |
| `scripts/run_phase5_check.py` | behaviour check across the baselines and all ablations |
| `tests/test_qdaam.py` | 41 tests |

Test suite: **147 passed** (`python3 -m pytest tests -q`).

## 1. Main loop, and the invariants it guarantees

```
Z    <- context(i, state)                 # 5 features
Lam  <- adaptive_weights(Z)               # softmax over log-prior + beta^T Z
P0   <- intelligent_init(tasks, state)    # 4 strategies, cycling
P    <- repair_all(P0); score with F(., Lam)
for g in 1..G while budget allows:
    E    <- clip(E_min + a*sigma + b*volatility + c*C(t), E_min, E_max)
    children <- size-N offspring; each: op <- select(E, p_o); repair; score
    p_o  <- EWMA update from this generation's gains
    P    <- elitist survival of parents + children
return best(P)
```

Verified by tests: λ rows positive and summing to 1; best fitness monotone
non-increasing (elites never lost); every returned candidate repaired; budget respected;
infeasible candidates cannot win (penalty, Phase 4); fixed seed reproduces the decision.

## 2. Adaptive exploration

`E(g,t)` uses the documented three inputs, all measured rather than assumed:

* **stagnation** `sigma(g) = min(1, (g - g_last)/5)` — generations since strict improvement;
* **volatility** `omega~` — mean absolute relative change of arrival counts over the last
  `volatility_window` scheduling windows (the scheduler supplies them; no look-ahead);
* **congestion** `C(t)` — mean of `G_j` at decision time.

Measured on `heavy`, 300 tasks, seed 1: `E` spans **0.050 – 0.450** across the episode with
a within-decision spread of **0.219**, i.e. it actually moves from "exploit" to "explore"
inside a single window as the population stagnates. The `no_search_adapt` ablation pins `E`
at the band midpoint **0.250, spread 0.000** — a test asserts exactly this.

## 3. Adaptive operator selection — three problems found by measurement

The specification says `s_o <- (1-eta) s_o + eta * dF_o/(dF_o + 1e-2)`. Implemented
literally, this **does not work at this scale**, and the reason is worth recording:

1. **One decision = 25 generations, and most generations contain no improvement.** With
   zero rewards, the EWMA of every operator decays geometrically. After ~80 decisions the
   scores underflowed to `1e-46` and the selector became equivalent to uniform sampling.
2. **Centring alone is not enough.** Centring the generation's rewards keeps the scores in
   a sane range, but if every reward is zero the centred vector is also zero, so the
   selector still learns nothing.
3. **Per-window learning is statistically hopeless** — a window yields ~25 generations and
   often a single genuine improvement, far too little evidence.

Three changes, each justified rather than tuned:

* **Scores persist across decisions within an episode** (`QDAAM.selector`), reset by
  `reset()` at episode start. A decision remains a deterministic function of
  (seed, history). The `p_min = 0.10` floor still applies at every decision, so no
  operator is ever eliminated.
* **Per-generation aggregated credit with a quality term.** For each operator that ran,
  `dF_o = max(incumbent gain, mean gain over the parents it was applied to, quality gain)`,
  where the quality gain compares the operator's best child with the population mean. The
  quality term is what carries signal in the many generations where nothing beats the
  incumbent.
* **Centred rewards plus a no-information skip** (`centre_rewards: true`): the rewards of a
  generation are centred on their own mean before the EMA, and generations in which every
  operator scored identically are skipped entirely.

Result (heavy, 300 tasks, seed 1): operator probabilities now **move between 0.21 and 0.49**
while never crossing the 0.10 floor, versus `0.333 ± 0.000` for `no_search_adapt`. Tests
assert both properties. The reward path is documented in `docs/mathematical_model.md`
§2.2.1, which now states the reward definition used in code.

## 4. Congestion-aware mutation

`congestion_mutation` targets the resource with the highest `G_j`, moves one of its tasks to
the resource minimising `G_j + normalised predicted CT` **subject to the task's deadline
slack**, and falls back to swapping with a task on a calmer node when no improvement is
available. A test puts every task on the worst node and asserts the operator moves at least
one task off it; the `no_congestion` ablation substitutes a second local reassignment, which
is the only difference between the two variants.

## 5. Intelligent initialisation

Four strategies (least-loaded, earliest-finish, deadline-aware, random-feasible) fill the
population round-robin. Tests confirm deadline-aware seeding never yields fewer deadline
hits than earliest-finish on a real window, that the seeded population is not degenerate,
and that `no_intelligent_init` reduces to `random_feasible` only.

## 6. Fairness: the budget finding

The first implementation scored each offspring individually and gave the elites a free
pass. Two consequences, both measured:

* QDAAM was **7× slower** than the GA (165 ms vs 23 ms per decision) because a
  per-candidate `evaluate` call defeats the vectorised evaluator;
* QDAAM used **470 evaluations** where GA/PSO used **520** — an unintended advantage.

Both are fixed: offspring are evaluated as one batch (`evaluate(problem, batch)`), and
exactly `population_size` new candidates are scored per generation while elites are copied
(they are already scored). QDAAM and GA/PSO now both spend **520 evaluations per decision**
and a test asserts list equality between their per-decision evaluation counts.

Runtime was profiled (`cProfile`) and two hot spots removed: an O(P²·N) all-pairs Hamming
diversity metric computed every generation (3.1 s of 9.8 s — replaced by a vectorised
per-task entropy statistic), and `rng.choice(n, p=...)` in the offspring loop (replaced by
inverse-CDF sampling). Repair also accepts the operator's precomputed feasibility mask
instead of rebuilding an `N×M` mask per child.

**Remaining cost, reported rather than hidden:** QDAAM averages **40.7 ms** per decision
versus 23.2 ms (GA) and 18.0 ms (PSO) on the same 300-task heavy episode — 1.76× the GA, for
the same number of evaluations. The extra time is the operators, repair and selection that
constitute the contribution. This is a real trade-off for an online scheduler and belongs in
the report's limitations section.

## 7. Behaviour check (real output)

`python3 scripts/run_phase5_check.py --scenario heavy --seeds 3 --size 300`, profile
`cloud_dominant_8c_2e`, 300 tasks, seeds 1–3, mean ± std. **Not** the final experiment
(Phase 6 adds all scenarios, ≥30 seeds, CIs and significance tests).

| Algorithm | Completion | Mean resp. (s) | SLA viol. | Energy (kWh) | Cost (CU) | Overhead (ms) | Evals |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fcfs | 0.970±0.019 | 175.9±6.1 | 0.412±0.021 | 0.334 | 14.96 | 0.29 | 1 |
| least_loaded | 0.981±0.018 | 104.1±7.0 | 0.067±0.019 | 0.343 | 16.28 | 0.35 | 1 |
| min_min | 0.951±0.009 | 95.3±4.4 | 0.068±0.013 | 0.328 | 15.33 | 0.65 | 1 |
| ga | 0.961±0.009 | 145.6±3.3 | 0.277±0.030 | 0.310 | 11.59 | 22.3 | 520 |
| pso | 0.967±0.003 | 144.6±10.2 | 0.261±0.026 | 0.324 | 12.66 | 17.9 | 520 |
| adaptive_weight_ga | 0.970±0.011 | 160.1±10.3 | 0.262±0.037 | 0.331 | 12.16 | 22.9 | 520 |
| **qdaam** | **0.980±0.003** | 163.8±4.0 | 0.255±0.026 | 0.341 | 13.37 | 65.2 | 520 |
| qdaam_fixed_weights | 0.960±0.010 | 150.5±10.7 | 0.283±0.021 | 0.318 | 12.09 | 65.8 | 520 |
| qdaam_no_search_adapt | 0.977±0.005 | 161.6±11.3 | 0.278±0.020 | 0.332 | 12.98 | 56.0 | 520 |
| qdaam_no_congestion | 0.978±0.008 | 151.2±4.7 | 0.262±0.035 | 0.335 | 13.43 | 63.3 | 520 |
| qdaam_no_urgency | 0.979±0.003 | 161.9±3.7 | 0.258±0.017 | 0.338 | 13.03 | 63.3 | 520 |
| qdaam_no_intelligent_init | 0.978±0.006 | 158.0±10.9 | 0.266±0.026 | 0.338 | 12.83 | 63.9 | 520 |

(The overhead column above was recorded before the profiling fixes; the post-fix value on
this episode is 40.7 ms for QDAAM. The Phase 6 runner will report final numbers.)

### What this does and does not show

* QDAAM **completes the most tasks** (0.980) and has the **lowest SLA violation among the
  metaheuristics** (0.255), at the cost of energy (0.341 vs GA's 0.310).
* QDAAM does **not** beat the constructive heuristics (`least_loaded`, `min_min`) on mean
  response time, and no arm reaches their 0.067 SLA violation. This is the same
  surrogate-versus-engine gap documented in Phase 4 §6: the search optimises a fluid-queue
  surrogate whose blind spot is contention, and pile-up plans lose more in the engine than
  the surrogate predicts.
* **No ablation is dominated by `full`.** `qdaam_fixed_weights` and `qdaam_no_congestion`
  are slightly better on response time; `full` is better on completion and SLA. With three
  seeds and non-overlapping-but-close standard deviations, none of these differences is
  claimable. That is exactly why Phase 6 exists: the ablation study must decide this with
  ≥30 seeds and Holm-corrected Wilcoxon tests, and it may well conclude that some proposed
  mechanisms do not pay for themselves. No tuning will be done to change that outcome.

## 8. Configuration added

`config/algorithm.yaml → qdaam.operators` gains `centre_rewards` (documented above);
`ablations.no_intelligent_init.init_strategies: ["random"]` is now explicitly an accepted
alias of `random_feasible`. Both are recorded in the file with comments.

## 9. Known limitations to carry into the report

1. QDAAM costs ~1.8× the GA's wall-clock per decision for the same evaluation budget.
2. The adaptive mechanisms cannot be credited from 3 seeds; Phase 6 must run the full grid.
3. Operator credit is aggregated per generation (implementation choice forced by the data
   rate); a per-offspring credit rule would be noisier, not better, at this budget.
4. The volatility signal is derived from scheduling-window arrival counts, which at 1 s
   windows and 300 tasks are small integers — it is a coarse burst detector, not a
   high-resolution arrival-rate estimate.
