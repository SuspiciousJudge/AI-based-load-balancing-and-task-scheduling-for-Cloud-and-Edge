# Phase 4 — Optimisation Core and Baseline Schedulers

This document records what was implemented in Phase 4, the design decisions behind it, and
the measured behaviour of every baseline. It is written *before* QDAAM exists so that the
baselines cannot be shaped around the proposed algorithm.

Realised code:

| Module | Responsibility |
| --- | --- |
| `src/optimization/problem.py` | `build_problem()` (tasks + snapshot → tensors) and `evaluate()` (vectorised surrogate evaluator) |
| `src/optimization/normalization.py` | `Normalizer`, frozen bounds, `bounds_from_samples()` |
| `src/optimization/repair.py` | constraint repair, feasibility test, violation amount |
| `src/optimization/urgency_model.py` | urgency `u_i(t)` (slack-based) |
| `src/optimization/congestion_model.py` | per-resource congestion `G_j(t)` and system congestion `C(t)` |
| `src/optimization/adaptive_weights.py` | context vector `Z_i`, adaptive weights `λ_ik(t)`, fixed mode |
| `src/optimization/objective_function.py` | scalarisation + constraint penalty |
| `src/optimization/search.py` | `SearchBudget`, tournament selection, elitism |
| `src/baselines/common.py` | `SchedulerSettings`, `GreedyScheduler`, `MetaheuristicScheduler` |
| `src/baselines/{fcfs,round_robin,least_loaded,min_min}.py` | constructive baselines |
| `src/baselines/{genetic_algorithm,particle_swarm}.py` | GA, PSO and the adaptive-weight GA control |
| `src/scheduler_factory.py` | name → scheduler registry (`fcfs`, `round_robin`, `least_loaded`, `min_min`, `ga`, `pso`, `adaptive_weight_ga`) |
| `scripts/calibrate_normalization.py` | one-off calibration of the frozen bounds |
| `scripts/run_baselines.py` | Phase-4 sanity sweep (not the final experiment runner) |
| `tests/test_baselines.py` | 37 tests: core maths, repair, budget, determinism, fairness, full episodes |

## 1. The shared surrogate

Every scheduler — heuristic or metaheuristic — is scored with **one** evaluator that
implements `docs/mathematical_model.md` §5–§8. This is what makes the comparison
meaningful: FCFS and GA are not judged by different yardsticks.

`build_problem()` materialises, once per scheduling window:

* `exec_s[i, j] = MI_i / MIPS_j^eff` with `MIPS_j^eff = MIPS_j / max(1, C_j)`;
* `network_s[i, j]` = upload + download + 2 × entry latency, with uplink/downlink capped by
  the node bandwidth;
* `cost[i, j] = ET_ij × CR_j`, `energy_j[i, j]` from the linear power model of
  `src/infrastructure/energy_model.py`;
* `work_ahead_mi[j]` = remaining work already queued or in service on node `j`
  (from `ResourceQueue.total_work_mi`, i.e. **derived from the real queue contents**, never
  from a random draw);
* `memory_allocated_mb`, `memory_capacity_mb`, `queue_length`, `queue_capacity_tasks`.

`evaluate(problem, assignments)` then simulates the window as a **fluid multi-lane
queue**: each node has `C_j` lanes; a task enters the earliest-free lane, waits for its
network transfer, executes, and occupies the lane until completion. It returns per-task
predictions plus ten scalars (`response_time`, `cost`, `energy`, `sla_violation`,
`load_imbalance`, `max_utilisation`, `makespan`, `overflow_memory`, `unavailable`,
`queue_overflow`). It accepts either a single `(N,)` assignment or a whole population
`(P, N)` — both APIs are exercised by tests, and no call site special-cases the shape.

### Load-imbalance definition (changed during Phase 4)

The first implementation divided each node's load by its **total** MIPS. That under-counts
busy multi-core nodes, because `capacity_mips` ignores lane parallelism while the wait model
does not. Load is now expressed in **single-core seconds**, consistent with §5:

```
L_j    = (W_j^ahead + Σ_{i→j} MI_i) / MIPS_j^eff          [s]
ρ_j    = L_j / max_k L_k
LI     = sqrt( mean_j (ρ_j − mean(ρ))² )
```

`LI ∈ [0, 0.3]` for any single-node concentration (0.3 = all work on one of two nodes), which
is what the calibrated bounds below reflect.

## 2. Repair

`repair(problem, assignment)` never drops a task — the simulator must be able to place every
task or explicitly report it as unplaceable:

1. order tasks by priority (descending), then deadline (ascending), then `MI` (descending);
2. for a task whose node cannot host it (unavailable, queue over capacity, memory over
   capacity), re-place it on the cheapest feasible alternative ranked by
   `RT_ij + 0.05 · memory_utilisation`;
3. repeat for up to `qdaam.repair.max_repair_attempts` passes; anything still unplaced is
   returned in `RepairResult.unassigned` (never silently lost).

Repair is idempotent on a repaired assignment (tested), so a metaheuristic cannot "gain"
fitness by being repaired twice.

## 3. Constraint penalty

`ObjectiveFunction` adds a scale-free penalty (relative memory overflow, infeasible
assignments, unassigned tasks, queue overflow). An absolute-MB formulation was tried first
and produced penalties of order `1e8`, swamping the normalised objectives; the relative
formulation keeps the penalty within an order of magnitude of the objective terms
(all-work-on-one-node ⇒ 18 169, versus 0.12 for a repaired assignment).

## 4. Frozen normalisation bounds

`config/normalization_bounds.yaml` is generated by
`python3 scripts/calibrate_normalization.py` from the **light and heavy validation
scenarios only** (seeds 1–5, 300-task workloads), using 5th–95th percentiles over three
candidate families: uniform random, all-work-on-one-node, round robin, and repaired
assignments. Current bounds:

| Objective | 5th pct | 95th pct |
| --- | --- | --- |
| response_time | 3.2049 | 287.03 |
| cost | 0.001426 | 0.19569 |
| energy | 74.235 | 10 054.7 |
| sla | 0.0 | 0.25 |
| load_imbalance | 0.29494 | 0.37305 |

The file is committed and read by `Normalizer.from_file()`. Re-running the calibration after
experiments begin would invalidate them, so it is marked one-off. Note the honest
consequence: `sla` often sits at 0 in calibration windows, so the bound is percentile-driven
rather than min/max-driven; the clip keeps values in `[0, 1]`.

## 5. Baselines

| Name | Formulation | Config knobs |
| --- | --- | --- |
| `fcfs` | tasks in arrival order, each on the node with the earliest predicted completion | — |
| `round_robin` | cyclic over *available* nodes in id order | — |
| `least_loaded` | minimum estimated completion time per task | `least_loaded.cost_bias` |
| `min_min` | windowed Min-Min: the shortest completion task is placed first on its best node, repeat | `min_min.window_tasks` |
| `ga` | textbook GA: integer chromosome, binary tournament (size 3), single-point crossover 0.9, uniform integer mutation 0.1, elitism 2 | `baselines.ga.*` |
| `pso` | canonical PSO (`w = 0.72`, `c1 = c2 = 1.49`, velocity clamp 4) with the documented `sigmoid_round` (softmax + arg-max) discrete mapping | `baselines.pso.*` |
| `adaptive_weight_ga` | **identical** GA search, but with QDAAM's adaptive weights instead of fixed weights | `baselines.adaptive_weight_ga.*` |

Deliberate fairness controls:

* **No baseline is weakened.** GA/PSO keep their conventional formulations and are not given
  repair-aware operators, intelligent initialisation or congestion awareness; those are
  QDAAM contributions and belong to the ablation study.
* **Fixed weights.** `ga` and `pso` use
  `baselines.ga.fixed_weights = {RT 0.30, cost 0.20, energy 0.15, SLA 0.25, LI 0.10}`
  (normalised to sum to one), passed as `lambda_base` in non-adaptive mode. A test asserts
  the reported weights equal this vector for every task.
* **The ablation control is exact.** `adaptive_weight_ga` is constructed from the same
  operator settings and the same seed; a test asserts operator rates, elitism and budget are
  identical and that *only* the weight mechanism differs.
* **Equal budgets.** Every metaheuristic draws from the same `SearchBudget`
  (`max_fitness_evaluations = 1200`, `population_size = 20`, `generations = 25`,
  `min_generations = 8`, 400 ms wall-clock guard). Accounting is by **fitness evaluations**,
  which is deterministic across machines; wall-clock is measured and reported
  (`Schedule.overhead_ms`) but never used to cut a search short in these runs.

## 6. Sanity sweep (real output)

`python3 scripts/run_baselines.py --scenario heavy --seeds 3 --size 300`, profile
`cloud_dominant_8c_2e` (8 Cloud VMs + 2 Edge nodes), heavy scenario, 300 tasks, seeds 1–3
(mean ± std over the three episodes):

| Algorithm | Completion | Mean response (s) | SLA violation | Energy (kWh) | Cost (CU) | Scheduler overhead (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| fcfs | 0.970 ± 0.019 | 175.9 ± 6.1 | 0.412 ± 0.021 | 0.334 | 14.96 | 0.32 |
| round_robin | 0.987 ± 0.005 | 112.8 ± 7.2 | 0.127 ± 0.029 | 0.336 | 14.00 | 0.25 |
| least_loaded | 0.981 ± 0.018 | 104.1 ± 7.0 | 0.067 ± 0.019 | 0.343 | 16.28 | 0.32 |
| min_min | 0.951 ± 0.009 | 95.3 ± 4.4 | 0.068 ± 0.013 | 0.328 | 15.33 | 0.78 |
| ga | 0.961 ± 0.009 | 145.6 ± 3.3 | 0.277 ± 0.030 | 0.310 | 11.59 | 21.6 |
| pso | 0.967 ± 0.003 | 144.6 ± 10.2 | 0.261 ± 0.026 | 0.324 | 12.66 | 16.9 |
| adaptive_weight_ga | 0.970 ± 0.011 | 160.1 ± 10.3 | 0.262 ± 0.037 | 0.331 | 12.16 | 21.4 |

This is a *smoke test of the plumbing*, not an experimental result: three seeds, one
scenario, and QDAAM does not exist yet. It will be superseded by Phase 6.

### Diagnostic 1 — the surrogate is not the engine

Per-task comparison of the scheduler's prediction with the realised value (heavy, 300
tasks, seed 1):

| Algorithm | Tasks | Predicted mean response | Realised mean response | MAE | Bias |
| --- | --- | --- | --- | --- | --- |
| least_loaded | 260 | 84.1 s | 93.3 s | 9.3 s | +9.3 s |
| ga | 239 | 85.5 s | 103.2 s | 20.6 s | +17.7 s |
| adaptive_weight_ga | 210 | 90.1 s | 113.6 s | 27.1 s | +23.5 s |

The surrogate systematically **under**-predicts response time, and it does so *more* for
search-based schedulers, whose balance-heavy plans pile work onto fewer, busier nodes and
therefore lose more to contention than the fluid model assumes. This is a property of the
model, not a bug: it is the documented "predicted vs realised" diagnostic of
`docs/mathematical_model.md` §11.

### Diagnostic 2 — GA/PSO lose to the constructive heuristics on latency here

Under the frozen fixed weights, `ga`/`pso` buy cost and energy (cost 11.6 vs 16.3 CU) by
accepting longer, more variable response times than `least_loaded`/`min_min`. Because the
realised response time is worse than predicted, the search is partly optimising the
surrogate's blind spot.

**Decision: do not tune the baselines to fix this.** Adjusting their weights or parameters
after seeing results would be exactly the kind of post-hoc tuning that makes a comparison
meaningless. Instead:

1. the phenomenon is recorded here as a limitation to carry into the report;
2. the final evaluation in Phase 6 uses **engine-measured** metrics for every reported
   number, so a scheduler that wins only on the surrogate does not win the experiment;
3. Phase 5 (QDAAM) will be evaluated against the same surrogate and the same engine, and any
   claim about its advantage must survive both — the surrogate/engine gap is reported
   alongside.

## 7. Known issues / follow-ups

* `config/normalization_bounds.yaml` is calibrated once; if the workload generator changes,
  it must be regenerated *before* any experiment, and that must be stated in the report.
* `SearchBudget.wall_clock_budget_ms` is enforced; on very large windows the population may
  stop early, so the effective evaluations are reported per decision
  (`DecisionRecord.evaluations`).
* PSO's initial population is a mild least-loaded bias; this is documented in the class
  docstring so it cannot be mistaken for an intelligent initialisation contribution.
* The `spike` and `deadline` scenarios are not used for calibration and consume the same
  frozen bounds — a deliberate choice so no algorithm sees scenario-specific scaling.
