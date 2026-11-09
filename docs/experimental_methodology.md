# Experimental methodology (Phase 1, frozen protocol)

The protocol is fixed before results are produced, and every reported number must be
traceable to (config file, seed, algorithm, scenario, resource profile).

---

## 1. Design

**Factors**

| Factor | Levels |
| --- | --- |
| Algorithm | FCFS, RR, Min-Min, Least-Loaded, GA, PSO, Adaptive-weight GA, QDAAM |
| Workload scenario | light, heavy, spike, deadline-critical |
| Workload size | 100, 500, 1 000, (5 000; 10 000 only if runtime permits) |
| Resource profile | cloud_dominant_8c_2e, cloud_only_8c_0e, heterogeneous_6c_4e, cloud_with_more_edge_4c_6e |
| Replicate | 30 independent seeds |

The **primary** analysis uses `cloud_dominant_8c_2e`, all 8 algorithms, 4 scenarios,
3 sizes, 30 seeds. Secondary analyses vary the resource profile and run ablations and a
parameter-sensitivity study.

**Common random numbers.** For a given (scenario, size, seed), the task list — arrivals,
$MI$, memory, IO sizes, deadlines, priority classes, category, network sensitivities — is
generated **once**, written to `results/raw/workloads/`, hashed, and reused by every
algorithm. Resource availability events are also part of that realisation. This makes all
comparisons paired.

**Seeds.** `seed = master_seed + 1000*scenario_id + 100*size_id + run_index`; the scheduler's
own RNG is derived from `(seed, decision_index)` so that a decision is reproducible in isolation.

## 2. Scenarios

| Scenario | Arrival rate | Deadline | Priority mix | Extra |
| --- | --- | --- | --- | --- |
| light | 0.5× trace rate | 6× best-case RT (±40 % jitter) | 10/30/60 | — |
| heavy | 2.0× trace rate | 4× best-case RT | 20/40/40 | — |
| spike | 1.0× then 5× for 600 s | 5× best-case RT | 15/35/50 | one Cloud VM removed 1500–1700 s |
| deadline | 1.2× trace rate | 2× best-case RT (±70 %) | 40/40/20 | — |

Deadlines are generated from the *minimum achievable* response time, so "2× best-case" is
tight but achievable — no scenario has provably impossible deadlines for all tasks.

## 3. Metrics (definitions in `docs/mathematical_model.md`, §9–11)

Response time, execution time, wait, network delay, makespan, total/average cost, total energy,
average CPU/memory utilisation, load-imbalance index, deadline-violation rate, satisfaction rate,
throughput, success rate (completed / submitted, including `failed_no_resource`), scheduling
overhead (wall-clock, ms/decision and total), resource overload count, convergence (best fitness
per generation), and the objective value itself.

**Improvement %** for a minimised metric: $100\,(b-p)/b$; for a maximised metric: $100\,(p-b)/b$;
zero denominators are reported as `n/a` instead of an infinite number.

## 4. Statistics

1. **Paired comparisons** per (scenario, size, metric): Wilcoxon signed-rank test (two-sided)
   on the 30 paired runs, Holm–Bonferroni correction across the 7 baselines.
2. **Omnibus**: Friedman test across all 8 algorithms per (scenario, size, metric); if
   significant, Nemenyi post-hoc with a critical-difference diagram.
3. **Effect size**: rank-biserial correlation for Wilcoxon pairs, Cliff's delta for
   distributional comparisons; both with 95 % bootstrap CIs (10 000 resamples).
4. **Descriptive**: mean, SD, median, IQR, 95 % CI of the mean (bootstrap).
5. A result is called significant only when the corrected p-value < 0.05; the report always
   prints the raw and corrected p-values and the effect size.

## 5. Hyperparameter calibration (no test-set tuning)

* $\boldsymbol\beta$, $\lambda^{\text{base}}$, $E_{\min/\max}$, $a,b,c$, $\eta$, $p_{\min}$ are
  set from the literature-motivated defaults in `config/algorithm.yaml` and then checked on
  **validation scenarios only**: `light` and `heavy`, sizes 100/500, seeds 1–5.
* Normalisation bounds come from the same validation runs and are frozen.
* The reported experiments (spike, deadline, all sizes with seeds 1–30) are **not** used for
  parameter choice. The sensitivity study (§6) is reported separately and does not retro-fit
  the main parameters.

## 6. Sensitivity study

Population size {10, 20, 40}, generations {10, 25, 50}, $\alpha$ {0.3, 0.6, 0.9},
$\beta_{\text{SLA,urgency}}$ {0.75, 1.5, 3.0}, edge count {0, 2, 4, 6} — one factor at a time,
size 500, `heavy`, 10 seeds. Purpose: show the conclusion is not an artefact of one setting.

## 7. Ablations

Six variants (§8 of `algorithm_design.md`) under `heavy` and `deadline`, sizes 500/1 000,
30 seeds, same pairing. Reported: absolute metrics, % change vs. full QDAAM, and a
Friedman/Nemenyi ranking across variants.

## 8. Runtime budget and honest reporting

* Per-decision wall-clock guard 400 ms; an experiment reports the *number of runs actually
  completed*; if the grid is trimmed (e.g. size 5 000 limited to 15 seeds), the report says so.
* Small batches are allowed a reduced evaluation budget, applied identically to GA/PSO/QDAAM
  (see `algorithm_design.md` §6). This is disclosed because it is a real constraint of online
  scheduling, not a way to favour QDAAM.
* Wall-clock overhead is hardware-dependent; therefore the *fair* search-cost measure is the
  evaluation count, and wall-clock is reported as a secondary, clearly-labelled measurement.

## 9. Reproducibility

`python experiments/run_comparison.py --config config/experiments.yaml --seed 1 --size 500 --scenario heavy`
regenerates the workload deterministically, runs all algorithms, and writes
`results/processed/comparison_heavy_500_seed1.json`. Aggregation
(`experiments/run_analysis.py`) recomputes statistics from those per-run files.
Each result file embeds the git commit, the config hash, the workload hash and the library versions.

## 10. Threats to validity

Internal: our baseline implementations could be weaker than the originals (mitigated by the
canonical definitions in `algorithm_design.md` §7 and by giving all metaheuristics the same budget).
External: simulated provider, synthetic Edge specs, resampled trace (not a live replay).
Construct: energy/cost are model outputs; load imbalance is one of five objectives, not a target
to be gamed by idling.
Conclusion: 30 seeds per cell with paired tests; effect sizes reported alongside p-values.
