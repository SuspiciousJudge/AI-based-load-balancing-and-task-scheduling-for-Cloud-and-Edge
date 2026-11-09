# Development plan (Phase 1 deliverable) and open decisions

## 1. Where the project stands

| Phase | Content | Status |
| --- | --- | --- |
| 1 | Research, dataset audit, model, gap, plan | **complete (this document set)** |
| 2 | Dataset pipeline (loader → validator → preprocessor → workload generator) | **complete** (36 tests pass) |
| 3 | Cloud–Edge discrete-event simulator | **complete** (72 tests pass) |
| 4 | Baseline schedulers | next |
| 5 | QDAAM implementation | planned |
| 6 | Experiments (comparison, scenarios, ablation, sensitivity, statistics) | planned |
| 7 | Streamlit dashboard (9 pages) | planned |
| 8 | Research report | planned |

## 2. Verified facts that shape the plan

1. The full Borg-2019 trace is **not reachable from this environment**
   (`storage.googleapis.com` blocked, no BigQuery credentials). Two *real, documented
   derivations* of Borg-2019 are committed instead (`docs/dataset_documentation.md` §4), and
   the pipeline accepts raw JSON shards / BigQuery Parquet exports unchanged.
2. The primary workload source has **990 042 jobs / 1 861 447 task instances** with arrivals,
   task counts and measured task runtimes — enough to drive arrivals and work volumes. It has
   **no CPU/memory requests, no deadlines, no IO sizes**: those are derived or synthesized and
   labelled as such.
3. The secondary source has resource-shape information (memory requests, priorities, failure
   rate) but is heavily clipped upstream; it is used for **distributions only**.
4. Runtimes in the primary source are measured `FINISH − SCHEDULE`, median 124.9 s, p99 3 615 s.
   Instruction counts must therefore be derived with a declared reference capacity
   (2 000 MIPS ≈ 1 GCU), documented as an assumption.
5. Machine: 2 vCPU, 3 GB RAM. The experiment grid must be budgeted explicitly (see §5).

## 3. Architecture to be implemented

```
config/            simulation.yaml resources.yaml algorithm.yaml experiments.yaml
data/raw           two committed Borg-2019 derivations + source provenance
data/processed     internal task tables (parquet) + manifest
src/data           dataset_loader, dataset_validator, dataset_preprocessor,
                   workload_generator, feature_mapping
src/models         task, resource, schedule, simulation_event
src/infrastructure cloud_manager, edge_manager, resource_manager, network_model,
                   energy_model, cost_model, queue_manager
src/optimization   normalization, objective_function, urgency_model, congestion_model,
                   adaptive_weights, adaptive_search, operators, population, repair, qdaam
src/baselines      fcfs, round_robin, min_min, least_loaded, genetic_algorithm,
                   particle_swarm, adaptive_weight_ga
src/simulation     simulation_engine (SimPy), event_manager, scheduler_interface,
                   execution_engine
src/evaluation     metrics, experiment_runner, statistical_analysis, ablation_study,
                   result_exporter
src/visualization  plots, report_generator
app/               Streamlit app with 9 pages
experiments/       run_preprocess, run_comparison, run_ablation, run_workload_scenarios,
                   run_sensitivity, run_analysis
tests/             model, math, scheduler, simulation, metrics, statistics, config tests
docs/              dataset_documentation, mathematical_model, algorithm_design,
                   experimental_methodology, research_gap, limitations, development_plan,
                   research_report (written after experiments)
```

**Key interface contracts** (frozen now to avoid rework):

* `TaskScheduler.schedule(window: list[Task], state: SystemState, rng) -> Decision`
  where `Decision` carries `assignment`, `lambdas`, `candidates`, `explanation`, `trace`, `overhead_ms`.
* `SystemState` is an immutable snapshot (dataclass) exposing per-resource utilisation, queue,
  in-service remaining work, availability — enough for *prediction*, nothing from the future.
* `SimulationEngine.run(tasks, scheduler, resources) -> EpisodeResult` with per-task records,
  utilisation time series, energy, event log, and scheduler traces.

## 4. Open technical decisions taken (and why)

| Decision | Choice | Rationale |
| --- | --- | --- |
| Project location | repository root (not a nested `cloud_edge_qdaam/` dir) | the repo *is* the project; the brief allows modifying the structure |
| Simulator | SimPy 4 discrete-event | requested, deterministic, well suited to queueing + resource events |
| PDF export | `matplotlib.backends.backend_pdf` | avoids an extra dependency (reportlab) |
| Parquet | pyarrow | pinned in requirements |
| Dashboard result source | files produced by experiment scripts only | brief forbids hardcoded charts |
| 5 000 / 10 000-task runs | executed with a checkpointed runner, subset of seeds if needed | 2 vCPU budget; the report states actual counts |

## 5. Compute budget (measured on this machine)

* Target: a single 500-task `heavy` run for 8 algorithms ≈ 30–90 s.
* Main grid (100/500/1 000 × 4 scenarios × 8 algorithms × 30 seeds = 2 880 runs) is too large
  for 2 vCPU. Plan: run **all** algorithms for 100 and 500 tasks with 30 seeds, and 1 000 tasks
  with 30 seeds for the 4 competitive metaheuristics + FCFS/RR/Min-Min/Least-Loaded if the
  measured cost allows; otherwise reduce the seed count to 15 for the 1 000-task cell and report
  the reduction. Sizes 5 000/10 000 are executed for a 5-seed subset as a scalability check.
* All reductions are recorded in `results/processed/experiment_manifest.json` and stated in the report.

## 6. Phase 2 entry criteria (definition of done)

1. `python -m src.data.dataset_preprocessor` produces `data/processed/borg2019_tasks_sample.parquet`
   with the internal schema and a manifest (sha256, counts, provenance map).
2. Validation rejects malformed inputs with clear exceptions (tested with corrupted fixtures).
3. `workload_generator.py` reproduces the four scenarios deterministically from a seed and
   writes hashes; the synthetic fallback is clearly labelled.
4. `pytest tests/test_dataset.py` passes.
5. `docs/dataset_documentation.md` gains an appendix with the *actual* processed-workload
   statistics (not the raw ones).

## 7. Phase 4 completion record (baselines + optimisation core)

Status: **complete**, `python3 -m pytest tests -q` → 109 passed (72 pre-existing + 37 new).

Delivered:

* `src/optimization/*` — problem tensors, vectorised surrogate evaluator, repair, urgency,
  congestion, adaptive/fixed weights, scalarisation with penalties, search budget helpers.
* `src/baselines/*` — FCFS, Round Robin, Least Loaded, Min-Min, GA, PSO, Adaptive-Weight GA.
* `src/scheduler_factory.py` — name → scheduler registry used by the tests and Phase 6 runner.
* `config/normalization_bounds.yaml` — frozen bounds produced by
  `scripts/calibrate_normalization.py` (light/heavy validation windows, 5th–95th pct).
* `scripts/run_baselines.py` — Phase-4 sanity sweep; `docs/baselines_and_optimization.md` —
  decisions, fairness controls and the two diagnostics (surrogate bias, GA/PSO trade-off).

Two deliberate scope notes for Phase 5/6:

1. The load-imbalance surrogate now uses per-core MIPS (single-core seconds), matching
   `docs/mathematical_model.md` §5; the earlier total-MIPS version is in git history and
   should not be reintroduced.
2. GA/PSO under-perform the constructive heuristics on realised latency under the frozen
   fixed weights. This was **not** tuned away. Phase 6 must report engine-measured metrics
   and the surrogate/engine bias, so any QDAAM advantage has to hold on both.

Next phase (5): QDAAM itself — adaptive exploration (Eq. 12), EWMA adaptive operator
selection (§10.4), congestion-aware mutation (§10.5), intelligent initialisation (§10.6),
elitism and repair wired into `MetaheuristicScheduler.search()`, plus the six ablation
variants.

## 8. Phase 5 completion record (QDAAM)

Status: **complete**, `python3 -m pytest tests -q` → **147 passed** (109 pre-existing + 38/41 new).

Delivered:

* `src/optimization/adaptive_search.py` — adaptive exploration `E(g,t)` and the EWMA
  operator selector (with the documented reward and centring).
* `src/optimization/operators.py` — local reassignment, congestion-aware mutation, random
  exploration, built on a precomputed `OperatorContext`.
* `src/optimization/population.py` — four intelligent-initialisation strategies.
* `src/optimization/qdaam.py` — `QDAAMConfig` (six variants) and the main loop.
* `src/schedulers/qdaam_scheduler.py` + registry entries `qdaam`, `qdaam_<variant>`.
* `scripts/run_phase5_check.py`, `docs/qdaam_implementation.md`, `tests/test_qdaam.py`.

Three findings that changed the implementation (details in `docs/qdaam_implementation.md`):

1. The literal per-generation reward gives no signal at online scale (scores underflowed to
   1e-46); fixed with aggregated per-generation credit including a quality term, centred
   rewards, and episode-persistent scores. Operator probabilities now range 0.21–0.49 with
   the 0.10 floor intact.
2. Per-child evaluation made QDAAM 7× slower and gave it 470 vs 520 evaluations; both are
   fixed, and a test now asserts exact evaluation parity with GA/PSO.
3. Profiling removed an O(P²·N) diversity metric and a per-offspring `rng.choice`;
   remaining cost is 40.7 ms vs 23.2 ms (GA) per decision — reported as a limitation.

Next phase (6): the full experiment grid — all scenarios, ≥30 seeds, 19 metrics with units,
mean/std/95 % CI, Wilcoxon signed-rank with Holm correction, Friedman omnibus test,
Cliff's delta, and the six-variant ablation study.
