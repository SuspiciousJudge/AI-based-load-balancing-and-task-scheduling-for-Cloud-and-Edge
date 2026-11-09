# Literature review, research gap and novelty positioning

Status: **Phase 1 (structured review completed).** Only papers whose metadata was
verified during this audit are listed with a DOI. Where a reported percentage could
not be checked against the paper text in this environment, the entry says
"not independently verified" instead of repeating a number.

---

## 1. Review protocol

* **Questions.** Q1 How is Cloud task scheduling evaluated (objectives, datasets, baselines)?
  Q2 What adaptivity already exists (weights, operators, exploration, offloading decisions)?
  Q3 Which mechanisms are combined *jointly* — task-level objective priorities, queue
  congestion, deadline urgency, search-operator selection and exploration control?
  Q4 What is missing for a Cloud-first system that can optionally use Edge nodes?
* **Sources.** Google Scholar / Springer / ACM / IEEE / ScienceDirect metadata via web search;
  the three papers supplied by the project brief; the official Borg trace documentation and
  schema (see `docs/dataset_documentation.md`).
* **Inclusion.** Peer-reviewed work on Cloud/Edge task scheduling, load balancing,
  metaheuristics, adaptive evolutionary computation and multi-objective scalarisation.
* **Exclusion.** Non-peer-reviewed blog claims, papers without a DOI/stable URL, and
  benchmark papers whose numbers could not be located at all (those are listed in §5 as
  "not verifiable here" rather than silently dropped).

## 2. Supplied papers (verified metadata and content)

### P1 — Altalhoni, H., Ali, N.H., Yunus, F., Atiewi, S. (2026). *A novel artificial intelligence based dynamic task scheduling and load awareness.* Cluster Computing 29, 159. DOI [10.1007/s10586-026-05948-7](https://doi.org/10.1007/s10586-026-05948-7)

* **Problem.** Fog/Edge scheduling of heterogeneous IoT workloads under variable load:
  energy inefficiency and SLA breaches.
* **Method.** Multi-stage pipeline: (i) task classification fog-vs-cloud, (ii) urgency/priority
  ordering of fog tasks via an "emergency score", (iii) bipartite-graph-assisted Deep Q-Network
  ("SUPER DQNET") for fog placement, (iv) cloud VM selection by a binary owl-inspired optimizer (BOON).
* **Environment / baselines.** iFogSim2; baselines EEIOMT, EaDO, Random, RR, FCFS.
* **Metrics.** Energy, throughput, SLA violations.
* **Reported results (as stated in the abstract).** Up to 35 % energy reduction, ≈40 % throughput
  increase, >40 % decrease in SLA violations. *These are the authors' claims; we did not re-run them.*
* **Limitations relative to QDAAM.** The adaptivity is split across two learners/optimisers with
  task *classification* as a front-end; objective weights are not context-parameterised per task,
  search-operator selection is not adapted online, and the environment is fog-first rather than
  Cloud-dominant with Edge as a secondary tier. Their "urgency" affects ordering, not the search objective.
* **Relevance.** Closest published work in spirit (urgency + load awareness + metaheuristic + DQN).
  QDAAM must therefore *not* claim "first adaptive scheduler"; it must claim the specific joint
  adaptation documented in §4.

### P2 — Yamari, S., Benlahmar, E.H. (2026). *AI-Based Load Balancing in Cloud Computing: A Systematic Review and Future Directions.* Mathematical Modeling and Computing 13(1), 102–113. DOI [10.23939/mmc2026.01.102](https://doi.org/10.23939/mmc2026.01.102)

* **Type.** Systematic literature review of AI/ML-based Cloud load balancing.
* **Findings (abstract).** AI techniques improve scalability, reduce energy consumption and raise
  availability; **computational complexity and training overhead remain open problems**, and hybrid
  AI models are proposed as the direction forward.
* **Limitation for our purpose.** Review-level only; no common benchmark, so reported gains are not
  comparable across studies.
* **Relevance.** Directly supports two QDAAM design constraints: (i) a *bounded* per-decision search
  budget with measured overhead, and (ii) explicit reporting of scheduling overhead, which many
  AI schedulers omit.

### P3 — Devi, N., Dalal, S., Solanki, K., Dalal, S., Lilhore, U.K., Simaiya, S., Nuristani, N. (2024). *A systematic literature review for load balancing and task scheduling techniques in cloud computing.* Artificial Intelligence Review 57, 276. DOI [10.1007/s10462-024-10925-w](https://doi.org/10.1007/s10462-024-10925-w)

* **Type.** SLR of 63 articles (2014–2024) on optimisation and ML techniques for Cloud load balancing
  and task scheduling.
* **Findings (paper text).** Load balancing between VMs is NP-hard; traditional algorithms
  (FCFS, Min-Min, SJF, ESCE, Throttled) scale poorly or are slow; metaheuristics and ML are the
  dominant modern families; the review categorises approaches as conventional, heuristic,
  meta-heuristic, ML-centric and hybrid.
* **Limitations identified by the review itself.** Heterogeneous metric definitions, simulation-only
  evaluation, and workload-specific tuning make cross-paper comparison unreliable.
* **Relevance.** Motivates our experimental protocol: identical workloads, identical resource
  configuration, identical normalisation bounds, paired seeds and non-parametric statistics.

## 3. Supporting literature used for design decisions

| # | Work | Used for | Key point actually used |
| --- | --- | --- | --- |
| L1 | Tirmazi et al., *Borg: the next generation*, EuroSys '20, [10.1145/3342195.3387517](https://doi.org/10.1145/3342195.3387517) | Dataset | Defines the 2019 trace semantics (event types, 300 s usage windows, normalised resources) |
| L2 | Verma et al., *Large-scale cluster management at Google with Borg*, EuroSys '15, [10.1145/2741948.2741964](https://doi.org/10.1145/2741948.2741964) | Dataset / workload realism | Priority classes, preemption, cell structure |
| L3 | Braun et al., *A comparison of eleven static heuristics…*, JPDC 61(6):810–837, 2001, [10.1006/jpdc.2000.1714](https://doi.org/10.1006/jpdc.2000.1714) | Baselines | Canonical Min-Min definition and fair-comparison practice |
| L4 | Calheiros et al., *CloudSim…*, SPE 41(1):23–50, 2011, [10.1002/spe.995](https://doi.org/10.1002/spe.995) | Simulator design | Discrete-event Cloud modelling conventions |
| L5 | Beloglazov, Abawajy, Buyya, FGCS 28(5):755–768, 2012, [10.1016/j.future.2011.04.017](https://doi.org/10.1016/j.future.2011.04.017) | Energy model | Linear `P(u)=P_idle+(P_max−P_idle)u` host power model |
| L6 | Zhang & Li, *MOEA/D*, IEEE TEVC 11(6):712–731, 2007, [10.1109/TEVC.2007.892759](https://doi.org/10.1109/TEVC.2007.892759) | Objective scalarisation | Decomposition/scalarisation with a weight vector; weight choice is the design variable |
| L7 | Deb et al., *NSGA-II*, IEEE TEVC 6(2):182–197, 2002, [10.1109/4235.996017](https://doi.org/10.1109/4235.996017) | Elitism | Elite preservation in evolutionary search |
| L8 | Kennedy & Eberhart, *Particle swarm optimization*, ICNN 1995, [10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968) | PSO baseline | Canonical velocity update |
| L9 | Thierens, *An adaptive pursuit strategy for allocating operator probabilities*, GECCO '05, [10.1145/1068009.1068251](https://doi.org/10.1145/1068009.1068251) | Operator selection | Probability-matching over operators with a minimum probability (no permanent elimination) |
| L10 | Burke et al., *Hyper-heuristics: a survey of the state of the art*, JORS 64(12):1695–1724, 2013, [10.1057/jors.2013.71](https://doi.org/10.1057/jors.2013.71) | Framing | Online selection of low-level heuristics is an established idea — QDAAM must be positioned as a *selection + weighting* scheme, not as a new paradigm |
| L11 | Konjaang & Xu, *Meta-heuristic approaches for effective scheduling in IaaS cloud: a systematic review*, JNSM 29(2), 2021, [10.1007/s10922-020-09577-2](https://doi.org/10.1007/s10922-020-09577-2) | Baselines | GA/PSO/ACO families dominate IaaS task scheduling comparisons |
| L12 | Kumari & Jana, *A metaheuristic-based task offloading scheme…*, Cluster Computing 27:4589–4603, 2024, [10.1007/s10586-023-04193-6](https://doi.org/10.1007/s10586-023-04193-6) | Comparison / statistics | Discrete Jaya for offloading (delay vs. resource utilisation), validated with the Friedman test |
| L13 | Latip et al., *Metaheuristic task offloading approaches for minimization of energy consumption on edge computing: a systematic review*, Discover IoT 4:35, 2024, [10.1007/s43926-024-00089-y](https://doi.org/10.1007/s43926-024-00089-y) | Gap evidence | In this review corpus, deadline appears in only ≈7 % of studies and fault tolerance in ≈4 %; energy and delay dominate |
| L14 | Azizi et al., *DECO: a deadline-aware and energy-efficient algorithm for task offloading in MEC*, IEEE Systems Journal 17(1):952–963, 2023, [10.1109/JSYST.2022.3185011](https://doi.org/10.1109/JSYST.2022.3185011) | Deadline-awareness | Deadline + energy trade-off is solved as a two-objective problem, not with per-task adaptive weights |
| L15 | Friedman (1937) [10.1080/01621459.1937.10503522](https://doi.org/10.1080/01621459.1937.10503522); Wilcoxon (1945) [10.2307/3001968](https://doi.org/10.2307/3001968) | Statistics | Rank-based omnibus and paired tests for multi-algorithm comparison |

Papers that were *searched for but could not be verified* in this environment (no DOI
confirmable, or only secondary mentions) are deliberately **not cited** anywhere in this
project. No numbers from unverified sources appear in our results.

## 4. Research gap and how QDAAM differs

### 4.1 What already exists (so it cannot be claimed as novel)

1. **Multi-objective scalarisation with weights** — standard since MOEA/D (L6); weights are
   typically fixed or uniformly sampled.
2. **Adaptive operator selection / hyper-heuristics** — well established (L9, L10).
3. **Deadline-aware and energy-aware offloading** — common (L13, L14).
4. **ML/DQN-based Cloud–Edge scheduling with urgency ordering** — P1, P2.
5. **Adaptive exploration parameters** in evolutionary algorithms — long-standing practice
   (stagnation-based restarts, adaptive mutation rates).

### 4.2 What is *not* jointly addressed in the verified literature

| Dimension | Typical prior work | QDAAM |
| --- | --- | --- |
| Objective weights | fixed, or one weight vector for the whole run | **per-task, per-decision** softmax weights from a 5-D context $\mathbf Z_i(t)$ |
| Context features | one or two (e.g. deadline or load) | urgency, priority, congestion, network sensitivity, cost sensitivity — together |
| Search adaptivity | fixed mutation/exploration or restart on stagnation | exploration probability driven by **stagnation + workload volatility + congestion**; operator probabilities by EMA-gain with a floor |
| Congestion | used in the placement heuristic only | enters the objective ($f_{LB}$), the context vector, **and** the mutation operator's target selection |
| Resource tiers | Cloud-only, or Edge-only | Cloud-first with Edge as a **feasibility-checked optional** tier, latency-driven |
| Overhead | rarely measured | per-decision wall-clock and evaluation counts reported and compared |
| Evaluation | single workload, few seeds | 4 scenarios × 4 resource profiles × 30 seeds, paired tests, frozen normalisation bounds, ablations |

### 4.3 Claims this project is allowed to make

* **Supported by design + literature comparison:** QDAAM is a *specific combination* of
  (a) context-dependent objective weighting, (b) congestion-aware mutation,
  (c) stagnation/volatility/congestion-driven exploration control, (d) deadline-urgency
  context, and (e) feasibility-aware Cloud–Edge allocation.
* **To be supported only by our own experiments:** any statement that QDAAM outperforms
  FCFS/RR/Min-Min/Least-Loaded/GA/PSO/Adaptive-weight-GA on a given metric, and any
  statement about which mechanism contributes most (ablation).
* **Not allowed:** "first", "novel AI", "state-of-the-art", or any imported percentage gain.

### 4.4 Threats to validity to state in the report

* Simulated infrastructure: absolute response times are not Google/AWS measurements.
* Workload is a *resampling* of real trace arrivals and runtimes, not a replay of a live cell.
* Edge tier specifications are assumptions; results comparing Cloud-to-Edge ratios are
  conditional on those assumptions.
* Competitor algorithms are our re-implementations under a shared budget; a different
  tuning could change rankings. Mitigation: identical evaluation budgets, documented
  parameters, and sensitivity analysis on the budget itself.
