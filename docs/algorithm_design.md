# QDAAM algorithm design and baseline specifications

**QDAAM — Queue- and Deadline-Aware Adaptive Metaheuristic.** This document fixes the
operators, encodings, budgets and baseline definitions *before* implementation, so that the
implementation can be tested against a written contract.

---

## 1. Problem statement (scheduling view)

At decision time $t$ a *scheduling instance* is a pair
$(\mathcal T_{\text{new}},\ \mathcal S(t))$: a batch of newly arrived tasks and the system
state (per-resource utilisation, queue contents, in-service tasks, availability). A **schedule**
is a mapping $x:\mathcal T_{\text{new}}\rightarrow\mathcal R$ assigning each task to one resource.
Find

$$
x^\star=\arg\min_x F(x,t)\quad\text{s.t.}\quad \text{cpu}(j)\le \text{MIPS}_j,\ \ \text{mem}(j)\le \text{MEM}_j,\ \ \alpha_j(t)=1,\ \ \lvert\mathcal Q_j\rvert\le Q^{\max}_j
$$

with $F$ from `docs/mathematical_model.md` §10.3. The feasibility conditions are enforced by
repair + penalty, never ignored.

**Batch semantics used everywhere (online and offline).** Tasks are grouped by *arrival
window* (length = 1 s by default). At the start of window $k$ the scheduler sees **only** tasks
with $A_i\le t_k$; tasks arriving later are invisible. This makes batch experiments and the
online simulation use exactly the same information set, so "offline" experiments do not leak
future knowledge.

## 2. Encoding

* **Resource-assignment chromosome** $x\in\mathbb Z_{M}^{N}$: gene $i$ is the resource index of task $i$.
* Repair keeps $x$ feasible; the decoder turns $x$ into per-resource sequences ordered by
  (priority class desc, deadline asc, arrival asc) — i.e. the *dispatch order* is deterministic
  given $x$, which makes the fitness function deterministic and fair across algorithms.
* PSO uses the same integer encoding through a sigmoid-rounded continuous vector
  (`discrete_encoding: sigmoid_round`), so both algorithms search the same space.

## 3. Fitness evaluation (shared by GA / PSO / adaptive-GA / QDAAM)

1. Simulate the assignment symbolically on the *current* state: for each resource, apply the
   queue model of `mathematical_model.md` §5 in dispatch order to obtain $WT$, $ET$, $NT$,
   $CT$, $V$, cost and energy per task.
2. Compute $\mathbf f$, normalise with the **frozen** bounds (`config/normalization_bounds.yaml`).
3. Scalarise with the fitness function — fixed weights for GA, adaptive for QDAAM/adaptive-GA.
4. Add $\Omega(x)$.

Budget accounting: one fitness evaluation = one call of step 1. All algorithms get
`max_fitness_evaluations` (default 1 200 per decision) and a wall-clock guard
(`wall_clock_budget_ms`, default 400 ms) that aborts the search and returns the best-so-far.
Both are reported per run.

## 4. QDAAM main loop

```
procedure QDAAM(T_new, S(t)):
    Z_i   <- context(i, S(t))                    # 5 features, each in [0,1]
    Lam   <- adaptive_weights(Z_i)               # per-task lambda, rows sum to 1
    P0    <- intelligent_init(T_new, S(t))        # 4 strategies + random fill
    P     <- repair_all(P0)
    score P with F(., t, Lam)
    best  <- elites(P, k=elite_count)
    stag  <- 0 ; s_o <- initial_scores
    for g in 1..G until eval_budget exhausted:
        E   <- exploration_probability(stag, volatility(t), congestion(t))
        for each offspring slot:
            p_o <- operator_probabilities(s_o)          # softmax with floor p_min
            op  <- sample(p_o)
            if U(0,1) < E: op <- random_exploration
            child <- op(parents selected by tournament, Lam, S(t))
            child <- repair(child)
            f_child <- F(child)
            s_op  <- EMA(s_op, relative_gain_of_op)
        P     <- elitist_survival(P ∪ children)             # k elites guaranteed
        stag  <- 0 if F(P.best) improved else stag+1
    return best_assignment(P)
```

**Pseudocode-level guarantees** (each has a unit test):
1. elites are never lost (elitist survival, §5.11 of the brief);
2. $\lambda$ rows are positive and sum to 1;
3. repair is applied to every candidate before it can become `best`;
4. the search respects the evaluation and wall-clock budgets;
5. an infeasible candidate can never beat a feasible one (penalty dominates);
6. the same seed reproduces the same decision (deterministic RNG streams per decision).

## 5. Components

### 5.1 Intelligent initialisation (4 deterministic heuristics + 1 random)

| Strategy | Rule |
| --- | --- |
| least-loaded | assign each task to $\arg\min_j \big(U_j + \lvert\mathcal Q_j\rvert/Q^{\text{ref}}\big)$ |
| earliest-finish-time | $\arg\min_j \big(WT_{ij}+ET_{ij}\big)$ |
| deadline-aware | $\arg\min_j$ of predicted $CT_{ij}$ among resources where $CT_{ij}\le D_i$; fall back to earliest-finish |
| random-feasible | uniform over currently feasible resources |

Population slots are filled round-robin over these strategies; the last slot(s) are random to
keep diversity. `no_intelligent_init` ablation uses random only.

### 5.2 Operators (three, as required)

| Operator | Definition | Purpose |
| --- | --- | --- |
| **local_reassignment** | pick one task, move it to a *different feasible* resource sampled from the 3 best by predicted $CT$ | exploitation |
| **congestion_mutation** | pick the most congested resource $j^\*$ (by $G_j$), pick a task on it, move to the feasible resource minimising $G_j+\text{normalised predicted }CT$ subject to $D_i$ slack; if no improvement, swap with a task on a low-congestion resource | relieves queue spikes |
| **random_exploration** | reassign a random subset (size = max(1, ⌈0.1N⌉)) of tasks uniformly over feasible resources | escapes local optima |

All operators return *feasibility-checked* candidates; `repair` is still applied as a safety net.

### 5.3 Repair (`repair.py`)

```
procedure REPAIR(x):
    for j in resources: recompute cpu(j), mem(j) from scratch
    for each task i in decreasing (priority class, then earliest deadline):
        if resource x_i is unavailable or violates cpu/mem/queue capacity:
            candidates <- feasible resources for i, ranked by predicted CT
            x_i <- first candidate that keeps j feasible after insertion
            if none: x_i <- least-loaded feasible resource; if still none: mark UNASSIGNED
    record repairs, unassigned task ids, and rejected candidates
    return x, repair_log
```

* Tasks with no feasible resource are **recorded as `unassigned`** (status `failed_no_resource`),
  counted in the metrics and never dropped silently; the penalty reflects them.
* The repair log is stored per decision so the dashboard can show "task T was moved from VM 5
  because its reservation would exceed memory".

### 5.4 Adaptive weights, urgency, congestion

Implemented exactly as specified in `mathematical_model.md` §10.1–10.3 and §11.
$\boldsymbol\beta$ coefficients live in `config/algorithm.yaml` and are calibrated on
**validation** scenarios only (`seeds 1–5`, `light` + `heavy`); the test scenarios
(`spike`, `deadline`, and the reported sizes) are not used for tuning.

### 5.5 Exploration / operator adaptation

As in `mathematical_model.md` §11. Traces of $E(g,t)$, $p_o(g)$, $\bar G(t)$, $U_j(t)$ and
best fitness per generation are written to the decision trace, which powers the "Adaptive
Behaviour" dashboard page.

## 6. Scheduling overhead control

* Cost is bounded per *window*, not per task alone: the window's task count and the evaluation
  budget determine the work. With $N_{\text{win}}$ new tasks, a decision costs
  $O(\text{max\_fitness\_evals}\cdot N_{\text{win}}\cdot M)$ numeric operations.
* `scheduling_overhead_ms` is measured as wall-clock time inside the scheduler and reported per
  run (mean/p95), together with total simulated time, so the ratio is explicit.
* Small batches ($N_{\text{win}}\le 2$, default) may use a shortened budget (`min_evals` floor of
  10 generations) — this is a *fairness* feature applied identically to GA/PSO/QDAAM.

## 7. Baselines (independent, no QDAAM mechanisms)

| # | Algorithm | Definition | Fixed vs adaptive | Notes |
| --- | --- | --- | --- | --- |
| 1 | **FCFS** | per window, tasks in arrival order → first resource with capacity, then earliest-available | n/a (no objective) | classic queue-order discipline |
| 2 | **Round Robin** | task $k$ → resource $(k \bmod M)$; skip if infeasible → next | n/a | |
| 3 | **Min-Min** (Braun et al. 2001) | iteratively pick the (task, resource) pair with minimum predicted $CT$, assign, update state | n/a | uses the same $CT$ predictor as everyone; window = `window_tasks` |
| 4 | **Least Loaded** | per task, $\arg\min_j \big(WT_{ij}+ET_{ij}\big)$ online | n/a | "least loaded" in the completion-time sense |
| 5 | **GA** | tournament selection, single-point crossover, uniform integer mutation, elitism 2 | **fixed** weights | standard formulation, no adaptation |
| 6 | **PSO** | canonical $v\leftarrow wv+c_1r_1(p-x)+c_2r_2(g-x)$, sigmoid-rounded to resource indices | **fixed** weights | discrete mapping is documented and identical for all PSO variants |
| 7 | **Adaptive-weight GA** | same GA operators as #5, same adaptive weights as QDAAM | **adaptive weights only** | isolates the value of adaptive search (this baseline is the key ablation of search adaptivity) |
| 8 | **QDAAM** | §4 | adaptive weights **and** adaptive search | |

Fairness rules encoded in code: identical task lists, identical resource config, identical
network/cost/energy models, identical feasibility checks, identical evaluation budget, identical
RNG seeding per decision, and the same fitness normalisation bounds (frozen globally).

## 8. Ablations

| Variant | Change | Isolates |
| --- | --- | --- |
| `full` | — | proposed system |
| `fixed_weights` | $\lambda_{ik}=\lambda^{\text{base}}$ for all $i,k$ (no context) | adaptive weighting |
| `no_search_adapt` | $E$ fixed at its mean, operator probabilities uniform | adaptive search |
| `no_congestion` | congestion mutation replaced by local reassignment; $c(t)$ removed from $Z$ | congestion awareness |
| `no_urgency` | urgency fixed at 0 in $Z$; deadline still in the objective | deadline urgency |
| `no_intelligent_init` | random initialisation only | initialisation |

Each variant changes **one** mechanism; everything else (budget, seeds, workload, repairs) is identical.

## 9. Decision log (engineering choices and why)

| # | Decision | Alternative rejected | Reason |
| --- | --- | --- | --- |
| D1 | SimPy discrete-event core | custom event loop | mature, deterministic with fixed RNG, standard in Cloud research (L4) |
| D2 | Window-based batch decisions (1 s) | per-task optimisation | keeps overhead bounded and identical across algorithms; avoids "QDAAM gets more search" bias |
| D3 | Fitness in evaluation counts + wall-clock guard | wall-clock only | results must be reproducible on slower machines |
| D4 | Frozen global normalisation bounds | per-algorithm normalisation | per-algorithm bounds would make scores incomparable (explicitly disallowed) |
| D5 | Concurrency share $1/\max(1,n_j+1)$ | fixed slowdown factor | interpretable: a task alone gets a full core share |
| D6 | Fluid queue prediction from real queue contents | $M/M/1$ formula with arrival rate | queue contents are known; fitting a stochastic model per decision would be noisy and slow |
| D7 | Cost = $ET\cdot CR$ only | + transfer charges | no defensible transfer price without inventing provider billing |
| D8 | Energy from piecewise-constant utilisation events | average-utilisation estimate | exact for the model, cheap to compute |
| D9 | Edge tier = smaller nodes with lower latency | edge as "cloud with less power" | makes the Cloud-vs-Edge trade-off observable |
| D10 | Unassigned tasks recorded, never dropped | drop and ignore | required by the brief; also needed for honest success-rate metrics |

## 10. Complexity

Per decision with $N$ tasks, $M$ resources, $E$ evaluations: fitness is $O(NM)$ to predict waits
(prefix sums per resource make it $O(N+M)$ after an $O(NM)$ cost table), so a decision is
$O(E\cdot NM)$ arithmetic operations, ≤ 1 200·N·M in the default configuration. Memory is
$O(NM)$ for the cost tables plus the population $O(\mu N)$.

## 11. Failure handling

* No feasible resource → task status `failed_no_resource`, counted, explained in the decision trace.
* Resource removed while tasks are running → tasks re-queued to the scheduler as *re-dispatch*
  events (modelled, not silently lost); the event appears in the log.
* Budget exhausted → best-so-far returned, flagged `budget_exhausted=True`.
* Non-finite fitness (numerical issue) → assertion in tests, exception at runtime with the
  offending decision dumped to `results/logs/`.
