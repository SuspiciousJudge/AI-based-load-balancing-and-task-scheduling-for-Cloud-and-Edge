# Mathematical model (Phase 1, frozen specification)

All formulas below are the *contract* the implementation must satisfy, and every symbol
used in code must map to one row of the notation table (§12). Units are SI-style;
"CU" is an abstract cost unit (1 CU = one currency unit of a simulated provider).

---

## 1. Task model

A task is a tuple

$$
T_i=\big(A_i,\, MI_i,\, MEM_i,\, S_i,\, O_i,\, D_i,\, P_i,\, K_i\big)
$$

| Symbol | Meaning | Unit | Source |
| --- | --- | --- | --- |
| $A_i$ | arrival (submission) time | s | trace `SUBMIT` time, shifted |
| $MI_i$ | computational requirement | million instructions (MI) | derived: measured runtime × reference MIPS |
| $MEM_i$ | memory requirement | MB | derived from normalised `resource_request.memory` |
| $S_i$ | input size | MB | synthetic scenario parameter |
| $O_i$ | output size | MB | synthetic scenario parameter |
| $D_i$ | relative deadline ($D_i>A_i$) | s | synthetic: $A_i+\text{slack}$ |
| $P_i$ | priority class | {0,1,2} = {low, med, high} | derived from trace `priority` |
| $K_i$ | category | enum | rule over scheduling class/priority/runtime |

Derived task features:

* **Size** $\;sz_i = MI_i$.
* **Best-case response time** used for urgency and deadline generation:
  $\;R^{\min}_i=\min_{j\in\mathcal R_i}\big(ET_{ij}+NT_{ij}\big)$ where $\mathcal R_i$ are the
  feasible resources at time $A_i$.

## 2. Resource model

$$
R_j=\big(\text{MIPS}_j,\ \text{MEM}_j,\ BW_j,\ L_j,\ CR_j,\ ER_j\big)
$$

with $\text{MIPS}_j$ [MI/s], $\text{MEM}_j$ [MB], $BW_j$ [Mbps], $L_j$ [s] one-way
propagation latency, $CR_j$ [CU/s], and $ER_j=(\text{P}^{\text{idle}}_j,\text{P}^{\text{max}}_j)$ [W].

Two tiers: $\mathcal R=\mathcal R^{\text{cloud}}\cup\mathcal R^{\text{edge}}$,
with $\lvert\mathcal R^{\text{cloud}}\rvert=8>\lvert\mathcal R^{\text{edge}}\rvert=2$ in the
primary configuration.

Each resource exposes dynamic state at time $t$: CPU used (MI/s of busy cores), memory
reserved (MB), queue $\mathcal Q_j(t)$, availability flag $\alpha_j(t)\in\{0,1\}$.

## 3. Execution time (with CPU sharing)

A resource runs at most $C_j$ tasks concurrently (cores). Let $n_j(t)$ be the number of
tasks in service. A newly dispatched task can use at most

$$
\text{MIPS}^{\text{eff}}_{ij}(t)=\text{MIPS}_j\cdot \min\!\Big(1,\ \frac{1}{\max(1,n_j(t)+1)}\Big)
\quad\text{for } n_j(t)<C_j,
\qquad \text{and } \text{MIPS}^{\text{eff}}_{ij}(t)=0 \text{ if the node is saturated.}
$$

Because the concurrency level changes over a task's life, the **execution time is
integrated over the realised schedule**, not from a snapshot:

$$
ET_{ij}=\sum_{k=1}^{K}\ \Delta t_k \cdot \frac{MI_i}{\text{MIPS}^{(k)}_{\text{eff}}}
\quad\text{with}\quad \sum_k \Delta t_k \cdot \text{MIPS}^{(k)}_{\text{eff}} = MI_i .
$$

For *prediction* inside the optimizer, a queueing estimate is used instead (§5), because
the realised interleaving is unknown before dispatch. The prediction uses the current
concurrency level and is documented as an approximation. There is **no arbitrary
slowdown constant**: the sharing factor $1/\max(1,n_j+1)$ is the only concurrency term and
it equals 1 when a task gets a whole core.

## 4. Network communication time

$$
NT_{ij}=\underbrace{\frac{S_i}{BW^{\text{up}}_{ij}}+L^{\text{up}}_{ij}}_{\text{upload}}
\;+\;\underbrace{\frac{O_i}{BW^{\text{down}}_{ij}}+L^{\text{down}}_{ij}}_{\text{download}}
$$

with $S_i,O_i$ in **megabits** (MB × 8) and $BW$ in Mbps so the quotient is seconds;
$L$ is one-way latency in seconds. Effective edge bandwidth is the bottleneck of client and
node links: $BW^{\text{up}}_{ij}=\min(BW^{\text{client,up}},BW_j)$.

Client→Cloud latency is larger than client→Edge latency (`config/simulation.yaml`), which is
the mechanism by which Edge nodes can win latency-sensitive tasks despite lower MIPS.

## 5. Queue waiting time (predictive model used by every scheduler)

For each resource, tasks already assigned are ordered by dispatch time. With
$\mathcal Q_j(t)$ the backlog and $\mathcal E_j(t)$ the in-service tasks, the predicted wait is

$$
WT_{ij}=\underbrace{\sum_{k\in\mathcal Q_j(t)}\frac{MI_k}{\text{MIPS}^{\text{eff}}_j}}_{\text{work ahead of }i}
\;+\;\underbrace{\max\Big(0,\ \max_{k\in\mathcal E_j(t)}\big(\text{rem}_k\big)-\frac{MI_i}{\text{MIPS}^{\text{eff}}_j}\Big)}_{\text{parallel-lane effect}}
$$

where $\text{rem}_k$ is the predicted remaining work of in-service task $k$ and
$\text{MIPS}^{\text{eff}}_j=\text{MIPS}_j/\max(1,C_j)$ is the per-core share. This is a
deterministic fluid approximation of an $M/G/C$ FIFO queue: it is *derived from the actual
queue contents*, never from a random draw. The simulator then computes the **true**
waiting time by event ordering; the difference between predicted and realised wait is a
reported diagnostic (§11).

## 6. Response and completion time, deadline violation

$$
RT_i=WT_i+NT_{ij}+ET_{ij},\qquad CT_i=A_i+RT_i
$$
$$
V_i=\mathbb 1\big[CT_i>D_i\big],\qquad \text{slack}_i(t)=D_i-t-\widehat{R}^{\min}_i(t)
$$

$\widehat{R}^{\min}_i(t)$ is the best predicted response time over feasible resources at $t$.

## 7. Processing cost

$$
\text{Cost}_{ij}=ET_{ij}\cdot CR_j \quad[\text{CU}]
$$

with $CR_j$ in CU/s (a *simulated* on-demand rate). Data-transfer charges are **not**
modelled; this is stated as a limitation rather than invented. Total cost is
$\sum_i \text{Cost}_{i,j(i)}$; average cost per task divides by the number of *completed* tasks.

## 8. Energy model

Linear host model (as in Beloglazov et al., 2012):

$$
P_j(u_j)=P^{\text{idle}}_j+\big(P^{\text{max}}_j-P^{\text{idle}}_j\big)\,u_j ,
\qquad u_j\in[0,1]
$$

$$
E_{ij}=\int_{t_{\text{start}}}^{t_{\text{end}}} P_j\big(u_j(t)\big)\,dt \quad[\text{J}]
$$

Integration is performed on the simulator's utilisation-change events (piecewise constant
$u_j$), so total energy = Σ over intervals of $P_j(u)\cdot\Delta t$. Reported in J and kWh
(1 kWh = 3.6×10⁶ J). These are **model outputs**, not measured wattage of any provider.

## 9. Utilisation and load imbalance

$$
U^{\text{cpu}}_j=\frac{\sum_{i\in\mathcal E_j} MI_i/ET_{ij}}{\text{MIPS}_j},
\qquad
U^{\text{mem}}_j=\frac{\sum_{i\in\mathcal E_j} MEM_i}{\text{MEM}_j}.
$$

CPU utilisation is work-rate based: a single task on an 8-core VM with 1/8 of its MIPS shows 12.5 %.

$$
LI=\sqrt{\frac{1}{M}\sum_{j=1}^{M}\big(U_j-\bar U\big)^2},\qquad \bar U=\frac1M\sum_j U_j
$$

computed over the resources participating in the allocation; $M$ = number of those
resources. Additionally reported: $\max_j U_j$ and the overload count
$\big|\{j: U_j>U^{\text{thr}}\}\big|$ with $U^{\text{thr}}=0.9$. Load imbalance is **not**
the only objective, and it is *not* minimised by idling resources: a resource with no work
counts as $U_j=0$ in the deviation (the definition above), which is why
$\max_j U_j$ and throughput are reported alongside.

## 10. Objective vector and scalarisation

$$
\mathbf f(x)=\big[f_{RT},\ f_{Cost},\ f_{Energy},\ f_{SLA},\ f_{LB}\big],\qquad \text{all minimised}
$$

with, over the $N$ tasks being scheduled (or over the evaluation window):

$$
f_{RT}=\frac1N\sum_i RT_i,\quad
f_{Cost}=\frac1N\sum_i \text{Cost}_i,\quad
f_{Energy}=\frac1N\sum_i E_i,\quad
f_{SLA}=\frac1N\sum_i V_i,\quad
f_{LB}=LI .
$$

Normalisation (fixed bounds, calibrated once and frozen for **all** algorithms):

$$
\hat f_k=\operatorname{clip}\!\Big(\frac{f_k-f^{\min}_k}{f^{\max}_k-f^{\min}_k},\,0,\,1\Big)
$$

### 10.1 Context vector

$$
\mathbf Z_i(t)=\big[\,u_i(t),\ p_i,\ c(t),\ \nu_i,\ \kappa_i\,\big]^{\!\top}\in[0,1]^5
$$

| Component | Definition |
| --- | --- |
| urgency $u_i(t)$ | $1-\operatorname{clip}\!\big(\text{slack}_i(t)/\big(\rho D_i+\epsilon\big),0,1\big)$ with $\rho=0.5$; $u=0$ when $D_i\le A_i$ or no deadline |
| priority $p_i$ | $P_i/2$ |
| congestion $c(t)$ | $\bar G(t)=\frac1M\sum_j G_j(t)$ (system level) |
| network sensitivity $\nu_i$ | from the task category (table in `docs/algorithm_design.md`), fixed per task |
| cost sensitivity $\kappa_i$ | from the priority/category scenario mapping, fixed per task |

$\nu_i,\kappa_i$ are **properties of the task**, drawn once from the workload and stored, so
they are identical for every algorithm.

### 10.2 Adaptive weights (softmax over log-priors plus context)

$$
z_{ik}(t)=\log\big(\lambda^{\text{base}}_k+\epsilon\big)+\boldsymbol\beta_k^{\!\top}\mathbf Z_i(t),
\qquad
\lambda_{ik}(t)=\frac{\exp\!\big((z_{ik}-\max_r z_{ir})/T\big)}{\sum_r \exp\!\big((z_{ir}-\max_r z_{ir})/T\big)}
$$

Subtracting the row maximum is the numerically stable form; $T=1$ unless a sensitivity run says otherwise.
Guarantees: $\lambda_{ik}>0$ and $\sum_k\lambda_{ik}=1$ (tested in `tests/test_adaptive_weights.py`).

### 10.3 Adaptive fitness

$$
F(x,t)=\frac1{N}\sum_{i=1}^{N}\ \sum_{k\in\{RT,Cost,Energy,SLA\}}\lambda_{ik}(t)\,\hat f_{ik}(x)
\;+\;\lambda_{i_{LB}}(t)\,\hat f_{LB}(x)\;+\;\Omega(x)
$$

* Task-level objectives are averaged with per-task weights (each task may weight the same
  schedule differently, which is the point of context adaptation).
* $f_{LB}$ is **system level**; its weight is the mean of the per-task load-balance weights
  $\lambda_{i_{LB}}$ over the batch.
* $\Omega(x)$ is the constraint penalty (below), added *outside* the normalised sum so that a
  violated solution is never preferred, even with favourable objectives.

### 10.3.1 Operator-selection reward used in the implementation

The operator scores of §11 are updated once per generation with an aggregated reward. For
every operator $o$ that produced at least one child in generation $g$:

$$
\Delta f_o \;=\; \max\Big(
\underbrace{\frac{F^{\text{inc}}_g-\min_c F(c)}{|F^{\text{inc}}_g|}}_{\text{beats incumbent}},
\;\;
\underbrace{\frac{\overline{F^{\text{parent}}_o-F^{\text{child}}_o}}{|F^{\text{inc}}_g|}}_{\text{beats its parents}},
\;\;
\underbrace{\frac{\overline{F_g}-\min_c F(c)}{|\overline{F_g}|}}_{\text{quality vs population}},
\;\;0\Big)
$$

where $F^{\text{inc}}_g$ is the best fitness before the generation, $\overline{F_g}$ the
population mean, and all three terms are clipped at zero. The reward
$\Delta f_o/(\Delta f_o+10^{-2})$ is then **centred on the generation mean** before the EMA
update, and generations in which every operator scored identically are skipped.

*Why the extra terms:* the literal rule credits only generations that strictly improve the
incumbent. At ~25 generations per scheduling window and one genuine improvement per window,
that leaves the EWMA with almost no signal (measured: all three scores decayed to $10^{-46}$
over an 80-decision episode, degenerating the selector to uniform sampling). The
parent- and quality-based terms are the standard quality-diversity credit used in adaptive
operator selection; they are documented here so the implementation is not mistaken for the
naive rule. Scores persist across the decisions of one episode (reset at episode start) and
$p_{\min}$ is enforced at every decision, so no operator is ever eliminated.

### 10.4 Constraint penalty

$$
\Omega(x)=\omega_c\!\!\sum_{j}\Big[\frac{\max(0,\ \text{cpu}(j)-\text{MIPS}_j)}{\text{MIPS}_j}\Big]^{2}
+\omega_m\!\!\sum_{j}\Big[\frac{\max(0,\ \text{mem}(j)-\text{MEM}_j)}{\text{MEM}_j}\Big]^{2}
+\omega_u\,n_{\text{unassigned}}+\omega_i\,n_{\text{invalid}}
$$

with $\omega_c=\omega_m=50$, $\omega_u=1000$, $\omega_i=500$ (configurable). Quadratic terms
make small violations cheaper than large ones; the unassigned/invalid terms dominate so an
infeasible schedule can never win. Queue-capacity violations are handled *before* the penalty
by the repair operator (they add backlog, not capacity violations).

## 11. Congestion and adaptive search

**Per-resource congestion**

$$
G_j(t)=\alpha\,U^{\text{cpu}}_j(t)+(1-\alpha)\,\min\!\Big(1,\frac{\lvert\mathcal Q_j(t)\rvert}{Q^{\text{ref}}}\Big),
\qquad \alpha=0.6,\ Q^{\text{ref}}=32
$$

**System congestion** $C(t)=\frac1M\sum_j G_j(t)$; also tracked $\max_j G_j(t)$.

**Urgency** as in §10.1. **Workload volatility**

$$
\omega(t)=\frac{1}{W-1}\sum_{w=1}^{W-1}\Big\lvert \frac{a_{w+1}}{a_w}-1\Big\rvert \ \text{clipped to }[0,1],
$$

where $a_w$ is the arrival count in window $w$ (window = 5 s, $W=20$); clipped volatility
$\tilde\omega=\min(1,\omega/2)$.

**Adaptive exploration probability**

$$
E(g,t)=\operatorname{clip}\Big(E_{\min}+a\,\sigma(g)+b\,\tilde\omega(t)+c\,C(t),\ E_{\min},\ E_{\max}\Big),
\quad \sigma(g)=\min\!\Big(1,\frac{g-g^{\text{last}}}{g^{\text{stag}}}\Big)
$$

with $E_{\min}=0.05$, $E_{\max}=0.45$, $a=0.25$, $b=0.20$, $c=0.20$; $g^{\text{last}}$ is the
last generation with strict fitness improvement.

**Operator selection** (EMA reward, softmax with floor)

$$
s_o \leftarrow (1-\eta)\,s_o+\eta\,\frac{\Delta f_o}{\Delta f_o+10^{-2}},
\qquad
p_o=\max\!\Big(p_{\min},\ \frac{\exp(s_o/\tau)}{\sum_{o'}\exp(s_{o'}/\tau)}\Big),\ \text{renormalised}
$$

$\eta=0.3$, $p_{\min}=0.10$, $\tau=1$. The floor guarantees every operator is always selectable
(no permanent elimination). Reward $\Delta f_o$ is the *relative* fitness improvement produced
by operator $o$ in that generation, so a low-fitness generation still teaches the selector.

## 12. Notation table

| Symbol | Description | Unit |
| --- | --- | --- |
| $A_i,D_i,P_i,K_i$ | arrival, deadline, priority class, category | s, s, –, – |
| $MI_i,MEM_i,S_i,O_i$ | work, memory, input, output | MI, MB, MB, MB |
| $\text{MIPS}_j$ | CPU capacity | MI/s |
| $C_j$ | core count | – |
| $BW_j,L_j$ | bandwidth, one-way latency | Mbps, s |
| $CR_j$ | cost rate | CU/s |
| $P^{\text{idle}}_j,P^{\text{max}}_j$ | power bounds | W |
| $U_j$ | CPU utilisation | – |
| $\mathcal Q_j(t)$ | backlog | tasks |
| $ET_{ij},NT_{ij},WT_{ij},RT_{ij}$ | exec, network, wait, response time | s |
| $CT_i$ | completion time | s |
| $V_i$ | deadline violation indicator | – |
| $\text{Cost}_{ij},E_{ij}$ | cost, energy | CU, J |
| $LI$ | load-imbalance index | – |
| $\lambda_{ik}$ | adaptive objective weight | – |
| $\mathbf Z_i$ | context vector | – |
| $E(g,t)$ | exploration probability | – |
| $p_o,s_o$ | operator probability / score | – |
| $\Omega$ | constraint penalty | – |
