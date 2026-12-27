# What has to be represented, and where?

**CB-LOWER-01 · Definitions and proofs**

[Experiments and scope](README.md) · [Finite Lean development](Lower.lean)

## 1. Specify the claim before counting

Fix a context $s$ shared by encoder, decoder and verifier. It fixes the task
interface, a reference machine, admissible evidence sources, the test domain,
precision, loss, deadline and any common library or frozen backbone. For each
world $w$ consistent with $s$, a total reference behavior is a function
$f_w:X\to Y$ with a terminating verifier $V_w(x,y)=1$ iff $y=f_w(x)$.
The verifier may know the hidden world. Giving that access to the candidate
is a change of interface. For multiple valid outputs, specify canonical
equivalence classes or use the direct incompatibility condition below.
Count behaviors, quotienting away duplicate descriptions.

Fix a common pseudometric $d$ on targets and permissible predictions $H$,
and tolerance $\epsilon\ge0$. Examples include the worst per-query distance,
a mean under one fixed query law and distance between whole response traces
on a fixed set of interactive tests. For history-dependent machines the
input includes the history or a reset and the complete experiment.
All choices precede comparisons. Changing the law or allowed centers can
change the bound.

A universal scheme here means **for every** $f\in F_s$ there is a message
$m=E_s(f)$ such that the **same** decoder produces a behavior
$h=D_s(m)$ satisfying $d(f,h)\le\epsilon$. Existence suffices. Neither
learning that message nor efficiently finding the best one is assumed.
If a task ID, a prompt, a router or adaptation history identifies the target,
fix it when defining the conditional family or charge its distinguishable
values. A different free decoder per target would make the claim empty.

### The execution ledger

Record one row per complete workload and system boundary, including providers
when their state is in scope. Use bounded alphabets, explicit framing and a
declared reset policy. The following are different quantities.

| Quantity | Meaning and accounting rule |
|---|---|
| $B_m,B_c,B_e$ | Persistent model bits, executable bits and external state. Include base, adapter bank, quantizers, selector, prompts, indexes, tools, teacher backing data, caches that survive reset and metadata in the appropriate category. Charge unique artifacts once. |
| $R$ | Resident capacity, the peak allocated bits across the included tiers, including physical copies, caches and workspaces. Report the tier split if offloading. Persistent cold storage stays in the first row even when absent from RAM. |
| $A$ | Peak simultaneous capacity inside the declared execution boundary, including live context, active model/code, router, buffers and scratch. State which accesses require a transfer. Enabled weight capacity, weights actually touched, and target-dependent information in that capacity can differ. |
| $J,V_{\rm sw},\beta$ | Loads and switches, adapter traffic including control and payload, and bandwidth in bits per time unit over a declared window. Record cold loads, peak and average rates, stalls and caching policy. |
| $N_{\rm teacher},N_{\rm tool},V_{\rm io}$ | Calls by type, request/response bits and other incoming evidence, including failed requests and fallbacks. State whether provider work is measured, priced as a service or unknown. |
| $W_{\rm build},W_{\rm train},W_{\rm infer},W_{\rm verify}$ | Preparation, fitting/adaptation, online work and independent validation in declared units. Include failed attempts if part of deployment. Report the horizon and how often a fixed cost is paid. |

A fixed artifact can cost money and memory while conveying zero information
about which target was selected **given** $s$. For $H_0$ identical deployments
sharing one build, the per-deployment work charge is
$(W_{\rm build}+W_{\rm train})/H_0+W_{\rm infer}+W_{\rm verify}$
if checks repeat. Peak capacity does not divide by $H_0$. Cost is a vector
unless tariffs explicitly convert units. Unknown provider cost is unknown.
The finite machine in the [report](README.md) has declared tariffs and no
unpriced adaptive service inside its boundary.

## 2. Packing, covering and the code length

Let $P_{>2\epsilon}$ be the largest size of a strict packing in $F_s$.
Let $N_\epsilon(F_s;H)$ be the smallest number of closed $\epsilon$-balls
centered in $H$ whose union covers $F_s$. A finite scheme with at most $K$
distinguishable messages satisfies

$$
M\ \le\ P_{>2\epsilon}\ \le\ N_\epsilon(F_s;H)\ \le\ K\ \le\ 2^b
$$

for any such $M$-point packing and any valid $b$-bit encoding of the messages.

**Proof.** If a center $h$ served two packed points $f,g$, then
$d(f,g)\le d(f,h)+d(g,h)\le2\epsilon$, a contradiction. Choose one
serving center per packed point. The choices are injective. The decoder's
range is itself a cover, and a fixed $b$-bit field has $2^b$ values. Thus
$b\ge\lceil\log_2 M\rceil$ for $M\ge1$. More generally, any acceptance
relation for which no prediction serves two packed targets gives the same
injection. If $F_s\subseteq H$, a maximal-by-inclusion strict
$\epsilon$-packing covers at radius $\epsilon$ by maximality. This also gives
$N_\epsilon\le P_{>\epsilon}$ for finite families. ∎

Equality at $2\epsilon$ can fail to separate. On three binary probes,
000 and 110 are both one mistake from 100. A covering index of
$\lceil\log_2 N_\epsilon\rceil$ bits suffices if its entire codebook is
already shared and lookup is unconstrained. Installing that book still
belongs in the cost ledger.

A fixed-width register or a prefix-free code of maximum length $b$ has at
most $2^b$ possibilities (pad prefix-free words). Arbitrary strings of
length at most $b$ have $2^{b+1}-1$ possibilities if length travels free.
Count headers, layout choices, timing and termination when observable.
Expected length, an unbounded real weight or a mean over targets needs
different assumptions. For side information $S$, apply the result inside
each fiber $S=s$. A uniform bound must cover the largest conditional packing.
If at most $K_s$ auxiliary values vary, multiplying by $K_s$ is a valid
looser total alphabet bound.

### Distribution and refusal

For a fixed law $\mu$ and per-answer pseudometric $\rho$,
$d_\mu(f,g)=\mathbb E_\mu\rho(f(x),g(x))$ inherits the triangle inequality
by integration. Zero-mass differences disappear. For finite rational masses,
clear denominators and use integer weights, including zero. A decoder that
randomizes with the same conditional output law for a given message still
obeys the two-leg inequality in **expected** loss by integrating against
that same law. This says nothing by itself about a success rate averaged
over targets, a random target-dependent encoder with a different criterion,
or a selected benchmark sample.

For answerable points let $h$ additionally output a discretionary skip.
Write $E_f(h)$ for the unconditional mass of wrong answers and $A(h)$ for
the skipped mass. For Hamming loss,

$$
d_\mu(f,g)\le E_f(h)+E_g(h)+A(h).
$$

On a disagreement, either $h$ skipped once or at least one answer is wrong.
Thus $E\le e$ and $A\le a$ require separation **strictly above** $2e+a$.
For conditional error at most $r$ on answered points and coverage at least
$1-a>0$, the corresponding threshold can be sharpened to
$\max_{0\le u\le a}[2r(1-u)+u]=2r+a\max(0,1-2r)$.
Without coverage, skipping everything can evade an error-only score.
A *required* refusal on conflicting evidence is a correct target label.
Conflating it with an optional skip would reward missing evidence.

## 3. Storage, communication and instantaneous capacity

Suppose a deterministic receiver can simulate the **whole packed test**
from an initial state of at most $A_0$ target-dependent bits and an incoming
transcript with at most $2^Q$ possibilities. Hold all other context fixed.
Equal pairs yield equal behaviors, so the same injection gives

$$
\lceil\log_2 M\rceil\le A_0+Q.
$$

At a cut before a deadline with $t$ transfer slots of $\beta$ bits and $q$
other incoming bits, $A_{\rm peak}\ge A_0^{\rm needed}\ge
\max(0,\lceil\log_2 M\rceil-\beta t-q)$, where the middle quantity is
the least sufficient initial capacity under those access restrictions.
The same proof at a later cut uses a packing of *remaining* behaviors,
conditioning on any public prefix. This is a necessary constraint, not a
claim that sufficient storage guarantees a fast schedule.

For example, before an exact all-ward test with 256 possible charter tables,
three free-to-vary incoming binary slots and no other evidence leave at least
five bits to distinguish in the initial state (`eight_wards` in Lean).
This bound is tight in the abstract replay model. Keep five bits and receive
the remaining three in fixed order. It does not charge the extra space
needed by a particular implementation to buffer those arrivals.

Use distinct transcripts, not raw call counts. An unbounded answer could
supply the entire target. For an adaptive oracle, fix a common evaluation
schedule and include every informative branch, payload and stopping event
needed for replay. A one-bit reply **per query** can realize all $2^n$
lookup tables. It does not bound the set of response functions by two.
For an all-query test the $n$ returned bits can carry all $n$ target bits.
Separately the whole closed system must distinguish $M$ worlds in its
initial persistent state if no new world information enters. Reading a bank
twice consumes bandwidth twice without creating twice the stored information.
Do not add bank bits and a deterministic transcript of that same bank to
claim a stronger storage requirement.

**Computation needs its own model.** All $2^n$ label tables require $n$
bits at zero error, yet one indexed probe answers a query in a random-access
cell-probe model with a supplied address. Conversely a singleton parity
task needs zero selector bits, yet any deterministic exact algorithm with
only one-bit probes to its fresh input must read all $n$ positions in the
worst case. Flip an unread bit on a terminating path and the path stays
unchanged while the answer changes. The parity rule is fixed for every
length with a supplied end marker. A fixed program or a task-index bound
does not settle inference work. Time bounds require access, fan-in,
parallelism, preprocessing or bandwidth assumptions.

## 4. Local Lipschitz cells for a looped specialist system

Let targets be at least $\delta$ apart, $0\le\epsilon<\delta/2$ and
$\eta=\delta-2\epsilon>0$. For one fixed route, suppose the *whole behavior*
decoder is $L$-Lipschitz from a subset of a $d$-dimensional Hilbert ball of
radius $R$ to the chosen behavior metric. Select a representing latent per
packed target. The two approximation errors leave output separation at
least $\eta$, so distinct latents are at least $\eta/L$ apart for $L>0$.
Open balls of radius $\eta/(2L)$ around them are disjoint and contained in
the ball of radius $R+\eta/(2L)$. Euclidean $d$-volume scales as the $d$th
power of radius by a change of variables. Dividing volumes gives

$$
M\le\left(1+\frac{2RL}{\eta}\right)^d,\qquad
d\ge\left\lceil\frac{\log M}{\log(1+2RL/\eta)}\right\rceil
\quad(RL>0,\ M\ge1).
$$

A singleton domain, $d=0$, $R=0$ or $L=0$ allows at most one packed
target. No dimension inequality of this form follows for an arbitrary
infinite-dimensional Hilbert ball. A finite-dimensional subspace, a known
covering estimate, or an approximation with the omitted tail charged to
the error is needed.

### Routing and recurrence

A hard switch can be discontinuous. Partition chosen witnesses by route
$i$ rather than imposing global continuity. Overlap only loosens the sum.
If branch $i$ has at most $2^{b_i}$ latent codes, then

$$
M\le\sum_{i\ \mathrm{reachable}}
\min\left(2^{b_i},\
\left\lfloor(1+2R_iL_i/\eta)^{d_i}\right\rfloor\right).
$$

Omit the code cap for an unquantized branch. If there are at most $K$
routes with common upper bounds $R,L,d$, replace $\log M$ in the dimension
bound by $\max(0,\log(M/K))$. Conversely with capacity $C$ per branch,
at least $\lceil M/C\rceil$ branches are needed. Selecting among that many
target-dependent branches requires the corresponding distinctions in state
or traffic. A route computed from already charged state is not a second
independent source of bits. A store of mutually derived specialists may
compress. Sum actual encoded bank and router costs, without assuming that
the number of routes equals the number of independent stored modules.

For input-dependent routing the index must fix a **complete routing policy
on the tested inputs**, or a transcript partition on which the claimed
behavior-level constant holds. Counting only the number of named experts
can be wrong. For $T$ visits with common forcing and readout constant $L_o$,
repeated substitution gives $L_i\le L_o\prod_{t=0}^{T-1}L_{it}$.
A route with $2R_iL_o\prod_t L_{it}<\eta$ holds at most one packed target.
The constants must bound the full state, including residual paths, KV,
skip connections and any selector visible to the readout.

If fresh evidence differs, let $D_t$ denote state distance and suppose
$D_{t+1}\le L_tD_t+K_t\Delta_t$, where $\Delta_t$ bounds the difference
between the two injections. Induction yields

$$
D_T\le D_0\prod_{j<T} L_j+
 \sum_{t<T}K_t\Delta_t\prod_{t<j<T}L_j.
$$

Multiply by $L_o$ to bound output distance in the absence of a separate
readout input. A direct evidence path adds its own term. Alternatively
condition on identical injection records and count those records in the
cut. Sustained contraction can erase a distinction, preserve a wrong answer,
or coexist with successful refresh. It does not certify reasoning.

**Finite version.** If each branch supplies a latent net of radius $r_i$
and $L_i r_i\le u$, decode those net points. They cover at radius
$\epsilon+u$ by triangle inequality. For separation strictly above
$2(\epsilon+u)$, the number of packed targets cannot exceed the sum of
net sizes. This is the finite theorem `local_lipschitz` in Lean. The volume
proof above works directly with separated latent witnesses, so it needs
no precomputed net.

## 5. A communication graph for shared semantics

Let a directed graph have specialist vertices $v$ and fixed-width edge
records. Vertex $v$ handles coordinates $I_v$ of a global semantic assignment
$g$ and emits a local section $y_v$. A coordinate can itself be a complete
response function. Specify a truth budget
$d_v(y_v,g|_{I_v})\le e_v$ and, for each required overlap $J=I_u\cap I_v$,
a separate contract $d_J(y_u|_J,y_v|_J)\le\tau_{uv}$. Use the same units
and nonexpansive restrictions when composing budgets. One can require several
metrics simultaneously by intersecting acceptance sets. This does not
postulate arithmetic or spatial properties of the hardware.

**Directed cut theorem.** Fix receiver set $S$, public context and schedule.
Let $a_S$ bound private initial distinctions in $S$ in bits. Let $q_e$ bound
the total framed traffic into $S$ on edge $e$ over the test. For any $M_S$
worlds whose allowed receiver outputs are pairwise disjoint,

$$
a_S+\sum_{e\in\mathrm{in}(S)}q_e\ \ge\ \lceil\log_2 M_S\rceil .
$$

Indeed the initial state and ordered incoming records reproduce every
internal and outgoing step by induction in time. The same receiver view
cannot satisfy two disjoint output contracts. The proof works with feedback
if order, synchronization and silence are public or charged. More tightly,
the possible views cover the worlds by their sets of compatible outputs,
so one may use the minimum cover in place of the packing. A sufficient
separation test uses a truth coordinate farther apart than twice its
allowed error. If an archive is exact and a path of overlap budgets reaches
the receiver on that coordinate, the sum of those budgets is another
valid radius. Use the smaller available radius. Distinct cut inequalities
are simultaneous constraints. Adding them can double-count shared edges.
In a chain with disjoint links they can be summed for a total link charge.

**Local-to-global test.** For concrete values, exact agreement on every
overlap of a cover gives a global assignment. Choose any owner of each
coordinate. Agreement makes the choice immaterial. Agreement only along
edges suffices if the owners of each coordinate are connected by checked
overlaps. For approximate values, anchor at one owner per coordinate.
Distance to another owner is bounded by the sum of slacks on a path
containing that coordinate throughout. This controls coordinate drift,
not joint feasibility of arbitrary local constraints. Identically wrong
agents can agree perfectly. Even when *sets* of local solutions have equal
projections on every overlap, $a=b$, $b=c$, $c\ne a$ on three Boolean
pairs admit no global choice. The [relay experiment](README.md#interface-cost)
tests both consistency and truth.

## 6. Numerical qualification is a different question

For exact and computed trajectories in a common norm, assume each exact
step is $L_t$-Lipschitz on the relevant region and the implementation has
a validated local error at most $\delta_t$ at the computed input. Inserting
the exact step at the computed input and applying the triangle inequality
gives $e_{t+1}\le L_te_t+\delta_t$. The forced recurrence in §4 applies.
Include coefficient quantization, accumulation, overflow, input and
training error if present. A scalar decoder with gain $K$ and additional
readout uncertainty $r$ preserves the sign wherever
$|\widehat{s}|>K e_T+r$. Equality or a smaller margin means unresolved
by this certificate. For an argmax with per-logit bound $u$, a gap above
$2u$ suffices. Certified agreement with an exact computation says nothing
about whether that computation answers correctly.

## 7. Scope of the deductions

An arbitrarily padded constant network can have one behavior. A one-bit
active lookup can depend on an arbitrarily large bank. For any observed
set with an unseen point, two total Boolean functions can agree on every
observed input and differ there. With $k$ unconstrained unseen inputs there
are $2^k$ extensions. None of these examples needs a neural scaling claim.

A hypothetical size floor for a self-contained generalist would constrain
only systems satisfying its hypotheses. It would give no matching floor
for a specialist inside a frozen context model. The examples do not show
that a 35K- or 5M-parameter learner acquires any particular skill or that a
1B floor exists. A parameter conversion would at least require a bound on
distinguishable information per parameter and all other channels. No family,
resolution, route regularity, margin or side-information budget for general
intelligence or a specific checkpoint is supplied here. No conclusion
about openness, model generations or wholesale frontier replication follows.
