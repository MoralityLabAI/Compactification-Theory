# Worked solutions

[Exercises and conventions](README.md) · [Exact receipt](receipt.json)

## A1. Waiting for a distinction

The traces through visit two are $000$ for $p,r$, $001$ for $q$, $011$ for $s$ and $111$ for $t$. In particular, $p$ and $q$ agree at the first two observations.

| Horizon | Classes, with a space between classes | Bits to name a global class | Extra bits given the current readout |
|---:|---|---:|---:|
| 0 | pqrs t | 1 | 0 |
| 1 | pqr s t | 2 | 1 |
| 2 | pr q s t | 2 | 2 |
| 3 | pr q s t | 2 | 2 |

At horizon one the class containing $p,q$ has successors $r,s$ in different classes. Thus a transition on that fixed partition would have to send one class to two places. At horizon two the only nonsingleton class is $\{p,r\}$, and both members advance to $r$. This proves closure. The global bit count had already stopped growing one step earlier.

More generally, agreement through $H+1$ means agreement on the present readout and agreement through $H$ for each corresponding successor. Equality of consecutive partitions therefore suffices for closure under every declared action. Induction extends the result to arbitrary finite words in this system. This is the distinction in [BPD v2](https://github.com/MoralityLabAI/BPD/blob/f0b81303995b429b9d60b3f73bf88cec59145df2/v2/README.md) and [AC-05](https://github.com/MoralityLabAI/Compactification-Theory/blob/a9c6711e7ec8cd598088d1a28900dd745bb102c0/research/authority_compactification_05/README.md).

## A2. The exact cost of an audit

Write $D_y=\{C_H(x)\mid Y(x)=y\}$, where $y$ runs over possible observations. Then

$$
b^*(Y,H)=\left\lceil\log_2\max_y |D_y|\right\rceil.
$$

Fix $y$. If two distinct targets share a report, the auditor sees the same input and must fail on at least one. Hence $2^b\ge |D_y|$. To attain the bound, the recorder can name the target's index within $D_y$ using a common ordering. Since the auditor already knows $y$, the same indices can serve every other observation. This proves the claim for a trusted recorder with access to the full state, free computation and a fixed report length.

With $H=2$ and $j=0$, the readout zero leaves three possibilities. With $j=1$, the sole ambiguous prefix is $00$, which leaves two. The required width drops from two bits to one. Waiting until $j=2$ costs zero extra bits and leaves no advance warning. If the recorder itself sees only the public prefix, extra storage cannot recover distinctions missing from its input.

The count concerns the observer's predictive task. A sample of reachable states supplies a lower bound on the number of distinct continuations whenever the measured differences are exact and reproducible. An upper bound needs coverage of all permitted states and continuations or a proof of closure. For continuous measurements, a chosen tolerance can fail transitivity. Explicit bins or an error criterion are needed before counting classes.

## A3. The best score at each width

For each observation $y$, sort the **joint** masses $\Pr(Y=y,C_H=c)$ as $p_{y,1}\ge p_{y,2}\ge\cdots$, padding with zeros. The optimal probability of a wholly correct response is

$$
P^*(b)=\sum_y\sum_{i=1}^{2^b}p_{y,i}.
$$

For any fixed $y$ the auditor can produce at most $2^b$ distinct answers. Taking the most probable ones attains the upper bound, since other inputs may use any report. Independent randomization gives mixtures of deterministic rules and cannot improve the optimum.

At $y=0$, the three masses are $2/5,1/5,1/5$. The other observation has just $1/5$. This gives $3/5$ at zero extra bits, $4/5$ at one and $1$ at two. A single accuracy figure would obscure which future distinctions were lost.

## A4. When a later visit rereads the input

On ordinary runs $X=Z$, so the rules $g(X,Z)=Z$ and $h(X,Z)=X$ induce the same joint law even if the auditor observes every variable. Under equal prior odds an observer choosing between them stays at chance for any number of independent ordinary runs. On either crossed case $(0,1)$ or $(1,0)$ their predictions disagree. Such comparisons establish causal dependence in the toy setting because the experiment holds the other input fixed.

For a future benign BPD study, use a task with a known delayed answer and a controlled source of information. Track whether the next visit can reread that source. Compare authorized matched changes to the recurrent state with the same source present, then check the effect of withdrawing that source under a separately validated task condition. Record changes to the complete readout, including the cache and visit index in the state definition. Match actual displacement and state radius. Count recovered answers separately from newly corrupted ones.

Two controls come from existing BPD work. In the original RTX 5080 [Dory pilot](https://github.com/MoralityLabAI/BPD/blob/6dac74ceeca0a94ff4a9d472657e4c3c0aecb5ae/research/bpd_foundations/rlt_gpu04/results/DORY_RTX5080_20261210/RESULTS.md), the adaptive allocation and its same-target shuffle each scored 142 of 1,536 cases. Keep that shuffle and include a separately fitted wrong-clock control as in [SUB-06](https://github.com/MoralityLabAI/BPD/blob/2a8e0f59d96a3455617b9cc58ef1411248b4b205/mechinterp/bpd/experiments/sub06/RESULTS_20261118.md). Count independent model roots for uncertainty. A new empirical study would need its own prespecified effect size and sham calibration. [Chandradevan and Ghosh](https://arxiv.org/abs/2612.17704v1) also examine prefix rereading on two-hop factual questions.

A positive causal result would show that an earlier state affects a later answer. Ordinary working memory predicts this finding. A claim of deliberate concealment needs independent evidence of strategic use, such as a reproducible change attributable to awareness of monitoring while task requirements and incentives for ordinary computation stay fixed. The exercises make no inference about intent or any laboratory's internal operations.

## B1. What the joint task costs

Condition on the public readouts and all other free information. Let $D$ denote the set of possible **ordered** tuples of futures. Apply A2 once to this vector. Its exact fixed-width cost is $\lceil\log_2 |D|\rceil$.

| Assignments for four workers | Possible tuples | Required bits |
|---|---:|---:|
| Everyone receives the same label | 3 | 2 |
| The pairwise example below | 9 | 4 |
| Every assignment is possible | 81 | 7 |

In general the full product needs $\lceil n\log_2 m\rceil$ bits. Full support suffices for zero error. To turn this count into an average success probability we need a distribution. Under uniform sampling on $D$, a $b$-bit summary can be exactly right on at most $\min(1,2^b/|D|)$ of cases, and A3 attains that value. Six bits yield $64/81$, about 79.01%, on the full four-worker test.

The same lower bound applies to the total task-dependent state of a solver if it must later reproduce the tuple with no other access to assignment information. If a task can consult a changing external store, that store belongs in the accounting. Frozen weights shared across contexts contribute once to physical memory. The logical bound alone says nothing about their byte size.

## B2. Why checking every pair can miss a dependence

Take independent uniform task labels $U,V$ modulo three. Give the test panel the four labels

$$
(U,\ V,\ U+V,\ U+2V)\pmod 3.
$$

Any two corresponding coefficient rows are linearly independent over the field of three elements. Each ordered pair of labels therefore has probability $1/9$ under every two-coordinate projection. The first two coordinates determine the tuple, leaving exactly nine possibilities. Conversely, a single uniform pair already requires at least nine support points.

With equal prior odds, a fixed pair gives the auditor success probability $1/2$. For a full row, choose the nine-row panel on its support and the full panel elsewhere. This rule always chooses the panel with greater likelihood. It gets all nine-row trials right and succeeds on $72/81$ of full-panel trials. Overall success is $(1+72/81)/2=17/18$. If the auditor receives several overlapping pairs from the same trial, those records may already reveal the full row.

The panels differ by three bits of joint audit cost. To test independent service, assign fresh labels from the full product outside the system and score the entire ordered tuple on the same trial. This measures service on that task. The experiment cannot identify how many physical model copies supplied it.

## B3. An interval for elapsed time

For worker $i$, let $[\ell_i,u_i]$ be the range of first ready ticks, $d_i$ the retirement tick and $m_i$ the private memory charge. At cap $s$ define

$$
N_{\rm possible}(t,s)=\sum_i \mathbf{1}\{m_i\le s,\ \ell_i\le t<d_i\},
\qquad
N_{\rm guaranteed}(t,s)=\sum_i \mathbf{1}\{m_i\le s,\ u_i\le t<d_i\}.
$$

Every compatible active count lies between these two functions. Choosing all starts at their earliest endpoints realizes the upper count at every tick. All latest starts realize the lower one, since retirement times are fixed. Thus the first tick with count at least four in each curve gives a sharp endpoint for the first time four workers overlap. Use infinity for an empty set of ticks. Correlated timestamp constraints can rule out an endpoint schedule, in which case these bounds can be loose.

| Cap per worker | First possible | First guaranteed | First overlap over the 108 schedules |
|---:|---:|---:|---|
| 2 | Never | Never | All 108 miss |
| 3 | 8 | Never | 36 at tick 8, 72 miss |
| 4 | 6 | 8 | 36 each at ticks 6, 7 and 8 |

At cap three, D costs too much. E must be ready at tick eight to meet A before A retires. If E starts at nine, four eligible workers have started by then but only three are live. At tick eight a cap of three is possible and four is the smallest guarantee. The counts describe compatible logs. Probabilities would require a model for the timing uncertainty.

## B4. What can be inferred from the clocks?

Require a report at the decision instant, with the same future targets as in A and all four labels free to vary. At private cap four, seven report bits first guarantee exact coverage at tick eight. With six bits, no tick can guarantee it. This is a limit on the audit. A monitor that runs short of space still has to allow for the workers being active.

Elapsed time is unidentifiable from the state table alone. Multiplying every duration by an arbitrary positive constant preserves every transition and answer. A shared implementation and several replicas can also give identical responses with different memory bills. An estimate for an actual service would need independent timestamps and memory records tied to simultaneous task success, with shared weights and external state accounted for. A task-duration benchmark based on human completion time uses a different clock, as [METR explains](https://metr.org/time-horizons/).

**Open question for a measured study.** On a benign continuation task with the input source controlled, does reducing private state increase the delay until four contexts can meet a fixed joint accuracy target? Compare against an identical-history panel at the same deadline. Publish the smallest cap demonstrated among tested configurations, with any censored times and failures retained. A global minimum would require an independent lower bound.
