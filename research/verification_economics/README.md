# VESC-02/03/05: verification-relative continuation quotients

Evidence: mathematical arguments under explicit hypotheses, plus one exact finite witness. No Lean kernel check, model training, or empirical scale-transfer evidence.

Companion implementation: MoralityLabAI/EvalMath, research/vesc-01-verification-economics-20261129, paper/verification_economics.md. Its acquisition oracle solves exact finite budgeted research worlds.

## 1. Budget-indexed continuation equivalence

Fix an interface of experiments, costs, terminal decisions and a bounded horizon. A history includes its feasible action menu, remaining budget, and any observable state needed to determine legality. On the finite domain of histories with the same resource state, define h ~ h' when for every admissible finite fixed action word the joint law of its observations and terminal rewards is the same at h and h'. Include the empty continuation and every terminal action; compare words only within their shared feasible contract (state-dependent illegality must itself be represented as an observable outcome, or excluded by a common-menu restriction).

For finite discrete kernels, equality for fixed words implies equality for deterministic adaptive policies by summing over their observation branches. Randomized policies are mixtures using independent randomization. Conversely fixed words are admissible policies. Under the same conditions, if h ~ h', then after a common experiment and any positive-probability observation, the successors are equivalent: append each future word to the experiment, and condition the equal joint laws on the shared observation. Zero-probability successors need no match. Thus this is a controlled predictive congruence on feasible histories (including the resource state), and the quotient realizes an exact recurrent controller under the declared interface.

Any deterministic fixed-length code that permits recovery of these laws must separate distinct equivalence classes. If there are N classes, its width is at least ceil(log2 N); the class label attains the bound at the representation level. A constructive online encoder still requires access to a sufficient initial history and a realizable successor map. This bound is not the cost of acquiring a latent class label.

Nested experiments or budgets refine the equivalence relation on a common history domain, holding old continuations and their laws fixed: every new equivalent pair is old equivalent. The class count cannot decrease. This refinement need not hold if one replaces an old experiment, changes the world distribution, or compares different history domains.

## 2. A terminally sufficient statistic can be acquisition-insufficient

Let f,z,x be independent fair bits. A cost-1 diagnostic reveals f. A observes z if f=0 and x otherwise; B observes z if f=1 and x otherwise. Each costs 2. Consider the two histories after the flag; the remaining budget is 2. The target z is fair under either history, so the complete terminal posterior is the same.

If a controller retains f, it chooses A in the first history and B in the second, attaining accuracy 1. If its code erases f and cannot reread it before selecting the probe, each possible fixed probe is informative in only half the worlds, giving at most 3/4 accuracy. Even a terminal decoder that receives f for free after probe selection cannot beat this bound. Randomization independent of f cannot help because it mixes the fixed choices. The exact acquisition regret is 1/4.

At remaining budget 0 or 1, neither follow-up probe is affordable, and the two histories have identical continuation laws. At remaining budget 2 or 3, the joint laws of (probe output,z) differ, so the histories form two continuation classes. Thus a single memory bit becomes necessary when the interface permits further evidence acquisition. This witness does not depend on a neural network, elapsed time, or asymptotic scaling.

The accompanying quotient.py computes conditional rational laws and the exact accuracy values directly, including the free terminal decoder control.

## 3. Scale-induced refinement and fidelity

For square-integrable target Y_L and q_s(H) measurable with respect to H, the squared Bayes prediction defect is E[Var(E[Y_L|H] | q_s(H))]. This is nonnegative and exactly the excess squared prediction risk due to compression. It measures target-scale information in H lost by q_s; it excludes information unavailable even with H. In particular zero predictive defect for one terminal target does not imply equality of future experimental laws. The routing witness has zero terminal predictive defect after erasing f, yet positive acquisition regret.

For cumulative target-scale interfaces, track the change in continuation class count, optimal budgeted decision utility, and cost of acquiring sufficient evidence separately. Lower bounds on bits do not give FLOP or experimental expense bounds without additional hypotheses.

## 4. Approximate finite-horizon control bound

Consider a finite fully specified history-state process with matching actions, rewards in [0,1], and horizon T. The quotient reward error is bounded uniformly by eps_r, and the total-variation distance (supremum over events) between the pushforward true successor distribution and the abstract successor distribution is bounded by eps_p for all legal history/action pairs. Include budget and time in the state; respect successor legality.

The abstract value with k steps remaining lies in [0,k]. Bellman comparison yields delta_0=0 and delta_k <= eps_r + delta_(k-1) + (k-1)*eps_p. This follows by adding/subtracting the abstract successor value under the true pushforward law and using its span bound; maximization is 1-Lipschitz in sup norm. Therefore delta_T <= T*eps_r + T*(T-1)*eps_p/2. The same induction holds for the lift of a fixed abstract Markov policy. The regret of a lifted optimal abstract policy relative to full optimal control is at most 2*delta_T, also trivially at most T. This is a finite-horizon simulation bound, not a claim of asymptotic stability or a new general RL theorem.

## 5. Open program

VESC-06/08B: [dependence-sensitive certificate memory](VESC08B.md) and the paired EvalMath exact evidence-acquisition oracle. External frozen-evaluator auditing remains a separate open gate. VESC-07: competence regions rather than a scalar task-duration estimate. VESC-08: [costed certificate resets and contraction bounds](VESC08.md), exact locally executed 1019-check receipt (`resets_receipt.json`). VESC-09: [frozen audit continuation quotients](VESC09.md), with the paired EvalMath minimax audit allocation theorem. VESC-10: [integrated research-state and frozen-audit gym](VESC10.md), with paired EvalMath exact receipt. Prospective model collection and physical target-scale experiments remain open.

Reproduce this witness from repo root:
    python research/verification_economics/quotient.py
Compare the emitted JSON with receipt.json. No claims are made about software-only singularity timelines from these finite worlds.

VESC-11: [factorial-moment audit interface and parity obstruction](VESC11.md), paired with the EvalMath risk-constrained discovery frontier.

VESC-12: [labeled subset moments and asymmetric audit compactification](VESC12.md), paired with the EvalMath hard-budget inclusion LP and replayable optimal policies.

VESC-13: [sparse audit certificates and pricing-relative compactification](VESC13.md), paired with the EvalMath exact knapsack column-generation solver.

VESC-14: [scenario-survival compactification and nonadditive utility pricing](VESC14.md), paired with the EvalMath exact branch-and-bound column generator.
