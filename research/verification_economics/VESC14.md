# VESC-14: scenario-survival compactification of nonadditive pricing

Companion: EvalMath PR #127, paper/vesc_nonadditive_utility.md. Evidence: exact finite structural results and companion executed synthetic experiments. The scenario-state dynamic programming algorithm below is a derived recurrence, not an executed comparison.

## Utility and certified pricing

For a fixed submitted pool S with n claims and a joint law of binary validity labels Z, write the possible valid sets as V_j with probabilities p_j>0, j=1,...,r. The valid-release utility of a nonempty audit subset A is

    u(A) = sum_{j: A subset V_j} p_j |V_j|.

The coverage-constrained distribution master has dual price max_A [u(A)+sum_{i in A} lambda_i] over nonempty affordable subsets, with lambda_i>=0. Utility is nonincreasing in A. For partial subset P, suffix items R and residual budget b, all completions have price at most

    u(P)+sum_{i in P} lambda_i+knapsack(R,b,lambda).

The bound is independent of the correlations of Z. Those correlations are included exactly in u(P). Branch-and-bound uses the bound to discard only subtrees whose optimum cannot beat an already feasible incumbent.

If a restricted master yields objective V_R=eta-t sum lambda and exact pricing maximum q>=eta, then V_R<=V*<=V_R+q-eta: increase the dual eta to q, leaving all multipliers unchanged. Equality certifies the full optimum. This is an objective-relative compactification of the action space by a restricted set of columns and a certificate of omitted-action irrelevance.

## Scenario-survival quotient

Define L(P)={j:P subset V_j}. For a remaining item i, let G_i={j:i in V_j}. Inclusion updates L to L intersection G_i; exclusion leaves L unchanged. On a fixed processing order, two partial audit histories with the same cursor, residual budget, surviving scenario set, and nonempty flag admit the same feasible continuations and terminal utility for each continuation. Their accumulated multiplier sums can differ; store only the best accumulated multiplier sum when solving the maximum-price problem. This dominance is exact because all future objective increments coincide. The equivalence concerns this pricing interface, not the original joint research process or arbitrary future observations.

A forward DP starts with the full scenario set, full budget, empty flag, and multiplier sum zero. At each item, skip or include subject to budget; update the surviving set by intersection, set the nonempty flag, and add that item's multiplier. For each equal state retain the maximal sum and a witness pointer. At the end, maximize that sum plus sum_{j in L} p_j |V_j| over nonempty states. This computes exactly the same optimum as exhaustive subset search.

At most 2(n+1)(B'+1)2^r states arise, where B'=min(B,sum costs). Each has at most two transitions, giving O(n B' 2^r) arithmetic/state transitions, excluding rational arithmetic and bitmask cost; memory can be reduced to O(B' 2^r) states for values only using rolling layers. Witness reconstruction needs additional storage or recomputation. Reachability can dramatically reduce the state count, but this is an upper bound, not an observed runtime. A dense prior with r exponential in n makes this bound unattractive; the branch-and-bound method is a useful alternative. Multiple identical validity configurations can be merged exactly before the recurrence.

This shows why the size of the scenario support may be a more useful parameter than item count alone for some audit problems. It is an explicit finite representation assumption. Acquiring or estimating such a prior is outside the pricing theorem.

## Companion evidence

The EvalMath implementation ran 148 exact assertion groups and four targeted tests, plus 48 independent numerical HiGHS comparisons. The largest completed synthetic pool has 20 items, 12 weighted scenario draws, coverage 1/3, budget 32, 524287 feasible nonempty subsets, and 101 retained columns. The exact utility optimum is 20965/3783; a feasible partition seed has utility 665/156. Branch-and-bound visited 42236 nodes over 80 pricing calls. These counts omit DP transitions and simplex work and are not elapsed-time measurements.

Open gates: implement and benchmark the scenario-survival DP; use dense and sparse priors and adversarial cost families; expose an early-stop gap; integrate pricing into acquisition and publication-set selection. Hosted CI and Lean formalization remain open.
