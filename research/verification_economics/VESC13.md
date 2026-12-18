# VESC-13: sparse audit certificates and pricing-relative compactification

Companion implementation: [EvalMath PR #127](https://github.com/MoralityLabAI/EvalMath/pull/127), paper/vesc_column_generation.md. Evidence: exact finite LP identities and certificate bounds, under the stated assumptions; companion rational-arithmetic experiments. No Lean or trained-model claim.

## Fixed interface and sparse optimum

Let D be the nonempty subsets of n submitted items affordable under a hard pathwise audit budget. For each A in D let v_A be its binary incidence vector. Coverage feasibility is an interface over C=conv{v_A:A in D}: a requested t is feasible iff C contains a vector with every coordinate >=t. The optimal t* is the maximin of the coordinates of this vector.

If all singletons are affordable, the fractional covering LP minimizes sum_A x_A subject to sum_A x_A v_A >= 1 and x>=0. Its dual maximizes sum_i y_i subject to y>=0 and v_A dot y<=1 for every A in D. Their common optimum z is positive and t*=1/z, by normalization of the cover and the dual, or by finite minimax. An optimal basic feasible cover uses at most n positive subset weights: introduce n surplus variables and choose an optimal basic feasible solution of the n equality constraints. Normalization therefore yields an optimal distribution supported on at most n audit subsets. This is an existence bound, not a bound on columns explored by an algorithm. An unaffordable item forces t*=0 whenever D is nonempty; any single affordable subset then attains the zero minimum coverage. An empty D has no nonempty audit design.

## Bit complexity

The cover's basic matrix is n by n with entries 0, 1 or -1, and right-hand side all ones. The determinant is a nonzero integer. Hadamard's bound bounds the absolute determinant and every Cramer numerator by n^(n/2). Choosing the denominator positive and normalizing the nonnegative cover weights cancels the common determinant; the normalized probabilities have a shared denominator no greater than n*n^(n/2). Thus a certificate distribution has at most n subset masks of n bits each and rational weights with O(n log(n+1)) bits per weight, or O(n^2 log(n+1)) bits in total under this simple encoding. A dual packing vertex has the same determinant argument using active incidence and nonnegativity constraints. Its normalized weights admit the same asymptotic bound. This is an upper bound for encoding some optimal certificates; it is neither a minimal representation theorem nor a bound on the cost of finding them.

## Certified truncation and online refinement

Let D_R include all singletons but only a restricted set of affordable subsets. Solve the restricted packing/covering pair exactly, obtaining common optimum z_R, packing y_R and cover x_R. Let s=max_{A in D} v_A dot y_R, computed by exact additive knapsack pricing. The normalized restricted cover attains minimum inclusion at least 1/z_R. The normalized packing gives an adversarial distribution over items with maximum affordable subset weight s/z_R. Consequently

    1/z_R <= t* <= min(1,s/z_R).

The interval is valid even before all relevant columns have been generated. Its width is bounded by (s-1)/z_R because s>=1 by complementary slackness for the nonzero optimum. If s<=1, equality holds and the certificate is globally valid. If s>1, the maximizing affordable subset is a separating witness outside D_R. Adding it gives a nested sequence of restricted coverage polytopes and nondecreasing lower bounds. An adaptive implementation can retain the smallest upper bound seen across iterations; the raw per-iteration upper bounds need not be monotone.

The discovery-side interpretation is precise: a compressed certificate may preserve the optimal coverage decision even when it discards most feasible actions, provided the pricing oracle certifies that no omitted action violates the dual. This preservation is relative to the coverage objective and the cost interface. Changing the budget, costs, or utility objective can invalidate that certificate.

## Nonadditive utility obstruction

VESC-12's valid-release utility for a fixed submitted pool is u_A=E[K 1(all audited labels in A valid)]. Its utility-constrained LP has pricing max_{A in D}(u_A + sum_{i in A} lambda_i), for nonnegative coverage dual multipliers lambda. The utility is nonincreasing under inclusion but generally nonadditive. For three independent fair validity bits, u_A equals 1, 5/8, 3/8 at sizes one, two, three; the increments differ. An ordinary additive knapsack certificate therefore cannot certify the full utility frontier.

For partial set P and remaining undecided items R, every affordable extension A=P union T has u_A<=u_P. Hence its reduced-price objective is bounded above by u_P+sum_{i in P} lambda_i plus the additive knapsack optimum over R at residual budget. This is a valid branch-and-bound upper bound, although it may be loose. The branch-and-bound implementation and empirical scalability of full utility pricing are open. The labeled intersection moments from VESC-12 supply u_A where those moments have actually been acquired; neither their storage nor their acquisition is free.

## Executed companion results

The paired EvalMath reference solver passed 857 exact checks and three targeted tests. Its largest completed synthetic case has 24 items, budget 61, 8,388,607 affordable nonempty subsets, 66 retained columns, support 24, and exact optimum 61/123. The smaller census compares with full subset enumeration using the same exact LP solver; independent knapsack enumeration checks the pricing step. These results establish reduced representation size in the declared synthetic instances. Full repository CI, Lean formalization, general utility pricing and learned research control remain outstanding.
