# VESC-12: labeled subset moments and asymmetric audit compactification

Companion: EvalMath PR #127, paper/vesc_asymmetric_verification.md. Evidence: elementary finite identities and exact census; no neural or Lean claim.

## Sufficient coordinates

Let Z_i be binary validity labels. For every labeled subset A define mu_A=P(all labels in A valid), with mu_empty=1. Fix a frozen submitted set S and nonempty audited subset A contained in S. If the whole pool is released precisely when every audited label passes, expected valid releases and bad-release probability are

    U(S,A) = sum_{i in S} mu_{A union {i}},
    R(S,A) = mu_A - mu_S.

Both identities follow by linearity and containment of the all-valid event in the pass event. For a randomized audit distribution independent of the hidden labels conditional on the frozen history and S, average the displayed expressions over the audit distribution. Hence the required coordinates for a fixed collection of terminal actions lie among the relevant labeled intersection moments. Costs and coverage constraints must also be retained. These coordinates are sufficient, without a claim of minimality for every restricted action menu.

When pass probabilities are available for all labeled subsets, they determine the complete joint validity law via Boolean-lattice inversion:
    P(valid set exactly T) = sum_{A superset T} (-1)^{|A minus T|} mu_A.
Proof: substitute mu_A=sum_{V superset A} P(valid set=V); the alternating sum over T subset A subset V vanishes unless V=T. Thus allowing all labeled subset audits is a stronger interface than the exchangeable fixed-pool audit in VESC-11. A count distribution alone is sufficient for exchangeable sampling but may lose information used by asymmetric policies. Further acquisition requires its own continuation laws.

## Fixed-pool obstruction with heterogeneous costs

Two equally probable histories each have exactly one valid claim among items 0 and 1. In the first, item 0 is certainly valid; in the second, item 1 is certainly valid. The law of the total valid count is identical (K=1). Freeze both claims as the submitted pool. Item costs (1,2), remaining hard budget 2, and mandatory nonempty audits allow either singleton but not both. The robust miss ceiling alpha=2/3 requires each item inclusion >=1/3. Let p be the probability of auditing item 0, so p is in [1/3,2/3].

In the first history expected valid releases are p; in the second they are 1-p. Full labeled information achieves 2/3 in each by choosing the appropriate endpoint. Any policy restricted to the common count law must use the same p distribution and obtains 1/2 on average. Regret is exactly 1/6, and the uniform audit attains the compressed value. Both policies obey the same pool-wise guarantee. Actual bad-release probability equals expected valid releases here because exactly one invalid item is present. This example is deliberately fixed-pool and relaxed-risk; allowing different publication sets or imposing a tighter ceiling changes the problem.

## Budget feasibility is itself interface-dependent

For affordable audit subsets D, achievable marginal inclusion vectors lie in the convex hull of their binary incidence vectors. Coverage t is feasible iff max_{A in D} sum_{i in A} q_i >= t sum_i q_i for all nonnegative q. This is finite minimax (equivalently separation of the convex inclusion region). The weighted cost lower bound alone misses combinatorial packing. Consequently a compactification preserving only expected spend can erase a decisive feasibility obstruction.

Reproduction:
    python research/verification_economics/audit_subset_moments.py

8030 exact checks passed locally: point-mass inversion and terminal action comparisons for up to five labeled claims, plus the fixed-pool regret example. The general identities hold for arbitrary finite laws by linearity. External verifier noise, higher acquisition costs, neural state compression and Lean formalization are open.
