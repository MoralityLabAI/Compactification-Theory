# RH-COMP-08..12: certified compactification

This follow-up preserves the prior RH-COMP-06 external handle semantics and augments its report with both sink conventions (only internal sinks retained), star gaps, the first excess frontier, and a common-optimum witness if one exists. Existing export pins are unchanged. Reproduce on original hash-pinned exports with grhc_expanded_schedule.py; the compiled replay has not been executed in the current environment.

CPU reference: python rh_comp_08_12.py
Reference suite receipt: 384 schedule instances (375 common optima), 2048 interval primal/dual comparisons, 512 Moore and 512 factoring comparisons. Total 3456. The four-node counterexample has weights [10,11,10,6], edges 0->1,0->2,1->3; release optimum 21 and retention optimum 27 with disjoint argmin sets. It invalidates universal convention invariance.

Interval dual: for selected time points S, charge sum(cap[t]) plus the number of intervals avoiding S. Every feasible retained subset is at most this cost. A shortest path between sentinel times -1 and T computes the optimal integral cover in O(T^2+n) time. Interval incidence has consecutive ones, hence the relaxation is integral. The checker replays primal feasibility and dual coverage and equality; weighted/non-unit intervals are outside the claim.

Factoring: under independent additive nonoverlapping costs, single-use extraction has closure saving -(reference+overhead). The root-cap threshold preserving the closure optimum is the minimum root cost among all unconstrained closure-optimal sets, not just the root cost of an arbitrary top-k choice. A negative-closure helper need not become mandatory immediately below that threshold. General covering knapsack requires separate proof, and nested/shared declaration accounting remains outside the model.

Moore: for finite linear GF(2) actions, the span of pullbacks of initial observation rows is the least invariant row space. Stabilization after h strict gains implies h<=d-r0. The kernel partition is the minimal observation-preserving action congruence; cardinality is 2^rank. The nonlinear model extension is empirical.

No raw Fable traces, training admission, external export downloads or GPU runs were performed here.
