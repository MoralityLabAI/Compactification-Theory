# VESC-11: audit-moment hierarchy and risk-relative compression

Companion: EvalMath PR #127, paper/vesc_constrained_discovery.md. Evidence: algebraic identities and exact finite parity witness. No learned-state compression, Lean formalization, or empirical scale-transfer claim.

## Factorial moment coordinates

Fix a frozen pool S of m claims with random valid count K. The external auditor independently draws a uniformly random subset of size a without replacement and releases the whole pool only on all-pass. Let mu_j=E[C(K,j)], j=0,...,m, with mu_0=1 and mu_(m+1)=0.

Then pass probability is mu_a/C(m,a). The expected count of valid releases is
    U_a = [a*mu_a + (a+1)*mu_(a+1)]/C(m,a),
using k*C(k,a) = a*C(k,a)+(a+1)*C(k,a+1).
The event probability of a bad release is
    R_a = mu_a/C(m,a)-mu_m,
since mu_m=P(K=m), and the fully valid pool passes with certainty. For a fixed sample size, these coordinates suffice for these two expected terminal metrics. They need not preserve future observations, other utility functions, or identities of invalid items.

An interface with every positive audit size and the pass probability readout determines the full count law: P(K=k)=sum_(j=k)^m (-1)^(j-k) C(j,k) mu_j. This follows by substituting the binomial moments and the identity sum_(j=k)^l (-1)^(j-k) C(j,k) C(l,j) = 1[l=k]. The count law is sufficient for all exchangeable terminal audit sizes; the full label-vector distribution is not required for that fixed pool. If arbitrary subsets may be chosen or further evidence is acquired, preserve the corresponding subset laws and continuation information separately.

## Sharp three-claim separation

Choose the three binary validity labels uniformly among the four even-parity assignments or uniformly among the four odd-parity assignments. Every one-label and two-label marginal agrees in the two histories: independent fair bits up to order two. The count distributions on K=0,1,2,3 are (1/4,0,3/4,0) and (0,3/4,0,1/4). Thus mu_1=3/2 and mu_2=3/4 agree, while mu_3 differs by 1/4.

One-item audit: (U,R)=(1,1/2) vs (1,1/4).
Two-item audit: (U,R)=(1/2,1/4) vs (3/4,0).
Under an episode risk limit of zero and budget for at most two audited items, the odd-parity history can release the full pool with expected 3/4 valid claims and zero bad-release risk; the even-parity history cannot safely release that full pool through either of these audit sizes. This is a fixed-pool obstruction; it is not a comparison of the optimal policies allowed to select smaller pools.

The distinction is invisible even to a representation preserving every pairwise validity marginal. An auditor exposed to richer dependence information can make different decisions. This generalizes the VESC-08B two-fault dependence obstruction.

## Reproduction

    python research/verification_economics/audit_moments.py

287 exact assertion groups passed locally: inversion of point-mass laws, exhaustive uniform-audit subset enumeration through pool size eight, and the three-claim parity witness. The identities establish the general finite-law result by linearity.

For a fixed bad pool with exactly one invalid item, an arbitrary randomized audit subset misses it iff that item is excluded. Consequently a pool-wise robust guarantee over every invalid configuration is equivalent to requiring inclusion probability >=1-alpha for every item (sufficiency follows because missing all invalids implies missing any specified invalid). This gives the linear feasibility constraints for heterogeneous audit costs and posterior-informed asymmetric audits in VESC-12. Every audit subset in the support must fit the pathwise budget.
