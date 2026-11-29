# VESC-08: costed certificate resets and horizon stability

Evidence: algebraic bounds under explicit assumptions, exact finite synthetic scheduling evidence. No neural, empirical research-swarm, or Lean result.

## 1. Contraction and the missing premise

Suppose a task-relevant error measure obeys d_(t+1) <= rho*d_t + eps, with 0 <= rho <= 1, eps >= 0, and decision loss <= alpha + L*d_t. A certified reset can put d back below eta at a declared charge c. It must be able to reconstruct the relevant state; a certificate that merely attests the current state does not imply this property. A reset is not a proof of correctness outside its declared target.

For rho < 1, induction gives d_t <= rho^t*d_0 + eps*(1-rho^t)/(1-rho). Consequently over T decisions,
sum d_t <= d_0*(1-rho^T)/(1-rho) + eps/(1-rho)*(T-(1-rho^T)/(1-rho)).
Thus terminal error is uniformly bounded, while cumulative loss is generally linear, with a possibly nonzero per-decision floor. A uniform cumulative bound requires stronger summability assumptions. For rho=1, d_t <= d_0+t*eps, with the corresponding quadratic sum bound before any trivial clipping. If forced repairs divide a horizon into blocks of at most K and each block starts with d<=eta, then sum d_t <= T*(eta+eps*(K-1)/2) for rho=1. This follows by summing eta+j*eps over each block. Include certificate charges separately. A reset may also incur opportunity cost, which the model must account for.

These bounds apply only if the stated task-relevant error recurrence holds for the compared trajectories. A contraction of hidden activations alone, or the existence of a verifier alone, does not establish it.

## 2. Policy-independent reset kernel: controlled Bellman bound

Consider the VESC-05 finite-horizon controlled abstraction with common actions and rewards in [0,1], uniform reward error eps_r and uniform pushforward total variation error eps_p. Suppose predeclared boundaries force both models to transition to the same state-independent distribution over the next quotient state; remaining time and resources are fixed at each boundary. Any reset reward/charge must be shared, or included in eps_r. On each block the post-reset abstract continuation value is constant before that transition. Backward Bellman comparison within a block of k ordinary decisions therefore needs only its local remaining reward span (at most k), rather than the entire remaining horizon. For block lengths n_i, the optimal-value discrepancy is at most sum_i [n_i*eps_r + n_i*(n_i-1)*eps_p/2]; the lifted abstract policy regret is at most twice this bound. In particular, if all n_i <= K and sum_i n_i=T, regret <= 2*T*eps_r + T*(K-1)*eps_p.

Proof: at a boundary add the same scalar abstract continuation value to all actions and states in the preceding block. The true continuation discrepancy is at most the already-accumulated next-block bound because the reset distribution is identical. Apply the VESC-05 induction to the remaining local reward sum, then induct over blocks. Compare the true optimal and abstract-optimal lifted policy values using the same bound. Both policies obey the forced reset schedule; this is not a bound against an unconstrained oracle allowed to omit repairs or spend its saved resources. Persistent state variables affecting rewards must be part of the interface; if they survive reset, the claimed state-independent boundary may fail.

For a separate mixing variant, suppose every abstract successor kernel, for any state and action in a common action menu at a given phase, has pairwise total variation distance at most rho<1. The span of the optimal abstract value with k decisions remaining obeys S_k <= 1+rho*S_(k-1), by comparing maximizing actions and bounding the expectation difference. Thus S_k <= (1-rho^k)/(1-rho). Substituting this for k in the VESC-05 Bellman recurrence bounds optimal value discrepancy by T*eps_r + eps_p*[T-(1-rho^T)/(1-rho)]/(1-rho), up to replacing T by T-1 in the transition sum for tighter indexing. The same span argument holds for every abstract Markov policy under the stated cross-action assumption, including the lifted optimum, yielding a linear regret bound by doubling. The coarse bound T*(eps_r+eps_p/(1-rho)) is sufficient. A same-action-only contraction need not control arbitrary policy-induced kernels.

## 3. Exact absorbing-fault model

A fresh state has fault probability eta. After each decision, a clean state becomes faulty with probability p; an existing fault persists. The expected failure at segment age j is e_j=1-(1-eta)*(1-p)^j. A repair before a decision restores eta, costs c, and uses no additional decision slot. The initial state is fresh for free. No observations of the fault are available to the scheduler. Costs are measured in units of correct decision utility, not dollars, elapsed time, or FLOPs.

Segment loss L(n)=sum_(j=0)^(n-1)e_j = n-(1-eta)*(1-(1-p)^n)/p for p>0; for p=0 it is n*eta. The increments are nondecreasing. For fixed m segments, if a>=b+2, transferring one decision from a to b cannot increase loss because L(a)-L(a-1)>=L(b+1)-L(b). Repeated exchanges produce balanced lengths floor(T/m), ceil(T/m). The exact optimum is min over 1<=m<=T of the sum of balanced segment losses plus (m-1)*c. This remains true for imperfect repairs with the same eta at initialization and every repair.

For an indefinitely repeated deterministic cadence n, the average loss including certificate charge is g(n)=(L(n)+c)/n. For 0<p<1 and eta<1, g(n+1)>=g(n) iff c<=D(n)=n*e_n-L(n). D(n) is strictly increasing (D(n+1)-D(n)=(n+1)*(e_(n+1)-e_n)) with limit (1-eta)/p. The smallest n with D(n)>=c minimizes g, with an adjacent tie at equality. If c is at least that limit, no finite cadence improves on never repairing in the infinite-horizon average. For small p*n, D(n) approximately equals (1-eta)*p*n*(n+1)/2, giving the familiar square-root cadence scaling, subject to integer rounding and the small-hazard expansion. This threshold is a derived property of this fault model, not a measured repair law for agents.

For time-varying known hazards p_t, segment loss from i to j is obtained by propagating e_(t+1)=e_t+(1-e_t)*p_t starting at eta. A shortest-path DP over segment endpoints minimizes total loss and charges. It uses O(T^2) rational arithmetic operations for segment generation and comparisons, excluding bit-complexity and tie-break tuple handling. An observed fault signal or endogenous hazard would require an extended belief-state policy.

## 4. Executed receipt

Run:
    python research/verification_economics/resets.py

1019 exact assertion groups were executed locally: 256 homogeneous parameter cells with closed-form, DP, exhaustive and stepwise agreement (768 assertion groups); 243 heterogeneous five-step hazard streams with exact DP/exhaustive agreement; eight checks at longer horizons 16, 32, 64, 128. The source hash is recorded in resets_receipt.json. The receipt uses rational strings; displayed decimals are rounded.

At p=1/10, eta=0, c=1/4, the optimum uses two-decision blocks on all four long even horizons; at T=128 it pays for 63 repairs, net expected loss 443/20 vs unrepaired approximately 118. This is an exact synthetic cost comparison. The long-run repaired average tends to 7/40.

## 5. Research verification and limitations

A common external audit error or corrupted provenance shared by all certificates can survive every reset. For example, if a persistent global bit is wrong with probability beta and every decision is incorrect on that event regardless of local repair, cumulative expected loss is at least beta*T. A local reset cannot solve this without independently reacquiring the global evidence. Therefore retain certificate identities and source assumptions; the routing witness from VESC-02/03 remains relevant.

Next: VESC-06 should price independent source acquisition and audit coverage. VESC-08B should test informative repair signals, imperfect/heterogeneous certificate sources and persistent common-mode faults using exact belief-state oracles. Real agent experiments require externally checked state restorations, equal total resource budgets and predeclared costs. Lean formalization remains pending.
