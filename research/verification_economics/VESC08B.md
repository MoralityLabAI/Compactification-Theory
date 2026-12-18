# VESC-08B: dependence-sensitive certificate memory

Evidence: algebraic theorem in the declared two-fault, one-decision interface; exact finite grid. No Lean theorem or empirical learned-agent result.

Companion: EvalMath PR #127, paper/vesc_independent_evidence.md, contains the exact costed diagnostic and repair oracle (329 assertion groups). It proves factorized posterior sufficiency under its conditional independence assumptions.

## Sharp obstruction

Suppose decision failure occurs when either a persistent source fault G or a local fault L occurs. Write g=P(G=1), l=P(L=1), x=P(G=L=1). Two feasible actions are execute immediately or repair L perfectly at cost c>=0 before execution. Their expected losses including charge are respectively g+l-x and g+c. Hence repair is optimal iff c<=l-x, with equality a tie. The dependence coordinate x is needed for this decision, even when both marginal probabilities are exact.

Take two equally likely research histories with g=l=1/2. In the first the faults are perfectly correlated (x=1/2), in the second perfectly anticorrelated (x=0). Set c=1/4. Full-history optimum is (1/2+3/4)/2=5/8. A controller that retains only (g,l) must choose the same action distribution on both histories; either constant action costs 3/4 on average. Its exact additional regret is 1/8. Independent randomization cannot improve a linear mixture. If this extra bit of source-dependence information is recoverable at acquisition cost below 1/8 in the declared units, recovery pays.

For arbitrary fixed marginals, feasible dependence lies between x_lo=max(0,g+l-1) and x_hi=min(g,l). For any equally weighted pair of histories in this interval, write x1<=x2. Their repair gains before charge are a=l-x1 and b=l-x2. If c is outside [b,a], the same action is optimal on both histories and marginal-only regret is zero. Otherwise it is min(a-c,c-b)/2 <= (a-b)/4 <= (x_hi-x_lo)/4 <=1/8. At c=(a+b)/2 and the extremes, the first two upper bounds are equalities. The witness attains the global upper bound. This is a sharp result for the stated two-history, one-local-repair interface; other actions, repeated decisions, and uneven priors change the optimization problem.

## Interpretation

A scalar confidence can lose task-relevant joint structure. Retaining two exact confidences can still lose the control-relevant dependence coordinate. The joint four-state distribution is sufficient for a finite controlled Markov model with the declared fault and observation kernels; the two marginals suffice only under a maintained factorization or an interface with an action-equivalence proof. With a fixed repair price, even fewer bits may suffice by retaining the threshold side; changes to the price interface can expose finer distinctions.

Copies of a deterministic certificate of the same source event generate the same observation sigma-field as one copy. An independent observation conditional on the latent source state can refine the posterior; independence and calibration must be established by the actual measurement contract.

Reproduce: python research/verification_economics/dependence.py
The rational grid (729 cells, denominators 8) checked the bound and attained the sharp 1/8 witness locally. The proof establishes the continuous parameter bound without relying on the grid.

Next: source graph dependence, imperfect repair, joint belief compression and price-indexed continuation equivalence. Keep audit spend and externally measured failures separately reported.
