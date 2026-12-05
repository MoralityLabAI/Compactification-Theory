# CTC-01: computational depth and the cost of equilibrium

5 December 2026. The [mathematical note](THEORY.md) develops the fixed-point
projector from Aaronson and Watrous into a cost model for recurrent computation.
The executable study is pinned to
[BPD commit e57a8d7](https://github.com/MoralityLabAI/BPD/tree/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01),
reviewed in [BPD PR #247](https://github.com/MoralityLabAI/BPD/pull/247).

## What was measured

The finite suite contains 192 scored generator roots and 1,344 solver rows,
with six main methods and a truncated-series diagnostic. A fitted ridge
predictor uses 80 training roots; one complete finite-program family stays
outside its fitting. The G experiment trains 40 small recurrent models across
eight paired seeds.

An additional structural solver recovers all 192 selected stationary limits,
with maximum TV error 2.55e-16. Its answer passes the task check on 157 roots.
The other 35 are deliberate wrong-attractor and unfinished-Sudoku controls.
The finite matrix's invariant state can therefore be computed accurately while
its task remains unresolved.

On the small training problem, eight-step BPTT and exact implicit gradients
produce mean held-out losses of 0.00214468 and 0.00214474. The implicit method
uses about twice the counted multiply-add work. For a separate linear fixture
with eigenvalue 0.9999, the 512-step gradient retains 99.75% relative error,
while a matrix-free solve reaches relative error 3.72e-13 in three iterations.

These measurements identify conditioning and representation size as useful
variables in a computation-cost account. They concern explicit finite systems
and synthetic tanh recurrences. The Sudoku representation charges the already
executed propagation trajectory to preprocessing.

## The cost definition

Choose an access interface \(\mathcal A\), required task quality \(q\), state
or observable tolerance \(\epsilon\), and workload size \(M\). For methods
that meet those requirements, define

\[
\mathcal C_{\epsilon,q,\mathcal A}(M)=
\frac{T_{\rm baseline}(M;\epsilon,q,\mathcal A)}
{T_{\rm prepare}+T_{\rm fit}+T_{\rm candidate}(M;\epsilon,q,\mathcal A)}.
\]

Preprocessing includes matrix construction and any full trajectory required to
build the representation. Training includes label generation. A method that
misses the quality requirement receives a failed or censored cost record.
The workload parameter makes amortization explicit.

CTC-01's primary baseline executes a fixed 256-step budget. Its recorded timing
ratios describe that budget. A minimum-cost comparison needs stopping rules
and matched accuracy for each method.

## Mathematical additions

The note proves finite-restart bias bounds and explains the role of nonnormal
transients. A deterministic chain can have every transient eigenvalue equal
to zero while requiring many steps to reach its terminal state. For a unique
stationary distribution, the smallest singular value of \(I-P\) restricted to
zero-mass perturbations converts residual error into state error.

When several invariant distributions exist, the error bound also requires the
stationary mixture chosen by the initial state. That contribution is invisible
to the stationary residual. An independent task verifier supplies another
observable, as the Sudoku control demonstrates.

The gradient derivation includes a parameter-dependent initializer in
\(h_z=z h_0+(1-z)F_\theta(h_z,x)\). Exact restarted credit assignment carries
both the \((1-z)\partial_\theta F\) and \(z\partial_\theta h_0\) paths.
The executable finite-difference checks reach a maximum relative error of
6.77e-11. A damped adjoint evaluated at the original equilibrium has its own
measured bias.

## Evidence and reproducibility

| Artifact | Pinned source |
|---|---|
| Measured report | [RESULTS.md](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/RESULTS.md) |
| Complete finite rows | [finite_results.jsonl](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/results/finite_results.jsonl) |
| Structural limit addendum | [stationary_addendum.json](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/results/stationary_addendum.json) |
| All trained-model receipts | [implicit.json](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/results/implicit.json) |
| Numerical derivatives | [implicit_gradchecks.json](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/results/implicit_gradchecks.json) |
| Source and arithmetic audit | [validation.json](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/results/validation.json) |
| Native callback contract | [INTEGRATION.md](https://github.com/MoralityLabAI/BPD/blob/e57a8d7266a3c0b7ad49443d15061d67af1e7017/experiments/ctc01/docs/INTEGRATION.md) |

Thirty-five tests passed. All 1,344 primary numerical rows, 288 case hashes and
the fitted arrays reproduced exactly on the same host. The structural addendum
used the already-exposed primary cases and preserves its post-primary scope.

The 64-root EvalMath calibration is a known-optimum negative control. Its
strict planner returned `REDESIGN_OR_PILOT_ONLY`; no confirmation cohort was
created. The LoopScope adapter passed the current BPD tournament schema and
receipt validator with a synthetic fixture. Native model measurements require
a checkpoint-bound recurrent block and derivative callbacks.

Related work in this repository includes
[numerical-range-gated recurrent orbit sketches](../nor01_numerical_orbit_sketch/README.md)
and [protected causal compactification](../causal_gauge_compactification/README.md).

Primary sources for the theoretical discussion appear in [THEORY.md](THEORY.md).
