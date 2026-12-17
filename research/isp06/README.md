# ISP-06: budgeted polynomial observation quotients

ISP-06 gives an exact finite interface for deciding which distinctions between
states survive a fixed polynomial degree, total coefficient budget, and set of
task observations. It uses Python's rational arithmetic and has no third-party
dependency. Its successor audit calls the existing
`research.ingression_dynamics_v1.quotient.commutes` interface.

```bash
python -m unittest discover -s research/isp06 -p 'test_*.py' -v
timeout 30s python -m research.isp06.run --output runs/isp06
```

The runner requires Unix resource limits and caps address space at 1 GiB and CPU
time at 20 seconds. Use a fresh output directory. Receipts include source hashes,
peak RSS, exact fractions and the resource limits. Generated runs stay outside
version control. The fixed suite tests 12 degree/budget settings, replays 36
support witnesses, and checks eight stated properties. No checkpoint runs occur.

## Objects and proof

For a real finite matrix `T`, readout `C`, seed `x`, degree `R` and budget `B≥0`,
write `K_x=[Cx,CTx,...,CT^R x]` and define

\[
\mathcal R_{R,B}(T,C,x)=\{K_x a:\|a\|_1\le B\}.
\]

This is the convex hull of the vectors `±B K_x[:,k]`. For an observation
direction `u`, its support function is

\[
h_x(u)=B\max_{0\le k\le R}|u^\mathsf T CT^k x|.
\]

Indeed, the triangle inequality bounds every coefficient combination by the
right side. Putting the whole budget on a maximizing column, with the matching
sign, attains it. `support_witness` constructs this coefficient vector;
`replay` independently evaluates the combination and its total coefficient cost.

Fix a finite nonempty observer list `U`, with `||u||₁≤1`. The implementation uses

\[
d_U(x,y)=\max_{u\in U}|h_x(u)-h_y(u)|.
\]

Nonnegativity and symmetry follow coordinatewise. The ordinary triangle
inequality for each support coordinate remains valid after taking the maximum.
Thus `d_U` is a pseudometric. Equality of support signatures gives an equivalence
relation, and the induced distance on its classes is a metric. On `N` supplied
states, a fixed-length class code needs `ceil(log2(number of classes))` bits.
This count concerns those states; it excludes decoder tables and parameters.

The signature is an exact feature map into `l∞^|U|`. The repository's FHC future
trace benchmarks use Euclidean distance, so their Euclidean distortion scores
require a declared change of metric before reuse. `distance_matrix` exports the
correct exact pair distances. Expanding `U` can only refine the zero-distance
partition. Changing `R`, `B` or `U` creates a distinct protocol, which the API
refuses to mix within one quotient.

## Bounds and scope

For two column matrices `K,L` under the same coefficient budget,

\[
d_U(K,L)\le d_{H,\infty}(\mathcal R_K,\mathcal R_L)
\le B\max_k\|K_k-L_k\|_\infty.
\]

For the first inequality, each `u` is a 1-Lipschitz linear functional in the
infinity norm, so a Hausdorff match controls support differences. For the second,
match each coefficient vector with itself: the output error is at most
`sum |a_k| max_k ||K_k-L_k||∞`. This works in both directions. The routine
`matched_column_bound` computes the upper bound exactly. Full support equality
over every direction characterizes these compact convex reachable sets; a finite
observer list can merge distinct sets. The tests exhibit a diamond and square
that agree on coordinate supports and differ on a diagonal support.

Signed coefficients also make `x` and `-x` observationally equivalent. These
signatures concern attainable sets; they do not preserve the output of every
specified coefficient vector. The budget is **l1**, whereas DataGoblin ISP-01
uses a maximum individual coefficient cap. Results require this norm label.

An epsilon-nearness relation is generally nontransitive. Scalar supports `0,1,2`
give distances `1,1,2`; an epsilon of one links consecutive pairs. The code
forms exact zero-distance classes only.

Even an exact observation quotient can fail to support dynamics. At horizon
one, the terminal-coordinate observer of a two-state nilpotent shift identifies
`e0` and `e1`; after a step their signatures differ. `transition_quotient`
therefore requires a successor-closed finite domain and checks the commuting
square with the existing controlled-quotient routine. A richer readout passes
the supplied five-state example. No global state-transition certificate follows
from the support partition alone.

## Finite findings

The suite compares three 3D nilpotent shifts, all with characteristic polynomial
`z^3`: a unit chain, a chain whose final edge is `1/1024`, and a missing final
edge. The seed is `e0`; the task reads the terminal coordinate.

| Degree | l1 budget | Strong support | Weak support | Broken support |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0 | 0 | 0 |
| 2 | 1 | 1 | 1/1024 | 0 |
| 2 | 1024 | 1024 | 1 | 0 |

The degree gate controls when the observer can see the bridge. The coefficient
budget then determines the attainable magnitude. These values are exact finite
computations, and they define a baseline for future recurrent-state capture.

The motivating source is the [pinned Anthropic invariant-subspace manuscript][paper].
[DataGoblin ISP-01][isp01] supplies the prior finite operator study. The
support-function and quotient statements above are derived here. Applying this
interface to a nonlinear recurrence requires a declared linearization or an
explicit captured-state readout model, with its approximation error measured.

[paper]: https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex
[isp01]: https://github.com/MoralityLabAI/DataGoblin/tree/193cf7250173fd48127e0894d722844ac5f8acb2/research/isp01
