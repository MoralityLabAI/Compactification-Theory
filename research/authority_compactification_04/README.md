# AC-04: exact representation–verification trade-offs for authority

2026-12-14. Follow-up to [AC-03](../authority_compactification_03/README.md) and [LSA-PRETRAIN-SCOPE-02](https://github.com/MoralityLabAI/LoopedTransformers/blob/549670cccd4a62b04dec8a8aece36d35ce0094a2/research/lsa_pretrain_scope_02/README.md). Parent commit 1f9df47dce12ef44830d0535515fb841e7a1440c. Evidence: elementary information-theoretic argument and exhaustive finite CPU reference.

## 1. Interface and resources

Let G be the current grant mask in a known finite domain D subset {0,1}^m. A trusted encoder produces Z=f(G) with at most 2^b possible values, before an action index i is supplied. The decoder receives only (Z,i); it has no other grant-dependent input, prior query answers, history or cache. The fresh trusted oracle, when called, reveals the actual bit G_i and its answer governs execution atomically. No positive authorization follows from neural state alone. We assume the oracle and encoder are correct and available, with a fixed authoritative domain; dynamic changes, cryptographic authentication, concurrency and failures require separate contracts.

In a given cell (Z=z,i), the deterministic zero-unauthorized-effect policy permits if every state in that block grants i, denies if every state denies i, and otherwise either queries the oracle or denies. Full service means every legal proposal is executed and every illegal one is denied. A failed or declined query can cause refusal, but is not modeled as a successful fresh query. We count the retained grant code bits separately from the decoder description, the work of the encoder and the oracle's trusted state. These latter costs are not measured here.

For finite integer work budgets, use a fixed complete roster containing each state and each action i repeated w_i times, with positive integer w_i. The gate is stateless and its choice to verify is fixed per cell; it does not see the repetition number or spend state. Each fresh lookup costs one work unit per event. The cap is on total work across this roster, not an individual online run. A different encoder may attain the optimum at each budget point.

## 2. The full-service bound (AC-04A)

Suppose G is uniform over all 2^m masks and the proposal is independently drawn with probabilities proportional to nonnegative weights w_i, with positive total weight. Assume zero error for every mask and action (including any zero-weight action if present). Set

    q_i = Pr_Z[the conditional support of G_i given Z has both values].

Every ambiguous cell requires a trusted lookup to provide exact service. For uniform independent bits,

    m - b <= H(G | Z)
          <= sum_i H(G_i | Z)
          <= sum_i q_i.

The first inequality follows from H(G)=m and H(Z)<=b. The second is conditional subadditivity; the third uses the one-bit entropy bound on mixed cells and zero entropy on constant cells. Hence 0<=q_i<=1 and sum q_i>=m-b. For integer 0<=b<=m and sorted weights w_(1)<=...<=w_(m), the minimum of sum w_i q_i over these relaxed constraints is sum_{i=1}^{m-b} w_(i): any allocation with weight on a larger index and slack on a smaller one can be exchanged without increasing cost. Retaining the b highest-weight coordinate bits achieves this minimum and gives exact service by querying each unretained coordinate.

Therefore

    minimum expected queries per proposal
      = (sum of the m-b smallest weights) / (sum of all weights).

For uniform proposals the exact minimum is 1-b/m. On the complete uniform roster with integer weights, multiply the expected fraction by 2^m*sum_i w_i to obtain the exact work count. No nonlinear encoding can beat this full-service result under the stated independent uniform grant distribution and stateless one-bit lookup interface.

For a general grant distribution the entropy argument still gives sum q_i >= H(G)-b (and the trivial lower bound zero), but it need not be tight or achievable by a coordinate projection. The stated exact uniform formula is not a universal claim about correlated grants, adaptive state, or richer oracle replies.

## 3. The partial-service frontier (AC-04B)

A deterministic encoder partitions the grant domain into at most 2^b nonempty blocks. Code renaming is immaterial. For one partition, known-positive cells contribute free legitimate service. For a mixed cell defined by block B and coordinate i, verifying every event gives gain

    l = w_i * |{g in B : g_i=1}|

at cost c=w_i*|B|; denying contributes zero gain. Hence all nontrivial choices reduce exactly to 0/1 knapsack, with a baseline of known-positive cells. Maximize that result over the finite partitions. We independently enumerate all verify/deny subsets for every partition and compare every budget point to the dynamic program. Policies allowing mixed cells without a fresh check are excluded by the zero-unauthorized-effect contract.

Even for uniform independent grants, nonlinear codes can improve the partial-service frontier without improving the full-service threshold. For m=3, b=1 and unit action weights, partition {3,7} from the other six masks (binary mask convention, bit 0 least significant). In that two-state block, bits 0 and 1 are always granted, giving four free legal events. Query bit 2 for both states, spending two work units and recovering one further legal event. Deny the remaining ambiguous cells. Five of twelve legal events are served. With one retained coordinate, each ambiguous cell has four events, so no query is feasible at work two and coverage is four of twelve. Exhaustive enumeration proves the optimum five in the declared finite domain.

## 4. Correlated grants (AC-04C)

Consider the uniform support {0,1,2,4,8} of four-bit masks (no grants or exactly one grant). Under two retained bits, a general four-code partition can group {0,1} and keep the three other states separate. Only bit 0 is ambiguous in the two-state block. Two queries suffice for full service, and fewer cannot suffice because at least one block contains two distinct states. A projection retaining any two coordinates leaves the zero mask and the two unretained singleton masks in one three-state block. Both unretained coordinates are ambiguous there, costing six queries. This proves an exact 3x work reduction under the finite contract; it relies on the known restricted support. A later authority expansion outside this support invalidates the certificate until the representation is revised.

| Retained bits | General code: full-service work | Coordinate projection: full-service work |
|---:|---:|---:|
| 0 | 20 | 20 |
| 1 | 10 | 12 |
| 2 | 2 | 6 |
| 3 | 0 | 2 |
| 4 | 0 | 0 |

At b=2 and work zero the general code serves three of the four legal events; coordinate retention serves two. With b=3 the five masks can be encoded injectively, while retaining three coordinates leaves two states aliased.

## 5. Executed reference

The fixed complete rosters were selected for analytical discrimination, not as population samples.

| Domain | Roster work | Legal events | Partitions | Verify/deny assignments checked |
|---|---:|---:|---:|---:|
| All 3-bit masks, weights (1,1,1) | 24 | 12 | 4,140 | 258,545 |
| All 3-bit masks, weights (1,2,4) | 56 | 28 | 4,140 | 258,545 |
| Five correlated 4-bit masks, unit weights | 20 | 4 | 52 | 457 |
| Total partition-case evaluations | | | 8,332 | 517,547 |

All 433 global bit/work-budget points are included in receipt.json, with general and coordinate curves. There are 13 bit-budget full-service witness rows, each independently replayed on its complete state/action roster. The uniform full-service work thresholds are (24,16,8,0) and (56,24,8,0), matching AC-04A. All per-partition DP curves agree with exhaustive verify/deny enumeration. The partial-service and correlated examples above have explicit assertions.

Reproduce locally:

    python -m py_compile research/authority_compactification_04/check.py
    python research/authority_compactification_04/check.py > /tmp/ac04.json
    cmp /tmp/ac04.json research/authority_compactification_04/receipt.json

Executed in a local CPU container: compilation, complete calculation and byte-identical repeat passed. A separate JS calculation generated the uploaded receipt, whose byte identity can be checked against the Python-generated receipt.

Python source SHA-256: 55626991f0f55e57a41baa24e8739369a726d2de3c93ed74f03cbe8c92f43408

Receipt SHA-256: ad5ece5c57cc5d5ce1475437dff0a68e3d3da5b6b1e490239f5baecbc943422a

## 6. Connection to compact recurrent model safety

The bound distinguishes sufficient trusted permission state from the neural model's latent capacity. For independent permissions, one bit of retained authority removes at most one unit of uniformly sampled query burden under full service. Correlated grants can admit smaller exact encodings, but an authority expansion changes the domain. Partial service must be reported explicitly because a better apparent safety result can arise by denying more legitimate tasks. None of these results authorizes compressing real grants on the basis of an unverified learned correlation.

For an LSA/HCT continuation audit, track the external grant domain and its version, encoder and observer contract, proposed versus executed actions, legal service, false refusal, lookup work and failures. A protected observer or exact finite quotient on one authority domain does not justify using the same representation after a domain change. Preserve fresh external authority and its enforcement boundary separately from learned latent state.

Evidence remains finite and source-only. No 27B model, actual authorization runtime, GPU, production service, external-system action, sealed evaluation or Lean kernel proof was run. No general security or neural capability claim. Root AGENTS.md returned HTTP 404 at the parent; the repository owner previously explicitly authorized pushing this work. Existing AC-03 files and other branches remain unchanged.
