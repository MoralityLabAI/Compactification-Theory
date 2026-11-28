# RH-COMP-02 / GRH-C: exact scheduling and observation-complete proof interfaces

2026-11-28. Companion [MathCan GRH-C01–06 PR #300](https://github.com/patrickdugan/MathCan/pull/300) and [DataGoblin curriculum PR #125](https://github.com/MoralityLabAI/DataGoblin/pull/125). This package belongs to the existing RH-COMP-01 investigation. The mathematical source remains Alpöge–Claude's GRH proof in the readable/compact upstream pin 72fead102f663d5c7a407964a13dc0cf9d977207. Readable [MainInequality.lean lines 87–158](https://github.com/lsernau/grh-lean/blob/72fead102f663d5c7a407964a13dc0cf9d977207/grh/src/New/Reduction/MainInequality.lean#L87-L158), blob 97f83ab52b2feb420e952a2722b4cef454b9e579; inspected directly. The [human-readable exposition](https://github.com/sdyy1990/riemann-hypothesis/tree/5edf43ce39c068fec64e0cc122e9cbdcec343b24) is a guide, not a proof checker.

## Scope and reproducibility

Run `node research/rh_proof_compactification/grhc_interface.mjs` from repo root, compare the JSON to grhc_interface_receipt.json. The same function ran in the session JS engine, using the existing pinned source_receipt.json. The CLI itself and Lean kernel were not run locally. Exact bounded CPU arithmetic, no APIs or GPU. All source samples are induced import subgraphs with external edges omitted. The local named-obligation graph is a manual abstraction with unit weights, omitting ambient facts; it is not extracted kernel dependency data.

## 1. GRH-C02/C04: lower/upper comparison for proof scheduling

Given finite DAG G with nonnegative weight w, a no-recompute schedule evaluates ready nodes once. A completed ideal S has live boundary L(S) = {u in S : some unfinished node requires u}. Peak allocation for an admissible next v is w(v)+sum(w(u), u in L(S)). The local lower bound is B = max_v(w(v)+sum(w(u), u directly required by v)); all predecessors must be live when v is allocated. This is a valid bound in this explicit machine model only. A witnessed schedule attaining B proves optimality without relying on search completeness.

The forward subset DP stores minimum peak per ideal. The independent suffix recurrence stores minimum future peak from the same ideal (computed with direct dependency scans). Both attain B on both existing source samples. Their witness orders are replayed and both historical baseline orders are replayed and checked against the source receipt.

| Induced sample | Nodes | Reachable ideals | Transitions | Omitted external edges | Lexical | Greedy | Optimum = lower bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| readable | 4 | 12 | 20 | 6 | 43658 | 43658 | 43658 |
| compact | 11 | 136 | 418 | 15 | 39679 | 40462 | 32240 |

Compact sample optimal peak is 18.748% lower than lexical, 20.320% lower than greedy (source bytes proxy). Unequal sample sizes prohibit comparing the two editions as complete graphs. Actual proof verification memory includes conversion, expressions, caches, allocator and imported environment. Neither theorem here asserts that Lean can unload individual modules.

The source-inspected abstract local obligation DAG contains enough_forms, short-span, independent family, rank bound, covolume, index, long-form comparison, height sign, cancellation, half coverage, positivity, error scale and final inequality. These 13 nodes have 105 reachable ideals, 283 transitions, and optimal unit-weight peak 5 (equal to the local lower bound). The actual source proof shares the chosen family across covolume and index obligations. The abstraction keeps this dependency and records that enough_forms bounds cardinality for index as well as rank coverage. Its other premises and external dependencies are omitted.

## 2. GRH-C03: exact observation-complete quotient

Let F be a finite field, x in F^d, and a fixed declared family of future linear observations M (row matrix). Two states are observationally equivalent iff Mx=My. If B consists of r=rank(M) independent rows spanning row(M), then Bx=By iff Mx=My. Proof: rows of B are rows of M, and M=AB for a suitable coefficient matrix A. Hence Mx=A(Bx) and every B observation is necessary for a basis encoding. Image(M) has exactly |F|^r elements, so any exact encoding valid on all F^d needs at least |F|^r distinct codewords, or ceil(r log2 |F|) fixed binary bits. Bx attains the bound in field symbols. This is an observation quotient for a fixed interface, not a proof acceptance quotient for arbitrary Lean tactics.

For finite-dimensional real orthogonal projectors with weighted average >= alpha I, MathCan C03's trace/rank argument proves geometric residual rank reduction. The exact finite field result above has a different hypothesis and needs no spectral approximation. When candidate observations have different types, dependencies, trust scopes or normalization, row-span equality alone is insufficient: use a typed reconstruction witness validated under the same environment. For a sequence of linear transitions T_a with a finite declared observation horizon, stack the rows of M T_word for all allowed future words; the same theorem applies. For unbounded words in a finite-dimensional linear system, compute the least invariant row space by iterating W -> span(W union all W T_a). There can be at most d strict rank increases. Then ker(W) is invariant under every T_a, quotient transitions are well-defined, and W is the smallest invariant observation space containing row(M). This proof applies to specified finite-dimensional linear transitions; arbitrary proof-state semantics have not been linearized.

The binary finite campaign checks 448 observation pools on dimensions 1–7, 16,256 state evaluations and 1,398,016 pair equivalences. 31 pools have rank below ambient dimension, so exact bit savings versus raw state occur only there; across all pools, 1757 basis bits versus 1792 raw-state bits. The candidate row count is 4928, so the selected basis is also a compact description of redundant declared observations. Three controls demonstrate distinct row spaces of equal rank, nonlinear observation loss and support-versus-rank ambiguity. These are synthetic controls, not Lean proof-state compression measurements.

## 3. GRH-C01/C05: normalizing repeated proof operations

For a declared linear observation interface, the invariant-space closure above provides an exact saturation criterion. With general typed proof transitions, use a deterministic continuation congruence only after verifying same enabled actions, terminal observations, trust scope, cost semantics, and successor equivalence for every allowed action. A smaller quotient may preserve correctness while losing a cost-relevant feature; memory-sensitive routing must retain or explicitly bound that feature.

The scalar GRH comparison is a conditional tool: nR <= d(4L+2I)-(d-n)(H+L), with common family, nonnegative H,L and controlled index. Here R may represent a separately justified cumulative gain; arbitrary proof steps have no established valuation or lattice-height potential. A fixed index cost may amortize across repeated steps only if the global lower bound and common certificate remain valid. The source uses arithmetic theta-lift and lattice facts, not an assumption about generic proof DAGs. Do not apply its numerical bound to proof bytes or verifier RSS without a proven model.

## 4. GRH-C06: trust and reconstructible interfaces

Proof packaging is distinct from semantic proof compaction and verifier-resource compaction. Accept a removed dependency or replacement proof only if the original challenge statement, all allowed transitive axioms and all pinned independent verification checks agree. Reconstructibility has to be witnessed by native replay; source-level callsite equality, a short textual archive, and a hash of a proof do not establish it. Choice audit is separate: the upstream five exported challenge theorems have a reported classical axiom set; this work does not remove Classical.choice or replay a kernel. Keep source versus compiled proof dependencies separate.

## 5. Next native campaign

- Extract compiled dependency closures for star_inequality and its A/B/C interfaces in readable and compact editions (match exact types and proof ancestry). Keep ambient instances, local context, universes, transparency, typeclass obligations, axioms and root environment identity.
- Select a fixed root and authorized transformation menu, build typed interface certificates, preserve all five upstream challenge statements. Measure source size, export bytes, checker-only time, peak RSS and accepted equivalent proof candidates separately. Treat OOM/timeouts as censored cost.
- Compare original representation, lexical and greedy scheduling proxies, exact lower/upper bounds on small closures, and a matched random policy. Track candidate construction and verification costs, including failed attempts. Use fresh roots beyond public GRH artifacts for generalization.
- Begin with isolated 512 MiB/2 GiB/6 GiB hard-capped jobs. Require exact statement equality, allowed transitive axiom closure and independent replay before any promotion. Keep the full readable lean4lean replay off local workstations.
- The invariant linear observation theorem is a separate next formalization target in MathCan. Before testing it on actual proof-state features, provide explicit decoding and successor congruence, test dropped hypothesis, changed transparency and nonlinear continuation controls. Stop on any disagreement in enabled actions or verifier result.

Status: exact graph and finite-interface receipts produced. Native kernel checks, actual compiled proof graphs, full source scan and measured resource benefit remain pending. No changes to upstream proof or active training.
