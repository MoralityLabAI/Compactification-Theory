# RH-COMP-07: quantifier-safe auxiliary theorem factoring

2026-11-29. Extends [RH-COMP-06](GRH_C_BOUNDED_RETENTION.md). The compact proof's largest selected body was Data.seesaw (60,652 reachable expression nodes); Data.exists_indexDvd_Bmu_divisible had 57,541. These are structural counts from the independently published export, not measured elaboration or checker costs. This stage prepares three independent source-locked variants, a native synthetic benchmark, and a proved finite model of uniform subspace constraints.

## Source and trust boundary

Source: Alpöge–Claude proof, readable/compact editions at https://github.com/lsernau/grh-lean/tree/72fead102f663d5c7a407964a13dc0cf9d977207 . Lean 4.35.0, Mathlib 56a005855ea17e0b0958f73ec801ae140b0a1679. The source files inspected are:

- [SeesawTheorem.lean](https://github.com/lsernau/grh-lean/blob/72fead102f663d5c7a407964a13dc0cf9d977207/grh-compact/src/New/Seesaw/SeesawTheorem.lean#L135-L154), blob 0e6f5541f15ddb75c30751d22163bfdbd4194d91. Its common nonzero complex scalar is selected before every twist; each twist selects one good datum with a uniform equality for every ramified column.
- [LocalStatement.lean](https://github.com/lsernau/grh-lean/blob/72fead102f663d5c7a407964a13dc0cf9d977207/grh-compact/src/New/Columns/LocalStatement.lean#L285-L308), blob 9d5bd0d698b0db2850cbd306d8d400d7e99a3547. The bound on l and the same column module S precede all twists, good data, and columns. The local proof k converts a gauge bound into integrality.

Lean's [v4.35.0 implementation of as_aux_lemma](https://github.com/leanprover/lean4/blob/v4.35.0/src/Lean/Elab/Tactic/AsAuxLemma.lean) runs the tactic, requires the subgoal list to be empty, and creates an auxiliary theorem from the instantiated proof. This can reduce a parent proof's expression count while transferring work to a helper. A smaller parent body by itself is insufficient evidence of resource savings.

## Three independent patch candidates

grhc_prepare_refactor.py checks the exact upstream commit, clean tracked status, Git blob hashes and unique anchors. It emits three patches without modifying the upstream checkout:

1. seesaw-invariance: wrap only the first post-construction invariant subgoal in as_aux_lemma.
2. seesaw-equality: wrap only the final extensional equality subgoal.
3. index-gauge: extract the existing local gauge-to-integrality proof k via as_aux_lemma.

All outer theorem statements and witness-selection code are retained verbatim. git apply --check is a source-level gate only. The actual upstream variants remain uncompiled. The two seesaw candidates are alternatives, tested separately before considering a combined variant. A helper may depend on local hypotheses; the native tactic must abstract exactly the dependencies required by the solved goal. Do not introduce axioms or a weaker theorem if abstraction fails.

## Native fixture campaign

grhc_native_factoring.py generates matched pairs for two synthetic families at widths 8, 32, 128. The seesaw family fixes one nonzero natural scalar, chooses a twist-dependent datum, then proves a family of equalities involving that same datum for all columns. The index family fixes one bounded exponent and common stride, then proves divisibility for every twist and column. Each matched pair differs only in the addition of the auxiliary-lemma tactic around the conjunction proof. Lean core/Lean import only, no full GRH or Mathlib build.

Each of twelve variants has three separately launched compilation measurements (alternating pair order), median wall time and process peak RSS from GNU time, .olean bytes, and separate leanchecker replay. GRHCFixtureProbe.lean imports the module, checks the root at its declared Spec, prints axioms, and measures root body objects and the sum of reachable local declaration body objects with Lean's NumObjs API. NumObjs is pointer-representation-sensitive, not a canonical syntax size. The local sum excludes imported library declarations and can count cross-declaration sharing repeatedly. The generated source equality check prevents any unintended statement edit. Native uniformity controls prove the pointwise and common-witness propositions are distinct. Only successful checker replay and empty axiom sets can count as a passing fixture. Timing measures compile time, not separately timed kernel replay.

A standard hosted workflow rh-comp-native-factoring.yml pins Lean 4.35.0, runs the fixtures in a 6 GiB/zero-swap scope and checks source patches on an independent pinned checkout. Its final results must be read before claiming native fixture success. No local Lean executable is present in this session.

## Mathematical uniformity control: maximal shared subspace

Let V=F_q^d and A_t be finite matrices over F_q. Local constraints require S to be contained in ker A_t. Define A by vertically stacking all A_t. The unique largest common admissible subspace is

    S_* = intersection_t ker A_t = ker A.

Proof: Ax=0 iff each A_t x=0. Every admissible S is contained in this kernel; the kernel itself is admissible. Rank-nullity gives codim S_*=rank A and |S_*|=q^(d-rank A). Hence

    max_t rank A_t <= rank A <= min(d, sum_t rank A_t).

The lower bound can be strict: over F_2^2 let A_0=[1,0], A_1=[0,1]. Each local kernel has dimension one; the common kernel is zero. Conversely redundant rows incur no extra rank. For affine constraints, two individually satisfiable equations x_1=0 and x_1=1 can have empty common solution. This establishes why local certificates cannot simply substitute for a shared witness, and gives an exact row-space interface for finite homogeneous linear constraints. The adelic index/subspace theorem in the GRH development is substantially richer; no transfer without new hypotheses.

Exact finite pilot grhc_uniform_subspace.mjs exhaustively enumerates all states for 672 designed GF(2) systems in dimensions 1–7, including redundant constraints. All 24,384 state evaluations and 97,282 per-twist checks match rank-nullity. 353 systems have common codimension larger than the maximum local codimension, and 623 have common codimension smaller than the sum of local ranks. Three controls pass. These frequencies depend on the designed generator and must not be treated as a distributional statement about GRH.

## Reproduction and next gate

    node research/rh_proof_compactification/grhc_uniform_subspace.mjs
    python research/rh_proof_compactification/grhc_prepare_refactor.py /path/to/pinned/grh-lean /new/patch-dir
    python research/rh_proof_compactification/grhc_native_factoring.py /new/receipt.json --work /new/work-dir

For actual arithmetic proof tests, require an already compiled compact checkout and pinned Lean/Mathlib environment. Apply one patch in an isolated copy; compile the edited module with its existing dependency cache and replay it. Compare exact original theorem types in separate environments, transitive axiom sets (allowed upstream axioms only), original challenges through the upstream Comparator workflow, and downstream consumers (especially short_forms/enough_forms). Measure each native build, root+helper closure, export size, independent verification, cold wall time and peak RSS. Report failure, timeout and OOM separately. Avoid full rebuild or full readable replay under the small fixture cap. No GRH proof variant has been promoted and no actual verifier speed advantage has been demonstrated.