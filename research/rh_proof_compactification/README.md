# RH-COMP-01 / RH-DAG-01 / RH-RAM-01: verifier-sensitive proof compactification

2026-11-27. Status: **source measurements and synthetic analyzer checks; preregistration draft for measured verification**.

## Evidence ledger

The source is [Sernau et al., grh-lean](https://github.com/lsernau/grh-lean/tree/72fead102f663d5c7a407964a13dc0cf9d977207), pinned at `72fead102f663d5c7a407964a13dc0cf9d977207`. Proof credited to Levent Alpöge and Claude; rewrites credited to the upstream authors. Lean v4.35.0, Mathlib `56a005855ea17e0b0958f73ec801ae140b0a1679`. The [one-line edition](https://github.com/1337isnot1337/riemann-hypothesis-minimal) is a string-literal archive/extractor and is excluded from mathematical size comparisons. The [MIT verification report](https://math.mit.edu/~drew/shortgrh/) is external evidence, not our replay. The [Lean FRO/Mathlib statement](https://leanprover-community.github.io/blog/posts/riemann-hypothesis/) concerns the original proof.

| Metric | Readable | Compact |
|---|---:|---:|
| Lean source modules (tree count) | 803 | 794 |
| Lean source bytes (tree count) | 30050271 | 7420187 |
| Lib source modules | 495 | 573 |
| New source modules | 306 | 219 |
| New source bytes | 12416147 | 2393231 |
| Export bytes (external) | 4485867644 | 5172274528 |
| Export declaration records (external) | 216571 | 204583 |
| lean4lean peak GB (external, reported units) | 332 | 7 |
| lean4lean time (external) | 9305 s | 1719 s |

Full source bytes shrink 4.05x; New bytes shrink 5.19x. Export grows 15.3%. The RAM ratio 47.4x is checker-specific: Lean's own default/paranoid checker checked the readable export in under 8 GB. The reported dominant time cost is New.Variety.tiltTheory (7917635 ms) in readable src/Lib/PadicComparison/Primitive/PeriodCoefficients.lean. Compact counterpart: src/Lib/PadicComparison/Primitive/TiltedTheory.lean. The readable definition names several support lemmas; the compact definition assembles related subarguments inline. This comparison motivates reduction/conversion profiling, but does not isolate causality; both editions change many other definitions.

## Executed source graph pilot

`source_receipt.json` contains the pinned tree counts and a partial induced import graph for 4 readable and 11 compact modules, extracted from the first 40 lines. Unresolved imports are explicitly listed. These unequal samples cannot compare total graph topology. On compact sampled nodes lexical and greedy frontier peaks are 39679 and 40462 source bytes respectively (greedy loses by 783). Both policies are source-level scheduling proxies only. The analyzer's ten fixture assertions passed in the JS runtime. Full upstream checkout scan and Node CLI execution remain unrun.

Run on an operator machine:

    git clone https://github.com/lsernau/grh-lean.git
    git -C grh-lean checkout 72fead102f663d5c7a407964a13dc0cf9d977207
    node analyze.mjs --self-test
    node analyze.mjs grh-lean > full_source_graph.json

The CLI requires a pinned checkout with unchanged tracked files. Review header grammar against Lean's parser, validate resolved internal imports, and use compiled declaration dependencies for the real experiment. Source-byte weight is intentionally not an RSS estimator. Do not infer module unloading is supported by Lean.

## Mathematical model

For a DAG G with dependencies d(v), evaluated set S and weights w(v), define L(S) = {u in S: there exists v outside S with u in d(v)}. In a no-recompute abstract machine, allocating v next costs c(S,v) = sum_{u in L(S)} w(u) + w(v). The exact minimal peak on a small DAG obeys

    F(empty)=0
    F(S union {v}) = min over admissible predecessors S of
        max(F(S), c(S,v)).

The state is sufficient only under this toy lifetime model. A reduction machine requires additional state: shared expression DAG, conversion cache, transparency policy, local contexts, live objects and recomputation schedule. In particular, equal theorem statements and equal export bytes do not imply equal runtime or peak memory.

For a proof representation P and checker K define C(P,K)=(source bytes, export bytes, time, peak RSS). Hard acceptance first: identical challenge statements, exactly allowed transitive axioms, every configured independent checker accepts, fixed toolchain. Optimize Pareto cost among accepted candidates. Timeouts/OOM are censored costs, never kernel rejection labels.

## Next campaign (draft; freeze before evaluation)

1. Extract compiled declaration edges for each edition from the independently verified export; hash exports and challenge types; record version/flags and host topology. Report declaration-level ancestry of tiltTheory and top theorem roots separately from source import graph.
2. Produce tiny closed-root conversion-stress fixtures with controlled variants: auxiliary lemmas vs inline terms; repeated shared subexpressions; reducible/opaque constants where type checking remains valid. Rebuild from fresh state, verify exact target types and axiom closure; hold out entire construction families. Preserve trust boundary and never weaken an existing theorem or turn its body into an axiom.
3. Baselines: original source ordering, lexical topology, greedy frontier, exact subset DP on <=18 synthetic nodes, matched random ready order, and independent checker default. Model policies must use identical authorized rewrite menu and actual verification budget. Record build time, checker-only time, peak RSS, export bytes, term-node counts, declaration counts and conversion events separately; report uncertainty with repeated cold runs and pair by root.
4. Resource gates: start with synthetic and isolated small-root slices at 512 MiB, 2 GiB, 6 GiB and 12 GiB; operator-provided hard cgroup/job caps including descendants. Never attempt the readable full lean4lean replay on a local workstation. Full compact replay is a separate operator task; upstream recommends 24 GB for build and 64 GB for Comparator.
5. Primary prospective endpoint: fraction of fresh equivalent tasks accepted under the same hard memory/time cap; secondary: paired log peak RSS/time among jointly accepted roots, total cost including failed candidates and verifier calls. Seed-group by dependency neighborhood, not random proof tokens. No claim of universal savings or new mathematics. A positive result must transfer across held-out families and report a second checker separately.

Related work: MathCan RH proof distillation and DataGoblin RLT external Lean/MCP verifier interfaces. Keep the already public RH editions in reference/evaluation-only custody; use independently created and frozen training roots for generalization.

## RH-COMP-02 / GRH-C (2026-11-28)

[Exact scheduling and observation-complete proof interfaces](GRH_C_INTERFACES.md) extends the existing RH-COMP-01 study using the same pinned upstream. On the compact 11-module induced sample, exact subset DP lowers the live source-byte proxy from 39,679 to its certified optimum 32,240. The separate finite linear continuation campaign matches explicit-state partition refinement on 288 systems, with delayed-observability controls and exact future-word certificates. See [graph receipt](grhc_interface_receipt.json) and [continuation receipt](grhc_continuation_receipt.json). These results are model-specific; compiled dependencies and native verifier measurements remain pending.

## RH-COMP-03 / dual cancellation (2026-11-28)

[Source role map, sharp scalar bounds and native gate](GRH_C_DUAL_CANCELLATION.md) identifies the different readable/compact cancellation arguments. The exact campaign checked 524,880 scalar cases and 154,880 sharpness witnesses across the compact and joint constructions. The capped compiled-expression probe is staged; native execution needs a prebuilt pinned Lean checkout. [Receipt](grhc_cancellation_receipt.json).

## RH-COMP-04 / export-stream dependencies (2026-11-28)

[Disk-backed export indexing and exact scheduling](GRH_C_EXPORT_INDEX.md) parses Lean's published Nat.add_succ example (434 expressions, 32 declarations); 96 independent expression walks agree and the synthetic disk-backed fixture passed hosted CI. The condensed 19-component graph has a certified proxy optimum of 301 versus 492 lexical. Full pinned GRH root-probe CI is staged separately; no GRH compiled reference results are claimed yet. [Fixture receipt](grhc_export_fixture_receipt.json), [schedule receipt](grhc_export_schedule_receipt.json).

## RH-COMP-05 / actual compiled roots (2026-11-29)

[Compiled root comparison](GRH_C_COMPILED_ROOTS.md) records both successful hash-pinned export jobs. The main inequality body shrinks from 25,821 to 11,747 reachable expression nodes; selected upstream work and boundaries grow. All eleven requested roots resolve. [Receipt](grhc_root_comparison_receipt.json), [hosted run](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/46160776232). Targeted second-hop probes are staged; kernel replay and actual verification resource savings remain open.

## RH-COMP-06 / bounded interface retention (2026-11-29)

[Expanded compiled graphs and fixed-order exact retention](GRH_C_BOUNDED_RETENTION.md) analyzes both successful second-hop artifacts. All 33 roots resolve. Exact scheduling peaks at 520 readable and 1,134 compact unit handles. The readable graph reaches its local lower bound of 458 with 106 reloads at the chosen order; the retention algorithm agrees with 2,048 exhaustive interval oracles. [Summary](grhc_expanded_summary.json), [hosted export run](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/46168881266). These are abstract handle costs, not actual verifier memory. Native refactoring targets are Data.seesaw and Data.exists_indexDvd_Bmu_divisible.

## RH-COMP-07 / uniform witnesses and native factoring (2026-11-29)

[Quantifier-safe auxiliary theorem campaign](GRH_C_NATIVE_FACTORING.md) prepares three independently pinned source variants for Data.seesaw and Data.exists_indexDvd_Bmu_divisible, with a hosted native Lean-only factoring benchmark and kernel replay gate. A separate exact linear uniform-subspace campaign passed 672 systems: 353 required common codimension exceeding every local codimension. [Finite receipt](grhc_uniform_subspace_receipt.json). Actual GRH recompilation and verifier resource comparison remain pending.

## ProofCompactBench Fable 5.2 distillation synthesis (2026-11-29)

[Fable 5.2 research synthesis](FABLE_DISTILLATION_SYNTHESIS.md) links the capped 24-task (+6 sanitized-feedback repair) `claude-fable-5-2` pilot in `EvalMath` PR #113 (`24/24` exact optimal certificates, `22/24` post-repair trace acceptance, `$3.51` total spend) to `RH-COMP-01`..`07`, documenting the single-use factoring closure penalty, sink-convention invariance, primal-dual retention bounds, linear pullback-functor duality, and four `MathCan` Lean 4 formalization targets. No raw API prose is committed.
