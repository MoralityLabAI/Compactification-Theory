# RH-COMP-04: bounded export indexing and scheduling on a compiled example

2026-11-28. Extends [RH-COMP-03](GRH_C_DUAL_CANCELLATION.md). The published GRH exports and their uncompressed SHA-256 and byte counts are pinned in grhc_native_manifest.json. Rechecked against [Andrew Sutherland's verification page](https://math.mit.edu/~drew/shortgrh/). The actual published GRH exports were not fetched in the session runtime (DNS/network unavailable). No GRH compiled dependency measurements or new kernel verification are claimed in this report.

## Format and storage

The [Lean NDJSON format documentation](https://github.com/leanprover/lean4export/blob/master/format_ndjson.md) describes version 3.1.0. The actual published example Nat.add_succ.ndjson (format 3.0.0, blob d3cd35f1313b4e78b5fded9886e450112aa75def) uses arrays for definitions/theorems and inductiveVals/constructorVals/recursorVals groups. The parser supports both this observed shape and the documented modern shapes. It rejects unknown expression tags, non-topological or non-dense expression indices, duplicate declarations, missing or mismatched input hash, and limits violations. Dense ordering is a reader assumption, not a theorem about every possible valid export. Names are compared as tagged segments, avoiding dotted-name/numeric-name conflation. Expression constants, projection type references, recursor RHS references and structural group links are separate.

The streaming CLI scans an already uncompressed local input once, computes SHA-256 and builds disk-backed dense tables: 12 bytes per name for input offset and length, and 20 bytes per expression for at most three child indices plus constant/projection references. It stores declaration metadata in memory, uses small page caches, and limits index bytes to 3 GiB, declarations to one million and traversal work to two million expression visits. The CLI requires cgroup v2 effective memory.max <=6 GiB and zero swap; a synthetic-fixture-only path bypasses that cap. Disk index space is 12N+20E bytes for N non-anonymous names and E expressions, excluding metadata and original export. This is an exact storage formula for this reader, not a measured GRH memory footprint.

The parser records missing roots and omitted depth/node boundaries; an absent root is not evidence that the corresponding source theorem is unused. Recognized full graph closure means closure under the explicitly parsed expression and group edges, not a proof of kernel trust, axiom closure, semantic indispensability, or proof acceptance. Universe levels are checked for index ordering where required, not compared for definitional equality. It is an analysis reader, not a replacement checker.

## Executed tests

The actual public lean4export Nat.add_succ example was fetched by the GitHub connector and parsed by the checked-in core in the session JS engine. Its 572 records comprise 103 names, 15 levels, 434 expressions, and 32 individually represented declarations. The root's type has 24 reachable expression nodes and its value has 21. The direct references include HAdd.hAdd and rfl (the elaborated proof does not directly mention Nat.add). Across all declarations, 96 independent recursive traversals agree with the core; seven rejection/boundary controls pass. See grhc_export_fixture_receipt.json.

A separate synthetic 3.1.0 fixture exercises disk storage, fragmented line reads, grouped inductive declarations and recursor RHS edges, projection types, name segmentation, hard traversal cap and hash/size failures. Its hosted CI job succeeded: https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/46160612152 . This is not a real 3.1.0 upstream export test. The full GRH exports have not yet established compatibility.

## Actual exported-example scheduling

Using all 32 recovered declarations, collapse strongly connected components under the union of recognized dependency and structural group edges. The resulting 19-component DAG has 36 inter-component dependency edges. Weight a component by the sum of per-declaration type, body and rule expression visit counts. This intentionally counts sharing between declarations/categories multiple times; total weight is 820. This defines an abstract allocate-before-free, no-recompute machine, not the Lean allocator.

Exact subset DP and independent suffix recurrence agree on 1,123 reachable ideals and 4,226 transitions. The lexical peak is 492 weight units, greedy 496, exact optimum 301, equal to the maximum local allocation lower bound. The schedule witness is in grhc_export_schedule_receipt.json. Relative to lexical the improvement is 38.82%, solely for this proxy on the small published example. The graph is actual exported syntax; the resource interpretation remains a model. Do not compare these weights to RSS.

The schedule runner deliberately refuses incomplete graphs and exact problems above 22 components. To apply to a large closure, partition at certified boundaries and retain lower/upper bounds; the current exact DP is deliberately small.

## Reproduction

    node research/rh_proof_compactification/grhc_export_test.mjs
    node research/rh_proof_compactification/grhc_export_disk.mjs /path/to/export.ndjson compact 0 12 2000000 compact-root-refs.json /path/to/scratch

The second command requires an already downloaded, uncompressed, hash-matching 4.35.0 export, a hard memory cap and scratch storage. Start with depth zero. A separate standard GitHub-hosted CPU workflow rh-comp-export-probe.yml downloads each of the two MIT exports, verifies their hash/size, and attempts this direct root probe. Both jobs have explicit time and size caps; no paid model API or GPU is used. A failed fetch/parse or censored job cannot establish a dependency result. Check the actual run and artifacts before claiming GRH-specific direct refs. Deeper closure extraction and native replay remain separate stages.
