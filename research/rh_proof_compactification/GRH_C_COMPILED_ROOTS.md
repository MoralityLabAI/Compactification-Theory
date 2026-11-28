# RH-COMP-05: actual compiled GRH root comparison

2026-11-29 (Asia/Manila). Extends RH-COMP-04. Source pin and export hashes remain those in grhc_native_manifest.json. The standard hosted CPU [run 46160776232](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/46160776232), head b7d247c8d00028da88b1c4e206e1267a7d47ed42, succeeded on both published GRH editions. Both size and SHA-256 checks, capped root probes, and artifact uploads completed. The two ZIP archives were recovered and inspected in-session, and their SHA-256 digests agree with the Actions artifact metadata. They contain the full direct references for all eleven selected roots. The receipt is a compiled-expression inspection, not a kernel replay.

| Metric | Readable | Compact |
|---|---:|---:|
| Names | 1,425,892 | 1,356,766 |
| Expressions in whole export | 80,683,976 | 93,313,601 |
| Individually represented declarations | 222,121 | 209,643 |
| Index bytes | 1,630,790,224 | 1,882,553,212 |
| Selected roots | 5 | 6 |
| Missing roots/direct declarations | 0/0 | 0/0 |
| External direct-reference boundary | 656 | 1,248 |
| Selected type/body expression visits | 66,360 | 110,561 |
| Main inequality proof-body nodes | 25,821 | 11,747 |
| Main inequality direct body constants | 457 | 427 |

Both exports identify lean4export format 3.1.0 and Lean 4.35.0 (githash eb6cafb7290e8bd5f2937522d8d804f58f02bafc). The reported declaration counts here include individually expanded group members, rather than raw export declaration records. No equation between internal theorem statements of the two editions is asserted. The main root's proof body has 54.51% fewer distinct reachable expression nodes, whereas the total over the unequal selected root sets rises 66.61%. Whole-export expression count rises 15.65%. Per-root traversal totals may count shared expressions repeatedly. These are structural measurements, not timings or RSS.

## Actual selected proof-body edges

Readable: New.star_inequality directly references New.Data.enough_forms, New.Data.span_short_integralRamified_eq_top, New.Data.indexLe_normalizedPoincare and New.Data.integral_forms_long. No other selected-root edges occur.

Compact: star_inequality directly references Data.exists_family_covolumeSq_le, Data.abs_mainHeight_add_remainder_le and Data.integral_forms_long. Data.exists_family_covolumeSq_le directly references Data.short_forms and Data.enough_forms. There are no further selected-root edges. This establishes a compiled-reference distinction consistent with the source-level certificate packaging hypothesis. The main inequality has 112 external constants unique to that root within the readable selected set and 47 within the compact selected set; shared external constants number 341 and 377, respectively. The two sets have unequal interfaces.

## Unit interface scheduling

Treat each external declaration reference as a unit opaque handle, available on demand. A selected root may run only when its selected predecessors have run. Load external handles at first use, release at last use, and charge one unit for the next root output before release. Exhaustive order enumeration yields 24 valid readable orders, every one peaking at 458 units; 40 compact orders range from 799 to 876. Both minima equal the maximum per-root local requirement. This is an interface-handle model, with internal verification of external dependencies excluded. It cannot predict actual Lean memory. The compact root-local bound is dominated by Data.short_forms. See frozen summary and the reproducible analyzer.

## Evidence and continuation

- grhc_root_comparison_receipt.json freezes the measurements and per-root table from the inspected archives.
- grhc_root_comparison.py checks ZIP digests, source export pins, root identities, complete direct reference resolution, index formula, boundary identity and expression visits; it enumerates legal schedules. Run with the original readable and compact ZIP files (Actions artifact IDs 15269850688 and 15270036223).
- grhc_targeted_roots.json selects eleven additional compiled reference names for each edition from the actual root bodies, including the short-form, local-index, coverage and determinant/height paths. This is a deliberately role-guided selection, not a claim of exhaustive closure. grhc_targeted_probe.mjs reuses the same hash-verified reader and resource limits, and the new rh-comp-targeted-probe.yml standard hosted workflow is staged for the expanded depth-zero probes. A full transitive closure and an independent kernel axiom audit remain separate.

Native checker-time and RSS improvements remain unmeasured. No GPU or model API used. The root-comparison script is staged; equivalent calculations were executed against the actual archives in-session.
