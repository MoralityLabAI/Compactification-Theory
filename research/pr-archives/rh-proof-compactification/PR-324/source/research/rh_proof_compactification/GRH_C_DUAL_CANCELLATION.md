# RH-COMP-03: dual cancellation and native expression-probe gate

2026-11-28. Extends [RH-COMP-02](GRH_C_INTERFACES.md). Source pin: lsernau/grh-lean at 72fead102f663d5c7a407964a13dc0cf9d977207. Lean v4.35.0, Mathlib 56a005855ea17e0b0958f73ec801ae140b0a1679. Mathematical proof attributed to Levent Alpöge and Claude, later editions to Sernau and collaborators. The independently checked exports are linked in [Sutherland's verification report](https://math.mit.edu/~drew/shortgrh/). The report supplies hashes of uncompressed exports, not a published selective .olean cache for these two editions. This runtime has no Lean executable and cannot resolve the MIT download host; no compiled-expression records were recovered this session.

## Source-level correspondence (inspected directly)

| Role | Readable identifier and module | Compact identifier and module |
|---|---|---|
| Main inequality | New.star_inequality, New.Reduction.MainInequality | star_inequality, New.Main |
| Short integral forms and index | New.Data.span_short_integralRamified_eq_top; New.Data.indexLe_normalizedPoincare, New.Reduction.ShortAndEnough | Data.short_forms, New.Endgame.ShortAndEnough |
| Translate coverage | New.Data.enough_forms, New.Reduction.ShortAndEnough | Data.enough_forms, New.Endgame.ShortAndEnough |
| Common selected family | local existential inside star_inequality | Data.exists_family_covolumeSq_le, New.Endgame.LongForms |
| Long lower bound | New.Data.integral_forms_long, New.Determinant.Twist.LongForms | Data.integral_forms_long, New.Endgame.LongForms |
| Height control | D.mainAmount_nonneg and nonnegative loss | Data.abs_mainHeight_add_remainder_le, New.Endgame.ShortAndEnough |
| One-sided conclusion | New.eventually_primeRemainder_le_rpow, New.Reduction.OneSidedBound | eventually_primeError_le_rpow, New.Main |

Source blob pins: readable MainInequality 97f83ab52b2feb420e952a2722b4cef454b9e579; ShortAndEnough 5cdf6a9a61c20ad5f69e7bd8109d307027833383; LongForms bc473640e088d1977bf33b0aa377d60540f4e66c; OneSidedBound 99e5240de112527b739068b692e5007720d310c1. Compact New/Main 198ed5bf26aa294898931e0649bc2b88f1389f65; ShortAndEnough b99eea0689be372d84362c58272b705e104b6a3a; LongForms 9eff36cf003ac398fbd24361e80e95a03d0b0e05. These are source role matches, not proved equivalences of internal types. The compact main lemma uses a different data representation and cancellation. The two top-level challenge files and five exported statements match in the pinned shorter editions according to the external comparison.

In readable New.Reduction.MainInequality, the theorem explicitly selects translates, then the independent family, separately proves its covolume and index bounds, applies the long-form inequality, bounds mainAmount + loss using positivity, and divides by n >= d/2. In compact New.Endgame.LongForms, the family, index certificate and covolume are packaged together by exists_family_covolumeSq_le; New.Main calls this theorem and uses a crude bound on negative h. In particular the compact theorem has index cap 5d log(1+b²) budget; the readable expression uses 10d log(1+2b²) errorUnit. Do not silently identify internal budget definitions.

## Sharp scalar transfer

Let d>0, 0<=n<=d, h=H-R+L. The common comparison is d(H-3L) <= n h + 2 delta. Rewrite n h = d h + (d-n)(-h). If -h<=B and delta<=dI, then

    R <= 4L + (1-n/d) B + 2I.

If d-n<=d eta and B>=0, the weaker R<=4L+eta B+2I follows. In compact GRH, eta=4/b² and B=b²x^99, L=logB*budget; its proof pays 4x^99 and 10 log(1+b²) budget. The readable route instead retains

    n R <= d(4L+2I)-(d-n)(H+L).

When H>=H0, n>0, rho=n/d, the joint bound is

    R <= min(4L+(1-rho)B+2I,
             (4L+2I-(1-rho)(H0+L))/rho).

These scalar bounds are sharp given only their respective abstract assumptions. For the compact bound choose delta=dI, R=4L+(1-rho)B+2I, H=R-L-B. Then h=-B and the comparison is equality. For the joint bound take R equal to the minimum above, H=max(H0,R-L-B), delta=dI. If the first branch binds then H=R-L-B is allowed, and the comparison is equality; if the second binds then H=H0 is allowed, and the comparison is equality. At rho=1 the comparison is independent of H and H can be chosen large enough. These witnesses do not claim admissibility in the GRH arithmetic parameter family.

The finite runner grhc_cancellation.mjs checks 524,880 signed scalar cases (268,575 compact premises, 181,914 readable premises, 154,537 joint premises), 24,320 sharp compact witnesses and 130,560 sharp joint witnesses, including zero-coverage and signed-height controls. Joint active bounds in the chosen grid: compact 91,129, readable 22,919, tie 16,512. These are counts for the designed grid, not evidence about actual GRH data. GRH_C_Cancellation.lean is an isolated native Mathlib proof candidate; no native Lean execution here.

## Native gate: actual compiled expression references

Files: GRHCProbe.lean, grhc_native.mjs, grhc_native_manifest.json. The probe follows the existing EvalMath RHDepProbe pattern (gyms/RHProofDistillation/lean/ProofDependencies.lean, blob 57ae49069a8afd91c10cfdf8a640a189e923beda), but uses a deduplicated queue, explicit proof-value status, fail-closed roots, type/body separation, bounds and external/scoped boundary reporting. It records constants in elaborated expressions; an edge does not establish indispensability. Imported theorem bodies are requested with allowOpaque=true. Missing roots, missing body, malformed receipt and claimed complete scoped closure with unresolved scoped references fail. Five parser fixture assertions passed in session; actual Lean probe syntax and CLI remain untested. The manifest contains the external export URLs and uncompressed SHA-256/size. No external export was downloaded or parsed.

Run only with already-built, pinned checkout and toolchain, within a Linux cgroup v2 with <=6 GiB hard memory and zero swap. Disable network outside this runner, preinstall Lean and caches, and use a read-only source tree. The runner checks tracked source pin, manifest and actual Lean version, prebuilt root .olean presence and cgroup caps; it records the root .olean hash, not the hashes of the entire environment. This is a preliminary compiled-expression inspection, not a source-attested cache restore or a full transitive trust audit.

    node research/rh_proof_compactification/grhc_native.mjs /path/to/grh-lean readable 2 250 readable-deps.json
    node research/rh_proof_compactification/grhc_native.mjs /path/to/grh-lean compact 2 250 compact-deps.json

Start with maxDepth=0 if memory is constrained. Collect both bounded root probes before expanding to 1000/10000 nodes; preserve unresolved boundary. Prefix scope includes New.* in readable and New.*, Data.*, selected top-level names in compact. This excludes other project namespaces and Mathlib on purpose; do not call it a full closure. For complete closure, separately design an export-stream parser based on Lean's published export schema and verify the supplied hashes before admitting results. The external downloads are approximately 574 and 664 MB compressed, 4.49 and 5.17 GB uncompressed. Do not run the full readable lean4lean replay on a local workstation.

To check the scalar candidate separately in an existing pinned Mathlib environment:
    lake env lean /absolute/path/to/GRH_C_Cancellation.lean
Review all #print axioms outputs. For the actual root, run leanchecker on the compiled root module under the same hard cap and separately check top-level challenge statements/axiom closure using the upstream verification procedure. The probe itself never claims kernel replay, independent checker acceptance, or equality of different internal statements.

Next experiment: extract exact root/body references for both editions, compare the selected family packaging and signed-height interface, measure term-node/cost differences and independently verify any authorized rewrite. Restrict optimization to pinned root statements, allowed transitive axioms and separately witnessed native acceptance. Memory/time comparisons require cold paired runs, cap/censor accounting and checker-specific evidence.

Status: source role audit and exact scalar campaign complete. Compiled root extraction and native proofs remain pending. No paid API or GPU usage.
