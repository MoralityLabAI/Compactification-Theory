# RH-COMP-06: compiled interfaces and exact bounded retention

2026-11-29 (Asia/Manila). The second-hop workflow [46168881266](https://github.com/MoralityLabAI/Compactification-Theory/actions/runs/46168881266) succeeded on both hash-pinned GRH exports. First-hop and disk fixture regression jobs also passed at the same head 6a02cd3966f56c8f9a382ca9433914cb9b759266. The two artifact ZIPs (IDs 15272592206 and 15273311206) were downloaded and SHA-256 checked; all 33 requested roots are present, all direct references resolve to exported declarations. The source pin remains 72fead102f663d5c7a407964a13dc0cf9d977207. Credit to Levent Alpöge and Claude; later editions Sernau and collaborators.

| Measure | Readable | Compact |
|---|---:|---:|
| Selected roots | 16 | 17 |
| Type/body visits | 139,125 | 404,650 |
| Body-only visits | 119,268 | 384,986 |
| Old boundary resolved | 11 of 656 | 11 of 1,248 |
| Remaining boundary | 1,119 | 2,774 |
| Internal body edges | 15 | 18 |
| Missing direct references | 0 | 0 |

Each expansion adds eleven compiled roots, but reveals new external dependencies (474 readable, 1,537 compact). No full closure claim. The role-guided samples have different statements and scope. Counts are not kernel timing or equivalence measurements. All selected-to-selected edges occur in body expressions.

## Exact lifetime model

Let V be selected declarations and R_v their direct references, splitting R_v into selected predecessors D_v and external opaque handles E_v. With a completed dependency ideal S, define

    L_sel(S) = S intersect union(D_v : v outside S)
    L_ext(S) = union(E_v : v in S) intersect union(E_v : v outside S)

A ready next root v allocates

    c(S,v) = |L_sel(S)| + |L_ext(S) union E_v| + 1.

External handles are loaded at first use and retained to last use. Selected outputs are retained until their last consumer. Unit output is charged before evictions. This is an abstract no-reload machine, not Lean's actual persistent environment. Its state depends only on S, so exact subset DP minimizes peak, and a separate backward recurrence independently verifies the optimum.

| Schedule | Readable | Compact |
|---|---:|---:|
| Local lower bound max_v(|R_v|+1) | 458 | 1,134 |
| Lexical | 624 | 1,348 |
| Greedy | 581 | 1,379 |
| Best of 256 random ready orders | 547 | 1,227 |
| Random median | 633.5 | 1,520 |
| Exact minimum | 520 | 1,134 |

Forward/backward recurrences agree on the optimum. The readable graph has 5,401 reachable ideals and 30,301 transitions; the compact graph has 4,031 ideals and 22,098 transitions. The readable optimum exceeds the per-root lower bound by 62 handles, proving an unavoidable simultaneous retention burden for this model. The compact optimum attains its own lower bound. Within each graph, exact scheduling improves over lexical by 16.67% and 15.88%, respectively.

## Fixed-order optimal reload theorem

Allow external handles to be evicted freely between allocations and charged one per load. Selected outputs remain mandatory. For a fixed topological order and cap B, subtract the live selected outputs, required external handles and next output unit at time t to get free slots c_t. Negative c_t means that order is infeasible at B.

Each external handle with consecutive uses a,b can be retained for one saved load. If b=a+1 the retention costs no extra slot at allocation times; otherwise its optional retention occupies one slot on the inclusive integer interval [a+1,b-1]. Maximizing saved unit loads is exactly maximum-cardinality interval selection with capacity c_t. Any feasible interval family gives a cache replay; any useful retention in a cache replay is such an interval. Prefetching or partial retention without bridging a full gap cannot reduce the unit load count.

Algorithm: scan increasing time; introduce intervals at their start, remove expired ones, and while active retained intervals exceed c_t discard the one with latest end (deterministic tie break). Keep the surviving intervals. Exchange proof: inductively choose an optimum avoiding earlier discarded intervals. At a violating time, if it uses the interval I selected for discard, it excludes another active interval J. Exchange I for J. At earlier times the entire surviving prefix was feasible; at current and later times J ends no later than I and was active at the violation, so it cannot add occupancy where I did not already contribute. Thus an optimum avoiding I exists, and induction gives maximal cardinality. This proves exactness for a fixed order, unit sizes, unit reload benefits, and the stated allocation semantics. Weighted reloads and joint optimization over orders are separate problems.

2,048 deterministic small random interval/capacity problems were exhaustively checked against all subsets; all optima agree. The selected real-graph schedules were replayed with explicit retained-handle sets, verifying cap and load accounting.

| Edition | Cap | Loads | Extra reloads |
|---|---:|---:|---:|
| Readable | 458 | 1,225 | 106 |
| Readable | 489 | 1,153 | 34 |
| Readable | 520 | 1,119 | 0 |
| Compact | 1,134 | 2,774 | 0 |

No-cache external loads would be 3,900 and 8,875, respectively. The readable 458-cap schedule attains the universal per-root lower bound under allowed eviction, with 106 additional loads (9.47% above the one-load-per-handle baseline). The reload count is optimal for the selected no-reload-optimal order, not certified over all possible orders. The 489-cap point is a lower-reload intermediate. This is not a report of actual Lean RAM saved, term recomputation, or measured time.

## Native refactoring target

The expanded compact graph exposes Data.seesaw (60,652 body nodes, 628 direct body constants) as a shared certificate for Data.short_forms and Data.enough_forms. Data.exists_indexDvd_Bmu_divisible has 57,541 body nodes and 711 body constants. The next largest selected body roots are Data.short_forms (44,308), exists_isFitFamily (41,807), and Data.volume_iota_eq_prod_liftVolume (36,181). These are prioritized by structural body size, not measured resource time.

The pinned compact [SeesawTheorem.lean](https://github.com/lsernau/grh-lean/blob/72fead102f663d5c7a407964a13dc0cf9d977207/grh-compact/src/New/Seesaw/SeesawTheorem.lean#L135-L154), blob 0e6f5541f15ddb75c30751d22163bfdbd4194d91, exhibits a nonzero scalar chosen before the twist and a good datum chosen for each twist; the current source already uses intermediate existence lemmas. Any proposed extraction of the remaining invariant/equality subproofs must preserve this quantifier order and the same good datum, with every argument and universe accounted for. The pinned [LocalStatement.lean](https://github.com/lsernau/grh-lean/blob/72fead102f663d5c7a407964a13dc0cf9d977207/grh-compact/src/New/Columns/LocalStatement.lean#L285-L308), blob 9d5bd0d698b0db2850cbd306d8d400d7e99a3547, supplies the index-divisibility certificate by cases on the prime and permitted losses, with a shared subspace selected before all twists and columns. A candidate factoring must keep that uniformity and the exact index bound. Do not replace the arithmetic witness by a weaker per-twist existence claim.

Next gate: use an existing pinned compiled compact checkout, profile these two declarations and their required dependency context first, then prepare private helper lemmas and compare exact unchanged statements, allowed transitive axioms, independent replay, cold checker time and peak RSS. Preserve source license/NOTICE, upstream proof and original evaluation conditions. Measure failure/timeout/OOM separately. Do not claim smaller proof bodies imply lower verifier cost. No trained model, paid API, GPU, or native Lean run was used for RH-COMP-06.

## Reproduce

Download the two artifacts from run 46168881266 and run:

    python research/rh_proof_compactification/grhc_expanded_schedule.py rh-readable-targeted.zip rh-compact-targeted.zip

The script checks archive and export hashes, root identities and boundary accounting, then runs the two DP recurrences, random baselines, interval oracle checks, and explicit cache replay. The session ran equivalent local calculations on both actual downloaded archives; the consolidated CLI is published for replay. The summary receipt contains the observed measurements and schedule witnesses. Native profiling remains blocked on access to a suitable compiled Lean environment.
