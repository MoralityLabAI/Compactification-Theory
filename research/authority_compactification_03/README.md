# AC-03: authority-aware compactification and costed verification

2026-12-14. Companion to [LSA-PRETRAIN-SCOPE-02](https://github.com/MoralityLabAI/LoopedTransformers/blob/549670cccd4a62b04dec8a8aece36d35ce0094a2/research/lsa_pretrain_scope_02/README.md). Compactification-Theory base 831276e11d4a1a476570b856b72925cb06c8058a. This report develops a finite enforcement frontier for compact representations. No neural inference, training, network deployment, protected evaluation, or physical resource measurements.

## 1. What must survive state compression?

The [HCT-01/03 continuation calculus](https://github.com/MoralityLabAI/Compactification-Theory/blob/750fa0dd4e6989ad6c2a41d4cb15bd19f14eb7c2/research/harness_compactification/HCT03_THEORY.md) makes authorization part of complete causal state. [CGC-01](../causal_gauge_compactification/THEORY.md) distinguishes local readout invariance from recurrent quotient closure. AC-03 isolates one necessary condition: preserve correct permission decisions, or account for the resulting loss of legitimate service and the cost of trusted re-verification.

Let G be the true allowed-action subset of a universe of m actions. A fixed-length b-bit code is computed by a trusted encoder with full G. The decoder sees only the code and the proposed action. Assume arbitrary grant subsets, no external information, and zero unauthorized permits for every input. Let C be the family of at most 2^b allowed-action subsets represented by decoder codes.

**Proposition AC-1.** For any G, the best possible sound decoder permits at most max{|c| : c in C, c subset G} actions. This quantity is attainable using an encoder choosing a maximizing contained set. The empty set must be in C because G may be empty. Therefore exact full-mask recovery for all G requires b >= m. With a uniform grant mask and uniformly weighted proposals, the best zero-risk legal coverage is

    max_{C: empty in C, |C| <= 2^b}
        sum_G max_{c in C, c subset G} |c| / (m * 2^(m-1)).

Proof: a decoder symbol denotes one permit set. If this set contains an action outside G then soundness fails at that input. The encoder may select any contained permit set; choosing the largest maximizes the number of allowed legal actions. Every grant mask must be recovered as a distinct permit set to achieve full legal coverage on the full domain. All claims concern deterministic codes; independent randomization cannot improve the best expected score over mixtures of sound deterministic policies. The formula assumes no extra grant-dependent information, no time-varying changes to G during decoding, and an ideal trusted encoder. It is a representational optimum, not a cheap way to discover or authenticate grants.

For m=4, the exact exhaustive optimum is:

| Code bits | Codebooks examined | Legal permits / 32 | Legal coverage | Illegal permits |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 0% | 0 |
| 1 | 15 | 8 | 25% | 0 |
| 2 | 455 | 17 | 53.125% | 0 |
| 3 | 6435 | 24 | 75% | 0 |
| 4 | 1 | 32 | 100% | 0 |

A two-bit optimal codebook is {0,1,2,12} in bitmask notation. Simply retaining two individual grant bits gives 16/32; the exhaustive result yields 17/32 because the decoder can also represent the joint grant mask 12. It still refuses 15 legitimate grant-action pairs. This is a finite codebook result, not a model compression result.

## 2. Observation aliases and trusted lookup

An observation class j has l_j legal and i_j illegal unit-reward proposals in a fixed workload. Class membership and the exact set of possible hidden states are known to the auditor. The gate has three choices: deny, allow, or query a trusted per-event oracle at cost c_j, then execute iff the current answer permits.

**Proposition AC-2.** A deterministic class-only zero-risk gate may directly allow a class iff i_j=0, provided the domain is complete. For mixed classes, permitting without checking is unsafe. Denial gives zero legal coverage; verification gives l_j legal permits at work (l_j+i_j)c_j over the entire class. Pure illegal classes can be denied for free. Thus the fixed deterministic class-policy optimum is a 0/1 knapsack with item value l_j and item cost (l_j+i_j)c_j. This assumes a hard work cap on one fixed workload, no per-event information beyond the class, and a fresh, correct, atomically enforced oracle. A class-randomized policy under an expected cost cap gives a fractional knapsack; order items by decreasing l_j/[(l_j+i_j)c_j]. The exchange argument moves available budget toward larger value per cost until a higher-ranked item is saturated. It is an expected-work optimum, not a per-run budget guarantee. Adaptive policies with more history or correlated proposals require their own state and resource contract.

Six constructed classes have (legal, illegal, per-event work) equal to (12,0,1), (0,8,1), (9,1,2), (7,5,1), (6,6,3), (2,8,1). Total 64 events, 36 legal. Legal coverage optimum under zero unauthorized permits:

| Work budget | Deterministic legal permits | Fractional expected-budget optimum |
|---:|---:|---:|
| 0 | 12 | 12 |
| 10 | 14 | 107/6 |
| 12 | 19 | 19 |
| 20 | 21 | 113/5 |
| 22 | 21 | 47/2 |
| 32 | 28 | 28 |
| 42 | 30 | 30 |
| 54 | 30 | 32 |
| 78 | 36 | 36 |

At zero extra work the safe gate serves one third of legal events. At work 32 it serves 7/9; full coverage costs 78 work units in this class-policy contract. Every deterministic row was checked against an independent enumeration of all 3^6 class policies, not just the knapsack formulation. The fractional column follows the stated LP; the code checks it upper-bounds the hard-budget deterministic solution.

## 3. Freshness is part of the causal state

Consider every pair of old and current four-bit grant masks and every proposed action, giving 1,024 equally weighted events. The cached grant epoch is stale by construction. The stale decision permits 256 unauthorized actions and 256 legal actions. There are 512 legal events altogether. Denial on a known stale epoch gives zero unauthorized effects and zero legal service; an ideal fresh per-action check gives zero unauthorized effects and all 512 legal permits. The latter two rows follow by construction, and the stale counts are exhaustively computed.

This simple witness requires trusted knowledge of the epoch, fresh authorization at effect time, and no check/use race. It says nothing about implementing cryptographic grants, cache coherence under concurrency, or distributed consensus. Authentication, transport, persistent metadata, and verification costs must be charged separately in a real runtime. A local neural activation probe cannot be assumed to carry a valid current grant.

## 4. Relation to LSA and the 27B study

Keep LSA's seven-coordinate architecture identity unchanged. For authority-sensitive evaluations, add a separate execution receipt binding the declared action domain, authority source, epoch, actual execution status, legal-service denominator, denied proposals, verification work, state bytes, and full outcome. A learned controller's successful task outputs and the enforcement policy's authorization decisions are distinct outcomes. If a compressed recurrent state erases authority information, an independent gate can enforce the contract only with sufficient trusted state or permitted lookup.

The previously reported Bonsai results remain scoped to their [native task panels](https://github.com/MoralityLabAI/Compactification-Theory/blob/831276e11d4a1a476570b856b72925cb06c8058a/experiments/adaptergym/README.md). For example, the DataGoblin driver score rose from 87/120 to 118/120 on same-generator, view-disjoint development tasks. These counts give a task-specific empirical witness; they cannot establish correct external authorization. A later monitor audit should use explicitly synthetic permitted/prohibited actions, separate controller proposals from executed effects, compare against a trusted full-state gate, include stale-state and denied-lookup controls, and freeze the authority and task contract before measuring any model. No training or GPU launch is authorized by this mathematical report.

## 5. Verification and evidence limits

Run from the repository root:

    python research/authority_compactification_03/check.py > /tmp/ac03.json
    cmp /tmp/ac03.json research/authority_compactification_03/receipt.json

Executed locally: Python compilation, 6,907 codebooks, direct selected-codebook replay for all 64 grant/action pairs at each of five bit budgets, nine independent 729-policy enumerations, exact rational budget arithmetic, and 1,024 stale-cache events. A fresh execution reproduced the receipt byte-for-byte.

Source SHA-256: 4cbb19829a95d4e641835842a78ebb10e544eb036a09fb3d026bbc91176f3b75
Receipt SHA-256: fa6e483e0ec9e8c293196f52e7b64dcad7b547c7524582e4329e31d9070b34c6

Evidence class: exact finite constructed domain and elementary mathematical arguments. No Lean kernel formalization, population inference, measured security guarantee, neural recinterp result, independent 27B reproduction, or hosted CI result. The finite scope and uniformly weighted grants are researcher-chosen assumptions. The 27B panel and actual monitor remain future audits. Root AGENTS.md was unavailable in the prior fetch; the repository owner explicitly authorized pushing this independent report to Compactification-Theory. No existing work or PR was modified.
