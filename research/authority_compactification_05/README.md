# AC-05: temporal authority sufficiency and exact refresh cost

2026-12-14. Continuation of [AC-04](../authority_compactification_04/README.md), parent 0e7091687840dc4378744d802c0ab2b1c190297f. Evidence: deterministic finite transition systems and exhaustive CPU reference, with a standard finite-state minimization argument.

## 1. Scope

A current permit mask can omit information required to decide future grants after an externally governed event. The relevant representation is a quotient of trusted authority state with respect to a declared continuation interface. This is a finite-state version of the HCT continuation calculus and the LSA distinction between an instantaneous observer and recurrent closure.

Let S be a finite authority state space, E a finite alphabet of public external events, T_e:S->S the declared total deterministic transitions, and G:S->{0,1}^m the current legal-action mask. All states and transitions are trusted model inputs for this mathematical study. An encoder can access the full initial authority state. Future event words are known, and no unmodeled authority changes occur. An oracle, if used, supplies the exact current grant decision at execution time.

## 2. Minimal continuation quotient (AC-05A)

Define s ~_h t iff G(T_w(s))=G(T_w(t)) for every event word w of length at most h, including the empty word. Let P_h be its partition.

P_0 groups equal current grant masks. To compute P_(h+1), group by the tuple consisting of G(s) and the P_h class of T_e(s) for every e in E. The equality with the word definition follows by splitting each nonempty word into its first event and remaining suffix. This is a refinement sequence because the word roster grows. Every strict refinement increases the number of blocks, so there are at most |S|-|P_0| strict rounds. At the first fixed point, P_* is stable under all declared transitions and equals the equivalence relation for every finite word.

Any exact deterministic online encoding without external queries must distinguish every pair separated by a future grant word: the same initial code and identical public events cannot yield different outputs. Conversely the quotient class label has a well-defined transition and output and is sufficient by induction. The smallest fixed-length code for exact service therefore needs ceil(log2 |P_*|) bits. For bounded-horizon initial encodings with known future event word and no query, replace P_* by P_h; this does not itself supply a time-homogeneous online transition for a truncated quotient. Encoder, decoder and external event descriptions are fixed and not charged as mutable state bits.

These are standard Moore-machine partition refinement facts, applied to the authority observer. The result is not a neural interpretability or production authorization theorem.

## 3. Exact finite tests

Three eight-state fixtures:

* timer8: remaining ticks r=0,...,7; the one grant is positive iff r>0. Events are a decrement clipped at zero and identity.
* two_timers: independent remaining tick values a=0,1 and b=0,...,3; two grant bits indicate positivity. Events decrement both timers or leave both unchanged.
* irrelevant_flag: timer r=0,...,3 and a bookkeeping bit f; the grant depends on r. Events decrement the timer or toggle f.

| Fixture | Current classes | Classes through refinement | Final classes | Exact online bits |
|---|---:|---|---:|---:|
| timer8 | 2 | 2,3,4,5,6,7,8 | 8 | 3 |
| two_timers | 4 | 4,6,8 | 8 | 3 |
| irrelevant_flag | 2 | 2,3,4 | 4 | 2 |

The flag is eliminated exactly, with the timer retained. Every possible partition of each eight-state domain was independently tested for output constancy and successor closure (4,140 per fixture, 12,420 total). Valid partitions number 1,1,5 respectively. Each valid partition refines the stable quotient, and the minimum class count agrees. Direct event-word enumeration through one horizon beyond the stable partition agrees with all 16 partition checks; 40 stable block/event closure checks pass.

## 4. Cost of trusted refresh (AC-05B)

Fix a complete panel of independent events (initial state s, time t, action i), with t=0,...,H public ticks and uniform event weights. An initial code is chosen before t and i. Decoder has only the code, t and i. Prior query answers are unavailable; the code is not updated from them. Each ambiguous cell (one code block, time, action) requires a fresh one-bit query for every event in that cell if full service is demanded. If the cell is constant, its permit or deny decision is already determined. Thus the exact minimum query work for a given partition is the sum of block sizes over all mixed cells. A fresh ideal query returns the correct grant, so the bound is attained. Optimize over partitions with at most 2^b blocks. This is a complete-roster work measure; it is not a rate estimate for a live service or for sequential caching of oracle responses.

For timer8:

| Horizon H | Panel events | Current-mask-only work | Optimal 1-bit work | Optimal 2-bit work | Optimal 3-bit work |
|---:|---:|---:|---:|---:|---:|
| 0 | 8 | 0 | 0 | 0 | 0 |
| 1 | 16 | 7 | 2 | 0 | 0 |
| 2 | 24 | 14 | 6 | 0 | 0 |
| 3 | 32 | 21 | 11 | 2 | 0 |
| 4 | 40 | 28 | 16 | 4 | 0 |
| 5 | 48 | 35 | 20 | 6 | 0 |
| 6 | 56 | 42 | 24 | 8 | 0 |

At H=6, current-mask-only representation uses one bit and 42 queries. An optimal one-bit code reduces that to 24 queries. With two bits, pairing adjacent expiry values achieves eight queries. Three bits preserve the whole continuation without refresh. The fixed current-mask comparator uses only its original mask even when more bits would be available.

For two_timers:

| Horizon H | Panel events | Current-mask-only work (2 bits) | Optimal 2-bit work | Optimal 3-bit work |
|---:|---:|---:|---:|---:|
| 0 | 16 | 0 | 0 | 0 |
| 1 | 32 | 6 | 4 | 0 |
| 2 | 48 | 12 | 8 | 0 |

All 4,140 initial partitions were evaluated independently at each of the ten panel horizons (41,400 partition-panel cost evaluations). Forty optimal code-budget witnesses were replayed by an independent direct decision routine over 1,280 complete panel events. Every replay exactly matched the true grant at the declared execution time. Every selected cost is the optimum within this finite initial-code grammar. Different horizons can select different encoders.

## 5. Relation to compact recurrent research

AC-03/04 measured the information and verification trade-off for an instantaneous grant. AC-05 separates the bits needed for an instantaneous readout from the bits needed for the entire declared future. An exact current readout, a rank test, or a good supervised probe is insufficient evidence for state sufficiency across recurrence. For a finite trusted observer, quotient closure can be checked exhaustively. Learned latent dynamics require separate intervention evidence and independently validated authority outside the model.

The original LSA/Compactification discussion includes broad compact-model capability and deployment scenarios. This study addresses only the authorization-preservation component. The fixtures assume ideal transitions and queries, no clock uncertainty, unobserved events, revocation races, service failures, cryptography or dynamic authority-domain extensions. They are constructed examples rather than representative deployment samples. The code contains no real system integration or model execution. No GPU, neural training, network deployment, protected evaluation or Lean proof was run. A later study must account for event synchronization, freshness and trusted execution separately before a real security guarantee could be considered.

## 6. Reproduction

    python -m py_compile research/authority_compactification_05/check.py
    python research/authority_compactification_05/check.py > /tmp/ac05.json
    cmp /tmp/ac05.json research/authority_compactification_05/receipt.json

Executed locally in a CPU container: initial refinement iteration failed its bound assertion because the current partition was not advanced. This defect was corrected before final calculation. Compilation, complete enumeration and a second byte-identical replay passed. Source SHA-256 75cb8e7dd509be8b97356439423b577983096e47dac4dc00511dbbd0c0e3e60b. Receipt SHA-256 0362c590a88753b7618dc5bda40fe9143c6ed2d639a987ee4143df97b45edafd. Root AGENTS.md returned HTTP 404 at the parent; repository owner previously authorized pushing this independent work. No upstream suite or hosted CI run is claimed.
