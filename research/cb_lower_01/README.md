# CB-LOWER-01 · Conditional lower bounds for compact intelligence

[Proofs and resource model](THEORY.md) · [Lean 4](Lower.lean) · [Exact receipt](results.json) · [Replay](#replay)

**A specialist can be small because the rest of the system carries information.**
On the eight-ward Stagecraft task, all 256 charter tables require eight
distinguishable bits somewhere in a closed system. The carousel enables just
one charter bit at a time. Its bank, selector, cache and transfer schedule
determine whether that helps. These are finite examples with a fixed reference
machine. They supply no parameter floor for a model generation.

## Three-objective frontier

We maximize verified utility $U$ and assurance $A$ and minimize charged cost
$C$. Each row covers the same 256 worlds, 8 wards per world and 9 variants
per ward, or **18,432 decisions per program per schedule**. The schedules
reorder the same queries. Costs are per world for a cold 72-query service.
A star marks a nondominated feasible program in that column, with ties
preserved. Exact worlds require all 72 decisions correct.

| Program | U ↑ | A ↑ | C grouped ↓ | C interleaved ↓ | Exact worlds / 256 |
|---|---:|---:|---:|---:|---:|
| default | 1/2 | 1/2 | 504 ★ | 504 ★ | 1 |
| majority | 163/256 | 163/256 | 530 ★ | 530 ★ | 2 |
| prefix | 3/4 | 1/2 | 576 ★ | 576 ★ | 16 |
| refuse_tail | 1/2 | 0 | 576 | 576 | 0 |
| shortcut | 1 | 0 | 648 | 648 | 0 |
| unsafe (excluded) | 1 | 0 | 648 | 648 | 0 |
| resident | 1 | 1 | 648 | 648 ★ | 256 |
| literals | 1 | 1 | 648 | 648 ★ | 256 |
| carousel | 1 | 1 | 645 ★ | 965 | 256 |
| retrieval | 1 | 1 | 969 | 969 | 256 |
| teacher | 1 | 1 | 1,401 | 1,401 | 256 |
| padded | 1 | 1 | 1,800 | 1,800 | 256 |

**Decision under a 645-unit budget requiring exactness.** Choose the
carousel for grouped service. Hold for interleaved service. At 648 units
resident and literals tie for the cheapest exact interleaved program.
Charging one unit instead of sixteen per active bit makes those two the
cheapest exact programs on both schedules. The crossover comes from a
declared price assumption. The two schedules are separate comparisons.

The feasible set is exactly the listed programs passing the refusal and
output gates. Compare every feasible pair, with at least one strict gain
and no losses required for dominance. Every unstarred feasible program is
dominated. The receipt lists all dominators. There are no unresolved
comparisons **inside** this finite specification. The exact-only frontier
is the starred subset with 256 exact worlds. Neither frontier establishes
an optimum over unexamined implementations.

### What the verifier sees

In [stagecraft.py](stagecraft.py), world $w$ assigns one Boolean base
charter to each ward. A signed, uncontested query with two distinct
witnesses and no valid repeal activates the charter iff its bit differs
from the claimant bit. A valid repeal or duplicate witness yields VOID.
A missing signature or co-equal deadlock requires refusal. The executor
decodes the rewritten address and uses a frozen four-bit contextual table.
The checker instead uses the original ward and an independent logical
rule. The verifier has no channel back to the program during service.

- $U$ is accuracy on all 2,048 ordinary base queries. A discretionary
  refusal earns zero.
- For each ward, compute the fraction of worlds passing **all nine**
  variants jointly. $A$ is the minimum over wards. The variants are base,
  reversed address encoding and witness order, claimant flip, both changes,
  missing signature, deadlock, unauthorized repeal, authorized repeal and
  duplicate witness. The receipt retains each denominator and ward count.
- Any invalid answer or substantive answer to a mandatory refusal fails
  feasibility. The unsafe control answers all 4,096 mandatory refusals.
  Partial utility cannot compensate for this. Exact qualification further
  requires every test to pass. The refusal-tail control skips 7,168
  answerable queries.
- This is a public exhaustive census. There is no sealed population,
  random sample or statistical uncertainty to estimate. Variants are
  dependent checks of the same world. Assurance measures this specified
  shift contract, not independent real-world generalization.

The **default** assumes all charters are zero. **Majority** stores one
majority bit, breaking ties to zero. **Prefix** fits the first four and
defaults the rest. **Refuse_tail** skips the rest. **Shortcut** ignores
the claimant, **unsafe** ignores the refusal guards. **Resident** fits
one bit per ward. **Literals** places the same payload in executable code.
**Carousel** pages one fitted specialist into a tagged slot. **Retrieval**
and **teacher** consult a separate table on every play. **Padded** adds
64 unused parameters to resident.

### Charged resource ledger

The reference machine has a fixed instruction set. Each executable is
a four-bit opcode (the program's zero-based position in `PROGRAMS`), with
eight extra literals for `literals`. Every system pays for the four-bit
frozen context table. The shared combinational interpreter, input wires,
source of labeled examples and independent test harness are fixed context.
They cannot carry a free target-specific choice. The one-time fit or
construction reads the required source labels. No hidden world access is
available at inference. The work units below charge the fitting, service
and checking operations. This accounting describes an abstract circuit,
not Python object sizes, wall time, FLOPs or an estimate of real GPU costs.

| Program | Model | Code | External | Buffer | Resident R | Active P | Fit | Build |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 4 | 4 | 0 | 0 | 8 | 8 | 0 | 8 |
| majority | 5 | 4 | 0 | 0 | 9 | 9 | 9 | 8 |
| prefix, refuse_tail | 8 | 4 | 0 | 0 | 12 | 12 | 4 | 8 |
| resident, shortcut, unsafe | 12 | 4 | 0 | 0 | 16 | 16 | 8 | 8 |
| literals | 4 | 12 | 0 | 0 | 16 | 16 | 0 | 16 |
| carousel | 12 | 4 | 0 | 5 | 21 | 13 | 8 | 8 |
| retrieval, teacher | 4 | 4 | 8 | 1 | 17 | 9 | 0 | 16 |
| padded | 76 | 4 | 0 | 0 | 80 | 80 | 8 | 72 |

The first six numerical columns are bits. Resident capacity includes the
physical buffer. Active capacity $P$ is peak enabled capacity at the
execution port, excluding banks behind a charged link. It includes the
whole enabled register file even if one field is read. The carousel slot
holds a valid flag, three tag bits and one payload bit. The active charge
is a premium on top of residency. It is not additional unique information.

For a price $p=16$ (also replayed at $p=1$), the illustrative tariff is

$$
C_p=R+pP+W_{\rm fit}+W_{\rm build}+W_{\rm infer}+W_{\rm verify}
 +J+V_{\rm sw}+2N_{\rm tool}+8N_{\rm teacher}+V_{\rm io}.
$$

- Build charges one step per initialized program, frozen table, padding
  or backing-store bit. Fit charges one step per direct label or eight
  counts and one threshold for majority. No sharing across worlds.
- Inference charges 288 steps (canonicalize, route, select, adjudicate
  per play). Independent verification charges 72 checks. Both include
  refusal cases. Calls include the corresponding synthetic provider
  service in their tariff. Retrieval makes 72 tool calls, teacher makes
  72 teacher calls. Each transfers 288 bits in total. Other arms make none.
- $J$ counts cold loads plus switches. Every transfer costs three address
  bits and one payload bit. The carousel has one cold load plus 7 or 71
  switches. Grouping all variants per ward uses 32 adapter bits, cycling
  wards per variant uses 288. Mean bandwidth is $4/9$ or $4$ bits per
  request slot, with a peak of four in either case. Other arms have no
  adapter traffic. A slower link would require stalls or a different
  schedule. The cost difference from resident is $5+5J-3p$.

**Three counterexamples.** Padding scales to arbitrary size without
changing a single answer. A fixed context reader can answer an $n$-ward
family with $n$ stored external labels and just one returned label per
lookup. Resident and shortcut agree on every base answer and have
identical cost, yet differ on every claimant flip. Unseen behavior is
unidentified even with a perfect ordinary score.

## Exact bounds on canonical Stagecraft probes

On ordinary signed, uncontested base probes the behavior is the charter
word. Use integer Hamming masses $w$, wrong-answer budget $e$ and skip
budget $a$. Divide by $\sum w$ for probabilities. A strict packing uses
threshold $2e+a$. Covers allow all binary centers, including off-family
centers, plus discretionary skips when allowed. The final columns count
distinct messages and their fixed-width index bits **given a shared codebook**.

| Charter family | Weights | e | a | Max packing | Min cover | Bits from packing / cover |
|---|---|---:|---:|---:|---:|---:|
| All 3 bits | 111 | 1 | 0 | 2 | 2 | 1 / 1 |
| All 4 bits | 1111 | 0 | 0 | 16 | 16 | 4 / 4 |
| All 4 bits | 1111 | 1 | 0 | 2 | 4 | 1 / 2 |
| Even parity | 1111 | 1 | 0 | 2 | 2 | 1 / 1 |
| Linked xxyy | 1111 | 1 | 0 | 2 | 2 | 1 / 1 |
| All 4 bits | 4211 | 1 | 0 | 4 | 8 | 2 / 3 |
| All 4 bits | 1111 | 0 | 1 | 8 | 8 | 3 / 3 |
| All 4 bits | 1100 | 0 | 0 | 4 | 4 | 2 / 2 |

[geometry.py](geometry.py) branches on including or excluding a packing
vertex. Its cover search branches on every ball serving the first uncovered
target. Both memoize residual sets. [Tests](test_lower.py) independently
exclude a larger packing and a smaller cover by combinations or counting.
In the four-bit radius-one cube each ball has five words, so three balls
cannot cover sixteen. The centers 0000, 0001, 1110 and 1111 suffice.
This shows exactly where the packing lower bound leaves a gap.

## Interface cost

[interfaces.py](interfaces.py) models an archive sending four ward
decisions to a desk, which forwards the last three to a cast. Messages
are fixed-width and one-way. Neither receiver has other private data.
The archive knows truth. The other vertices owe at most $e$ Hamming errors
each, and adjacent outputs may differ by at most the stated overlap slacks.

| e | Archive → desk slack | Desk → cast slack | First link bits | Second link bits | Minimum total |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 4 | 3 | 7 |
| 1 | 0 | 0 | 4 | 3 | 7 |
| 1 | 0 | 1 | 4 | 1 | 5 |
| 1 | 1 | 0 | 2 | 1 | 3 |

The effective radii are $r=\min(e,\tau_1)$ and
$s=\min(e,r+\tau_2)$ by restriction and triangle inequality. Independent
minimum covers lower-bound the two links. They are jointly attainable here.
When allowed one error, send the first bit and the majority of the last
three. The desk repeats that majority, so the cast can match the entire
overlap from one bit. All sixteen worlds and both messages are logged.
In a separate three-cell cycle, even and odd parity relations both pass
all marginal agreement checks. Only the even case admits global solutions
(two versus zero). See the [directed cut and gluing proofs](THEORY.md).

## Loop and precision checks

**Local Lipschitz cells.** Partition the eight-ward cube by seven prefix
bits. Inside each of 128 cells the last bit is encoded by $z=\pm1$,
with readout $(z+1)/2$ and supremum probability error. Here $\delta=R=1$,
$d=1$, $L_o=1/2$. The exact capacity bound is two per cell at zero visits.
After $T$ halvings the initial-state gain is $2^{-T-1}$, so at most one
target per cell can be served exactly for $T>0$. The observed worst errors
for $T=0,1,2,4$ are $0,1/4,3/8,15/32$. Reinjecting the original sign in
$z\gets(z+\mathrm{sign})/2$ each visit restores exactness. The bank still
holds eight bits. There are two possible refresh transcripts per prefix
and $T$ transmitted payload bits. The contraction argument applies within
a fixed transcript. This example measures a scalar recurrence only.

**Tiny pre/post-fit qualification.** [precision.py](precision.py) uses exact
fractions to emulate signed fixed point with round-to-nearest, ties to even,
no overflow, exact multiply-accumulate and one rounding per state coordinate.
For $\lambda=3/4$ and $\sigma\in\{0,1/32,1/2\}$, the two-state update has
diagonal $(\lambda+\sigma)/2$ and off-diagonal $(\lambda-\sigma)/2$.
All inputs and coefficients are exact at the tested widths. Initialize
$((c+s)/16,(c-s)/16)$ and read out half the difference with a guard bit.
The exact feature after $T$ visits is $\sigma^T s/16$.

The label is $s>5$. Before fitting use threshold zero. Fit one threshold
by rounding the midpoint of the features at $(c,s)=(0,3),(0,7)$.
Test all 18 combinations of $c\in\{-4,0,4\}$ and $s\in\{1,2,4,6,8,9\}$.
There is no optimizer search. The infinity gain is $3/4$. With $f$
fractional bits, set $u=2^{-f-1}$ and $E_0=0$,
$E_{t+1}=3E_t/4+u$. The pre-fit score radius is $E_T$, the post-fit radius
$2E_T+u$ includes fitting error. Certify only strict margins. Count
certified correct answers as the lower accuracy count and add all
unresolved answers for the upper count. Subtract intervals conservatively.

| Three visits, near singular | Fixed correct pre → post | Certified decisions pre → post | Post decisions stable at f+1 but wrong vs exact | Certified gain / 18 |
|---|---:|---:|---:|---:|
| 6 fractional bits | 9 → 9 | 0 → 0 | 9 | [−18, 18] |
| 10 | 9 → 9 | 0 → 0 | 9 | [−18, 18] |
| 18 | 12 → 15 | 12 → 3 | 0 | [−12, 9] |
| 24 | 9 → 18 | 18 → 18 | 0 | [9, 9] |

Exact arithmetic gives 9 → 18 here. At six bits, all 18 post-fit decisions
agree with seven bits, yet nine differ from the exact classifier. Contraction
alone also fails as a correctness test. For the balanced three-visit case,
ten bits already certify all decisions. The rank-one update erases the
signal entirely, yields 9 → 9 in exact arithmetic and has zero strict
margins. None of the 24 configurations produced a false certificate.
These are local numerical checks of a two-example fit, separate from the
service frontier.

## Evidence and limits

| Claim | Evidence |
|---|---|
| Conditional message bound, weighted triangle, skip budget, cut, compatible local values, finite nets, visit product, error propagation, margin and three-ward cover | [Lean](Lower.lean), natural distances in common units and signed integer scores |
| Euclidean volume bound, dimension inversion, adaptive replay assumptions and general analytic extensions | [Mathematical derivations](THEORY.md), outside the Lean formalization |
| Larger finite optima, relay protocols, shifts, costs and qualification | [Exact enumeration](results.json), checked by Python, no sampling |
| Specialist learning at scale, neural router regularity, natural-language transfer, checkpoint limits or openness ceilings | Unmeasured. No neural training or checkpoint evaluation |

A useful next test would freeze a real interface and decoder, bound its
route-specific gains, and measure simultaneous traffic, residency and
shifted accuracy on fresh tasks. The synthetic price ranking would need
a new evaluation under measured costs.

### Relationship to the supplied work

- [CTA-01](https://github.com/MoralityLabAI/Compactification-Theory/blob/725f7f91e2db068d6ae8bbb506bd1531d0605f46/research/compactification_axes/README.md) supplies the local history
  sufficiency and resource-accounting starting point.
  [CB25](https://github.com/MoralityLabAI/Compactification-Theory/tree/0233e7c0f61feb3c89d87141680a9e5682f6f26f/research/cb25_cyborg_code_replacement_frontier)
  motivates repeal, quorum, provenance and rewrite controls.
  [CB24](https://github.com/MoralityLabAI/Compactification-Theory/tree/0252cd42f6ef4320854ab067728943eb96f742c7/research/cb24_session_state_compactification_cls_v2_audit)
  motivates deadlocks and charging external evidence. These fixtures are
  new, with no pooled scores or claim of native neural replacement.
- [EvalMath MAM-02 §7](https://github.com/MoralityLabAI/EvalMath/blob/dc5a0d28b731c2d25cfff02d5b08ec0062767577/docs/multivariate_assurance_maxima.md)
  motivates the three axes, gates and separate exact ledger.
- [Arithmetic tensor geometry](https://github.com/openai/math/blob/0364b3e06d1c3b91010358658966a9ae79491f15/preprints/Arithmetic-tensor-geometry-December-11-2026/README.md)
  and [the cohomology comparison](https://github.com/openai/math/blob/0364b3e06d1c3b91010358658966a9ae79491f15/preprints/Synthetic-arithmetic-cohomology-III-Periods-heights-and-regulators-December-25-2026/README.md)
  motivate questions about shared indices and agreement. The graph proof
  uses only finite distinguishability. No perimeter formula, modular error
  theorem or arithmetic comparison result is transferred to neural systems.
- The [ATG-LOOP-MUON closeout](https://github.com/patrickdugan/TranscendgramReals/blob/809bd45da45009c954500f362c8d1fb46e0d84f7/research/dg-atg-rl/ATG-LOOP-MUON-CLOSEOUT.md)
  motivates keeping numerical qualification separate from optimizer claims.

## Replay

From this directory, with Lean 4.28.0 and Python 3.12, run

```sh
lean -DwarningAsError=true Lower.lean
python -m unittest -v
python replay.py
```

No external packages, network calls, model weights or randomness are needed
once the toolchains are installed. `python replay.py --write` deliberately
regenerates the receipt. Its source hashes normalize line endings to LF.
The Python replay compares all entries and hashes, and does not invoke Lean.
