# AC-06: bounded live-state refresh and adaptive continuation sufficiency

2026-12-14. Parent [AC-05](../authority_compactification_05/README.md), commit 662f778c0c81e4212022e810c8f9292ebf8f4028. Evidence: finite deterministic model, elementary mathematical arguments and exact executable enumeration. This study charges retained oracle information against a live memory cap; it extends the stateless independent-event contract of AC-04/05.

## 1. Sequential resource contract

Let S be a finite roster of initial trusted authority states. Each state appears once in the complete panel. At step t a public, predetermined action and time determine a known function g_t:S->{0,1}. The desired decision is g_t(s). All event times, action indices, transition semantics, and the policy code are public and fixed. An initial encoder has full trusted s and stores at most b bits. Thereafter the controller retains only a b-bit code; it has no additional state-dependent history, previous decision log, oracle cache, or side channel. The public step index does not count against the state-dependent bit budget. A fresh ideal oracle, when queried, returns g_t(s) and directly governs that decision. Exact service at every step is required.

We count query work across the whole roster. Code generation, decoder description and computation, authoritative state storage, synchronization, and physical memory are not priced here. The finite optimizer is a mathematical reference, not an efficient deployed algorithm. The transition after the last step is included in the enumeration but has no objective cost.

## 2. Exact dynamic programming (AC-06A)

At each step, the live code induces a partition P of the initial-state roster with at most K=2^b nonempty blocks. For a block B, if g_t is constant, the correct decision is known. Otherwise any exact controller with this information must query on every state in B. Write

    c_t(P) = sum_{B in P} |B| * 1[g_t takes both values on B].

After making the exact decision, the available information is the old code and the known current bit. The refined partition R_t(P) splits each block by g_t, omitting empty pieces. Any legal deterministic next code partition Q is a coarsening of R_t(P), with at most K blocks. Necessity follows because states with identical code and current bit must update identically. Sufficiency follows by assigning a single next code to every constituent refined block in Q. Public time can select a different update map at each step.

Consequently, for a stream of T steps,

    V_T(P)=0,
    V_t(P)=c_t(P)+min_{Q coarsens R_t(P), |Q|<=K} V_(t+1)(Q).

Minimizing V_0 over all initial partitions with at most K blocks gives the exact work optimum. The proof is backward induction; a selected transition chain supplies an attaining policy. An unnecessary query on a constant cell reveals no new information and cannot improve the objective. The argument uses deterministic exact-service controllers; independent randomization cannot improve the mean below the best exact deterministic policy. It does not model a probabilistic oracle or an authority state change outside the registered stream.

Two comparison envelopes:
* Frozen initial code: use the same P at every time, as in AC-05.
* Growing history: retain the full successive split R_t(P), allowing more than K live classes after initialization. This is the optimal cost at that initial bit cap with unrestricted subsequent history, since it preserves every observed bit. The reported peak class count includes the terminal refinement; it is the cost of this representation, not a minimal-bit theorem about the last step.

The history optimum is a lower bound on the fixed-live-state optimum, which is at most the frozen-code optimum. Only the middle and frozen-code columns satisfy the same fixed b-bit cap throughout.

## 3. Closed form for the expiry fixture (AC-06B)

Let n distinct initial timer values be 0,...,n-1. The public steps t=0,...,n-2 ask whether r>t. For an initial code block containing sorted expiry values r_1<...<r_k, the frozen-code cost is k*(r_k-r_1). The growing-history cost is

    sum_{j=1}^k (r_j-r_1) + k-1.

For k=1 both are zero. In the growing-history case a timer that expires before the last possible expiry is queried from r_1 through its expiry, inclusive. The final possible timer needs queries only through r_k-1. This gives the displayed sum, including the k-1 extra expiry observations.

Distinct integer values satisfy r_j-r_1>=j-1 and r_k-r_1>=k-1, with equality for consecutive blocks. Both per-block lower bounds are convex in the integer block size k>=1: k(k-1) and k(k-1)/2+k-1. Splitting a block when another code is available cannot increase either optimum, and balancing sizes minimizes the sum by exchanging one element from a larger to a smaller block when sizes differ by at least two. Consecutive balanced blocks attain both lower bounds. For K dividing n, putting k=n/K yields

    frozen optimum = n*(k-1),
    growing-history optimum = K*(k*(k-1)/2+k-1).

This does not solve the fixed-live-memory dynamic problem in closed form. That problem has the additional constraint that the refined observation history must fit within K live codes after every decision.

## 4. Executed finite results

Timer8 (eight initial states, seven public steps, 56 decisions across the roster):

| Live bits | Frozen code work | Optimal fixed-live-state work | Growing-history work |
|---:|---:|---:|---:|
| 0 | 56 | 56 | 35 |
| 1 | 24 | 20 | 18 |
| 2 | 8 | 8 | 8 |
| 3 | 0 | 0 | 0 |

At one bit, recycling the code using each authoritative answer saves four queries (16.67%) relative to the optimal frozen code. The unrestricted-history policy saves two more, but retains up to eight distinct classes, i.e. three bits in its class-label representation. This is an exact separation between the resource contracts. Relative to AC-05's 42-query current-mask-only encoding on the same timer panel, the optimal one-bit sequential policy saves 22 queries. This comparison changes both initial encoding and update policy. The one-bit fixed-cap witness has query counts 3,3,0,5,4,3,2 across the seven steps. The receipt stores every partition and audits every state trajectory. No claim is made that a learned controller can find or implement this witness reliably.

Two-timer fixture: eight states (a,b) in {0,1} x {0,1,2,3}; at each t=0,1,2 the stream asks first whether a>t and then whether b>t. Complete roster: 48 decisions.

| Live bits | Frozen code work | Optimal fixed-live-state work | Growing-history work |
|---:|---:|---:|---:|
| 0 | 32 | 32 | 26 |
| 1 | 16 | 16 | 16 |
| 2 | 8 | 8 | 8 |
| 3 | 0 | 0 | 0 |

The sequential update offers no strict fixed-budget gain in this fixture. We retain this negative result rather than inferring a universal improvement. The four-state timer also gives equal frozen/fixed costs at every bit budget (12,4,0); its growing-history costs are (9,4,0).

## 5. Verification

The exact JavaScript functions in check.mjs were executed in the tool's V8 isolate; the source file was constructed from those functions and the receipt from the returned result in the same execution. Node invocation has not separately run in this environment. Independent successor enumeration checks all possible candidate next partitions by containment, rather than constructing only the legal coarsenings. It agrees with the primary DP in all three four-state bit-budget cases and the two eight-state one-bit cases, including the selected path and legal transition count.

* Three fixtures and 11 bit-budget optima.
* 17,991,899 legal time-indexed partition transitions examined in the primary DPs (including terminal transitions; counts are not independent statistical samples).
* Five independent successor-enumeration comparisons passed.
* All seven timer closed-form comparisons passed for both frozen and growing-history work.
* All 11 optimum paths replayed over 452 exact decisions, with zero mismatches or illegal permits.

The remote source and receipt contents were fetched from commit 4af772e34619779afd190842afba08076bf9bb3c and compared byte-for-byte with their generated strings. Git blob IDs: source 21ac4e06c59cb54e06140efa66ccada54fa80ef3; receipt 132658d476b74b649c4e15d78395f50b28c27d63.

Reproduction from the repository root:

    node research/authority_compactification_06/check.mjs > /tmp/ac06.json
    cmp /tmp/ac06.json research/authority_compactification_06/receipt.json

## 6. Implications and boundaries

A protected state representation can be judged by the whole continuation contract, including whether it retains new authoritative information after a query. The AC-06 resource accounting distinguishes initial representation width, live width, public observations, and external lookup work. This is useful for evaluating recurrent state sufficiency and for testing independently enforced authorization in bounded synthetic settings. Logs, retrievable history, and externally retained answers must be included in the ledger before any fixed-memory claim.

The fixtures and horizon were chosen for analytical discrimination. The oracle is ideal and atomically supplies the true decision. There is no neural inference, training, GPU use, network service, cryptographic grant implementation, asynchronous behavior, unobserved event, or held-out evaluation. No real security guarantee follows. Root AGENTS.md again returned HTTP 404 at the parent; the repository owner previously authorized this independent research branch. Hosted CI and the prior 27B reproduction remain outstanding.
