# Four concurrent histories on a learned finite recurrence

20 December 2026 · CPU experiment and exact automaton argument · [Prior exercises](README.md)

A recorder in exercise B can identify 81 initial assignments with seven bits. Can the same seven bits run the task autonomously when the loop gets no clock? For four independent contexts, **eight bits are necessary and sufficient**. The timing exercise in the original sheet used invented timestamps. Here the recurrent cell runs on the CPU and a monotonic clock measures the time to return all four traces.

## The extra bit

Merge $p,r$ into state 0 and number $q,s,t$ as 1, 2 and 3. The update on those four states is $(0,2,3,3)$ and only state 3 reads out as one. Each state has its own trace through the next two visits. Outputs are ordered by context.

The initial tuples for $n$ contexts fill $\{0,1,2\}^n$. After one visit they fill $\{0,2,3\}^n$. Further visits stay in the second set. Their intersection has $2^n$ members. The total number of distinct required continuations at reachable visit boundaries is therefore

$$
K_n=2\cdot3^n-2^n.
$$

Any two distinct tuples differ in some coordinate. The three successive readouts in that coordinate distinguish them. Equal internal states would have identical future observations under the same fixed update rule. This proves the lower bound for an indefinitely reusable autonomous cell with no reread of earlier outputs or inputs and no external phase information. Keeping the current tuple attains the state count, since the union is closed. For four contexts $K_4=146$, so seven bits can cover the initial panel yet cannot handle the whole recurrence. A four-coordinate representation of two bits each meets the eight-bit bound, using 146 of its 256 codewords. With identical histories the reachable set has four tuples, so the exact minimum falls to two bits. A free phase clock changes the contract.

## Measured cell

[The trainer](pilot.py) samples a dense integer matrix of 24 rows acting on four signed input bits. A ReLU layer feeds five threshold heads. A deterministic perceptron rule fits the heads to all 16 states using the two low bits for the task label. The two high bits vary over the entire training table. The supervised successor is canonical, so erasing those high bits is part of the training target. All eight fixed seeds (0 through 7) fit the full truth table in three to six epochs. The cell has 245 integer coefficients including biases, or 980 bytes serialized at 32 bits each. Python uses additional space for objects and scratch work.

At every visit the same weights run again on each context. The only persistent input to the next visit is a packed integer. A mask selects one through four bits per context and applies to the initial state and every update. Logical state width is distinct from the size of a Python integer. The controller holds the benchmark labels separately for scoring. It never supplies them to the cell after initialization. The shared-history control has a known equality constraint and computes one response that it repeats in all four positions.

| Bits per stored context | Joint hits per seed on all assignments | Joint hits per seed on identical assignments | Full panel, µs per trial | Identical panel, µs per trial |
|---:|---:|---:|---:|---:|
| 1 | 1/81 | 1/3 | 216.805 | 53.217 |
| 2 | 81/81 | 3/3 | 212.906 | 55.254 |
| 3 | 81/81 | 3/3 | 213.116 | 54.595 |
| 4 | 81/81 | 3/3 | 216.898 | 54.812 |

The test checks every reachable tuple under the eight-bit implementation for all eight seeds. Its transition and current output agree exactly with the specified automaton. Induction then establishes all later outputs for those transitions, within the reference integer semantics. At width one the failure matters even though that setting returns a response on every trial.

## Timing and interpretation

[Recorded observations](timing.json) contain 1,024 blocks of 81 trials. Each trial executes three visits and checks the ordered four-output trace against an independent target. Each seed uses 16 shuffled rounds. The identical panel repeats its three assignments 27 times to match the trial count. The table gives medians of block averages. At two bits the full panel has an interquartile range of 206.543 to 226.823 µs per trial. For the identical control it is 52.076 to 60.174 µs.

The four logical contexts are updated serially within each synchronous visit on one CPU process. Times exclude fitting, input preparation and startup. The experiment measures steady-state verified service. It supplies no measurement of process creation or autonomous deployment. At two, three and four bits the cell performs the same arithmetic, with overlapping timing ranges. These runs supply no evidence for a speed benefit from narrowing the stored state alone. The shared control performs one quarter as many cell calls by construction.

Every row was used for supervised fitting. These are finite correctness checks. There is no held-out generalization estimate. A growth rate for a real service would require separate authorized measurements of readiness and retirement under concurrent load.

## Replay

Use CPython 3.12 on Linux. No extra packages are required. The local run used 3.12.16. Run in this folder.

~~~sh
python3 -I -B pilot.py | cmp - pilot.json
python3 -S -B -m unittest -v
python3 -S -B timing.py > /tmp/bpd-new-times.json
sha256sum -c SHA256SUMS
~~~

The tests recompute every timing summary from the archived raw rows. A new timing run varies with host load. [Exact outputs](pilot.json) include all seeds and signed 32-bit weight digests. [The Lean source](ContinuationAudit.lean) covers the observer bound and the five-state example. The product count above has a written proof and independent exhaustive Python checks.
