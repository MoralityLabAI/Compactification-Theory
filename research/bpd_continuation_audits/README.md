# How much of a loop must an auditor remember?

Two exercises in compactification theory · 20 December 2026

[CPU follow-up and the eight-bit autonomous bound](PILOT.md)

When two runs look identical to a monitor, how far into their future can the monitor still predict what each will do? The second exercise takes the resulting memory bound across several concurrent tasks. A small log with uncertain timestamps lets you put bounds on when four tasks could have run together.

[Worked solutions](SOLUTIONS.md) · [Exact checks](audit.py) · [Results](receipt.json) · [Replay](#replay)

## A. What survives a loop boundary?

BPD's [five-state example](https://github.com/MoralityLabAI/BPD/blob/f0b81303995b429b9d60b3f73bf88cec59145df2/v2/tests/test_finite.py) gives an exact version of the observation problem behind the vertical steganography hypothesis. A loop applies $F$ once per visit. A monitor sees the complete readout $R$ for this toy task.

| State $x$ | $p$ | $q$ | $r$ | $s$ | $t$ |
|---|---:|---:|---:|---:|---:|
| $F(x)$ | $r$ | $s$ | $r$ | $t$ | $t$ |
| $R(x)$ | 0 | 0 | 0 | 0 | 1 |

Let $C_H(x)=(R(x),R(Fx),\ldots,R(F^H x))$. Group states by equality of $C_H$. In a system with several permitted actions, the target would list each readout under every permitted word of length at most $H$, in a fixed order.

1. **Find the first split.** Compute the partitions through $H=3$. Find two states that agree through the next visit yet differ at the following one. Which partition first allows a well-defined transition from a class back into that same partition? Could a plateau in the number of bits needed to name a class certify this?
2. **Price an audit.** A trusted recorder sees $x$ and keeps a fixed number $b$ of extra bits. The auditor gets that report and the prefix $Y=C_j(x)$ for free, with $0\le j\le H$. Both know $F$ and $R$. The auditor must return the whole $C_H(x)$ with no further queries. Prove the optimal width using the number of distinct targets within each prefix. Set $H=2$ and compare deciding now with waiting one visit.
3. **Allow mistakes.** Suppose the five initial states are equally likely. At $j=0,H=2$, compute the best probability of getting the entire trace right at each width from zero through two. Generalize to an arbitrary finite prior.
4. **Test what a probe can establish.** A fair task bit $X$ is copied into a recurrent variable $Z$. One system later reports $Z$. Another reads $X$ again. Prove that even a perfect probe of $Z$ on ordinary runs cannot tell which rule the system uses. Which crossed observations would separate the rules in this toy model? What further evidence would a claim of deliberate concealment require?

## B. How soon can four workers handle independent histories?

For this exercise a worker is a labeled task context capable of returning its own correct continuation by a fixed deadline, while all other assigned contexts do the same. The observer must keep track of which response belongs to which task. A single shared model may serve multiple contexts.

Fix current readout zero and label the distinct two-visit futures from A by $0,1,2$. From here on sample **uniformly over labels**. Initial states that give the same label count once. The observer gets a single fixed-width report covering all the labeled tasks. Any information about the assigned labels that remains available at decision time counts toward that budget. The public clock and frozen weights are independent of those assignments.

1. **Count the joint possibilities.** Find the exact audit width when all four workers have the same label. How does it change if every four-tuple is possible? Generalize to $n$ workers, each with $m$ labels. What fraction of equally likely four-tuples can a six-bit report get entirely right in the full case?
2. **Challenge the independence test.** Can every one of the six pairs have the same uniform distribution as in the full case while only nine four-tuples occur? Prove that nine is minimal under these pair constraints. Suppose a fair coin selects the nine-row or full panel, then a row is drawn uniformly from that panel. How accurately can an auditor identify the selected panel from one fixed pair of coordinates? What if the auditor gets the whole row?
3. **Recover timing bounds.** The following invented log describes workers that passed the joint workload under a common frozen backend. Every subset that counts as ready can serve its tasks concurrently. A worker becomes ready at some integer tick in its inclusive interval and remains ready until the listed retirement tick, which is excluded. The clock starts at the auditor's run start. All combinations of ready times in the stated ranges are possible. The size column measures peak private memory in arbitrary units per context.

| Worker | Ready interval | Retires at | Private units |
|---|---:|---:|---:|
| A | 1 to 2 | 9 | 2 |
| B | 2 to 4 | 12 | 3 |
| C | 4 to 5 | 12 | 2 |
| D | 6 to 8 | 13 | 4 |
| E | 8 to 10 | 12 | 1 |

For each private cap $s\in\{2,3,4\}$, find the earliest tick at which four eligible workers could overlap and the earliest tick at which every compatible log guarantees four. Invert the question at tick eight. How small can the per-worker cap be if the auditor requires a guarantee? Show what goes wrong if one counts starts without tracking retirements.

**4. Connect the clocks to the bits.** At private cap four, when can the auditor first guarantee both concurrent service and an exact record of all four futures? Try a six-bit report and a seven-bit report. Explain why a model's intelligence and the finite transition table alone leave its elapsed time and weight size undetermined.

## Replay

Run these commands from this directory with Python 3.10 or later. Only the standard library is used.

~~~sh
python3 -B -S -m unittest -v
python3 -I -B audit.py | cmp - receipt.json
sha256sum -c SHA256SUMS
~~~

For an optional independent comparison, set `BPD_ROOT` to a clean local checkout of [BPD at f0b8130](https://github.com/MoralityLabAI/BPD/tree/f0b81303995b429b9d60b3f73bf88cec59145df2) and run the following from the same directory.

~~~sh
python3 -B -S check_bpd.py "$BPD_ROOT"
(cd "$BPD_ROOT" && python3 -B -S -m unittest discover -s v2/tests -v)
~~~

The [comparison](check_bpd.py) pins the SHA-256 digests of the four source files it uses. The fixture and clock table in [audit.py](audit.py) are the complete inputs to the standalone exercise. [Tests](test_audit.py) enumerate candidate reports for A and independently intersect all four-worker subsets for B. The machine-readable results use null for an unreachable time. No probability law is assigned to the schedules.

Local replay used CPython 3.12.16 on Linux. All 11 exercise tests and 11 BPD source tests passed. The BPD comparison matched all 13 partitions and 65 state readouts through horizon twelve. The JSON replay matched byte for byte. The scope is exact finite mathematics and synthetic timestamps. No neural training, GPU workloads, deployment traces or protected evaluation data entered the checks.

## Formal proof

[ContinuationAudit.lean](ContinuationAudit.lean) proves the general injection bound and the exact widths in exercise A. It also proves that the horizon-two classes suffice at every later visit in this fixture. Replay with `lean -DwarningAsError=true ContinuationAudit.lean` using Lean 4.35.0. The source only imports Init.
