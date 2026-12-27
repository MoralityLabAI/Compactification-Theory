# Stagecraft · Theatrical Spool-Gate Constraint Lattice (`STAGECRAFT-01`)

> *"Sudoku for theater kids"* — an exact finite-domain theatrical constraint storyworld where the answer is a coherent multi-scene stage production (cast blocking, entrances/exits, props, costume turnarounds, spoken cues, character epistemic knowledge, and causal precedence), rendered from an exact hidden constraint graph and verified by an independent oracle under **`MAM-02`**.

## Core Architecture: Spool Gates as Theatrical Sudoku Boxes

Every Stagecraft production is parameterized along **four independent structural knobs** plus an **ambiguity axis**:

| Knob | Meaning | Control Mechanism |
|---|---|---|
| **`G`** | Spool gates (`4..8`, flagship `6`) | Theatrical scene-bundle boxes governing complete multi-scene trajectories |
| **`T`** | Narrative turn depth between gates (`1..4`, flagship `2`) | Inter-gate backstage turns controlling wardrobe turnaround & wing transit windows |
| **`K`** | Grab-bag domain size `|D_g|` (`3..5`, flagship `4`) | Finite candidate encounter bundles (`Takes A–D`) per spool gate |
| **`W`** | **Constraint graph width** (`1, 2, 3, 4`) | **Exact primal treewidth** controlled **independently** of `(G, T, K)` via sparse arc-consistent quasigroup hyperedges (verified by Held-Karp exact treewidth DP) |
| **Ambiguity** | `unique` (`=1`), `multi` (`2..8`), `unsat` (`=0`) | Exact solution count verified by independent exhaustive oracle (`unsat` at `W >= 2` stays 100% locally GAC-consistent so naive local checks fail!) |

### Distinct Story Structures (Train vs Fresh-World Transfer — Never Actor Renaming)

| Structure ID | Split | Production Title & Genre | Constraint Graph Topology Family |
|---|---|---|---|
| `venetian_clockwork` | `train` | *The Masque of the Glass Clockwork* (Venetian Masquerade Farce) | `cyclic_disguise_ring` (overlapping sequential `W+1` cliques) |
| `jacobean_alchemist` | `train` | *The Alchemist's Rehearsal* (Jacobean Court Tragedy) | `epistemic_cascade_dag` (root-anchored long-range secret propagation `k`-tree) |
| `red_proscenium` | `fresh_transfer` | *Midnight at the Red Proscenium* (1920s Backstage Whodunit) | `pivot_star_alibi_web` (hub-and-spoke star pivoted on central murder gate) |
| `automaton_promptbook` | `fresh_transfer` | *The Automaton's Promptbook* (Constructivist Sci-Fi Theater) | `bipartite_cuesync_hypergraph` (interleaved even/odd cross-act hypergraph) |

## Independent Width-Scaling Proof (`Fixed G=6, T=2, K=4`, `stagecraft_mam02_receipt.json`)

All solvers below are explicitly labeled **`algorithmic_reference_baseline_not_neural`** (no neural claims). At fixed `G=6, T=2, K=4`, raising primal treewidth `W` from `1 -> 2 -> 3 -> 4` scales `BLC`'s search frontier by **`~4×` per width unit (`2.06 -> 20.0 -> 83.5 -> 340.0` backtracks)** while pure monotone `LDT` (GAC/AC-3) succeeds on `W=1` (`71.9%`, `100%` on `unique` & `unsat`) and stalls on `W >= 2` (`24.0/24` surviving candidates):

| Width `W` | Exact Treewidth | GAC Open | `SHORTCUT` | `TRM` | `LDT` | `EBR` | `BLC` Hard-Floor | `BLC` Backtracks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W1`** | `1` | `6.66 / 24` | `0.0%` | `15.6%` | `71.9%` | `21.9%` | **`100.0%`** | `2.06` |
| **`W2`** | `2` | `24.0 / 24` | `0.0%` | `9.4%` | `0.0%` | `12.5%` | **`100.0%`** | `20.00` |
| **`W3`** | `3` | `24.0 / 24` | `0.0%` | `6.3%` | `0.0%` | `6.3%` | **`100.0%`** | `83.50` |
| **`W4`** | `4` | `24.0 / 24` | `0.0%` | `0.0%` | `0.0%` | `9.4%` | **`100.0%`** | `340.00` |

## MAM-02 Scorecard (Exact Constraint Satisfaction as Strict Hard Floor)

| Solver (`algorithmic_reference_baseline_not_neural`) | Train Hard-Floor | Fresh-Structure Transfer | Verified Quality | Mid-Show Repair | Min-Edit Opt | **MAM-02 Composite** |
|---|---:|---:|---:|---:|---:|---:|
| **`BLC_hybrid_lattice_controller`** | **100.0%** | **100.0%** | **0.8713** | **100.0%** | **100.0%** | **0.9550** |
| `LDT_lattice_deduction` | 0.0% | 0.0% | 0.0000 | 90.6% | 86.4% | 0.2719 |
| `TRM_recursive_heuristic` | 8.3% | 4.2% | 0.0329 | 59.4% | 81.8% | 0.2042 |
| `EBR_energy_descent` | 10.4% | 6.3% | 0.0498 | 50.0% | 50.0% | 0.1893 |
| `SHORTCUT_first_candidate` | 0.0% | 0.0% | 0.0000 | 3.1% | 4.6% | 0.0094 |

## Playable SweepWeave 0.1.9 Storyworld & Interactive Studio

- **Playable Storyworld ([storyworld.json](storyworld.json))**: Compiled from a verified `W=3, G=6, T=2, K=4, unique` production (*The Masque of the Glass Clockwork*), with **48 encounters**, **9 spools** (6 Spool Gates + Act II Counterfactual Disruption + Curtain Call), **6 characters** (`72` 3-layer vars, `1,680` `pValue` refs, `432` `p2Value` refs), **`0` SweepWeave validator errors**, **`28/28` quality gate checks**, and **`0/200` dead ends**.
- **Interactive Studio ([index.html](index.html))**:
  1. **Playable Promptbook**: Velvet-and-Brass Proscenium `<canvas>` blocking stage + SweepWeave 0.1.9 runtime + live epistemic inspector.
  2. **Spool-Gate Lattice Workbench**: 12 curated interactive puzzles (`W=1..4`, `unique`/`multi`/`unsat`, all 4 story structures) with live JS **LDT Deduction (GAC)**, **Independent Oracle Verification**, **Certify UNSAT**, **Auto-Solve (BLC)**, and **Mid-Show Counterfactual Disruption** repair mode.
  3. **MAM-02 & Width-Scaling Lab**: Live scorecard & width-frontier tables.

## Reproduce & Verify

```bash
# 1. Run Stagecraft CSP lattice engine, MAM-02 benchmark & 12-puzzle interactive bundle
PYTHONIOENCODING=utf-8 python storyworlds/stagecraft/stagecraft_engine.py

# 2. Compile & validate SweepWeave 0.1.9 Stagecraft storyworld (0 errors, 28/28 quality gate, 0/200 dead ends)
PYTHONIOENCODING=utf-8 python storyworlds/stagecraft/build_stagecraft_storyworld.py

# 3. Run full 8-test Stagecraft acceptance suite
PYTHONIOENCODING=utf-8 python -m unittest discover -s storyworlds/stagecraft/tests -p "test_*.py" -v

# 4. Launch interactive studio & browser selftest
python -m http.server 8765
# Studio:   http://127.0.0.1:8765/storyworlds/stagecraft/
# Selftest: http://127.0.0.1:8765/storyworlds/stagecraft/stagecraft_selftest.html
```
