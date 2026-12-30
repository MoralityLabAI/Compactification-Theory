# CB26-MOL-BLC: BLC-Guided Mixture-of-Loops Decomposition on Compactification Bench with Parameter-Compactness Z-Axis

Self-contained CPU-only (`0 MiB` GPU VRAM, `$0.00` compute) experiment suite applying **BLC (`BLC-14..24`)**, **`BEHOLDER-HIVE-01/02` (`BiBAE_Positron`)**, and **Compactification Bench (`CB22..CB26`)** to **Mixture of Loops (`MoLT`)** across **Stagecraft**, **Sudoku**, **ARC-2 (`ARC-AGI-2`)**, and **ARC-3 (`ARC-AGI-3`)**, driven live by **`PrimeIntellect/INTELLECT-4-free`** and benchmarked along an explicit **Parameter Compactness Z-Axis ($Z_{\text{param}} = P(m_0)/P(m) \in [1\times, 16\times]$)** paired with canonical `zstd -19` MDL accounting ($Z_{\text{MDL}}$).

## Key Documents
- [`VERDICT.md`](VERDICT.md) — Claim-local non-compensatory verdict, headline 4-domain 3D Z-axis table, and honest banked negatives.
- [`REPORT.md`](REPORT.md) — Complete experimental report, embedded 3D Z-axis frontier & BLC decomposition plots, `MOLT-GOBLIN-03` architecture ladder, `INTELLECT-4` closed-loop campaign audit, and official `ARC-AGI-2` live audit.
- [`THEORY_NOTE.md`](THEORY_NOTE.md) — BLC forward–backward module decomposition theorem, exact per-head coupled SVD / folded `RMSNorm` invariance, `NK-GDL-01` & Z-axis code-smuggling counterexamples, and 3D $(X, Y, Z)$ frontier formalism.
- [`../../environments/compactification_bench/compactification_bench/cb26_zaxis_frontier.py`](../../environments/compactification_bench/compactification_bench/cb26_zaxis_frontier.py) — Reusable Compactification Bench 3D Z-axis Pareto, Hypervolume, $\text{AUC}_Z$, and Collapse Knee $Z^*$ module.

## Code & Sealed Receipts
- `domains.py` — Four leak-free domain suites (`stagecraft`, `sudoku`, `arc2`, `arc3`), independent exact verifiers, live interactive `ARC-AGI-3` `FrameData`/`GameAction`/`RHAE` engine, and label-free BLC backward-constraint loss operators (`0` sealed reserve collisions).
- `mol_architecture.py` — PyTorch `MoLNet` (`B_hrm`, `C_mix`, `J_sequential`, `D_tied`, `A_single`) and physically-excised `CompactMoLNet` (zero hidden weights, linear LoRA BLC adapters, `PassClockCalibrator`).
- `mol_blc_decomp.py` — BLC forward/backward module saliency & causal ablation decomposition, `BiBAE_Positron` vs `SAE_topk`/`PCA` dark-fiber codec & `BEHOLDER-HIVE-01` shard exporter, exact per-head coupled QK/OV SVD + folded `RMSNorm` zero-SGD/calibrated compactifier, and `zstd -19`-billed Track-B BLC symbolic guard.
- `intellect4_driver.py` — Live `PrimeIntellect/INTELLECT-4-free` closed-loop CompactBench driver & official `arcprize/ARC-AGI-2` task auditor (`PRIME_API_KEY` read in memory only, never logged or committed).
- `evalmath_cb26_gate.py` & unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`).
- `receipts/cb26_mol_blc_zaxis_benchmark.json`, `receipts/intellect4_driver_campaign.json`, `receipts/evalmath_cb26_qualification.json`, `receipts/hive_shards/{stagecraft,sudoku,arc2,arc3}/`, `fixtures/arc2_official_public.json`, `plots/*.png`, and `SHA256SUMS.txt`.

## Verification
```bash
PYTHONPATH=environments/compactification_bench pytest environments/compactification_bench/tests/test_cb26_zaxis_frontier.py environments/compactification_bench/tests/test_cb25_fixtures_and_frontier.py -v
PYTHONPATH=environments/compactification_bench:research/cb26_mol_blc_compactification python -m unittest -v research/cb26_mol_blc_compactification/test_cb26_mol_blc.py
python research/cb26_mol_blc_compactification/generate_manifest.py
```
