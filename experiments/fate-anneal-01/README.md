# FATE-ANNEAL-01 — Compositional Extrapolation & Annealed Supervision on RTX 3050

Reproducible research harness evaluating compositional depth/width extrapolation and QUBO-annealed supervision selection across frozen and adapter-tuned **Stock Qwen3.5-0.8B** (`Q0`, 24v), **flat-loop Q1** (`P4 A4^4 B4^2 M4^2 C8`, 44v), and **nested-loop Q2** (`P4 ((A4)^2 B4 M4)^2 C8`, 44v).

## Pinned Sources & Custody

- **Faith & Fate:** `nouhadziri/faith-and-fate@1e90edb54b4ed0fa150259a72c994b0fee90d388` ([arXiv:2305.18654](https://arxiv.org/abs/2305.18654))
- **QUBO Instance Selection:** Pasin, Cunha, Gonçalves & Ferro, IIR 2024 (`IIR2024-PCGF.pdf`, BCos Eqs. 1–3 extended with motif coverage, replay quotas, and exact token-budget constraints)
- **Stagecraft:** `MoralityLabAI/GPTStoryworld@a8a3d9365b784dc5a44d0313344ccf08d6902cff` (`storyworlds/stagecraft`)
- **BPD BAE-03 / PR #449:** `MoralityLabAI/BPD@a43a67314de04ad2c67d409cde6724f998d4907e`
- **EvalMath MAM-02:** `MoralityLabAI/EvalMath@dc5a0d28b731c2d25cfff02d5b08ec0062767577`
- **DataGoblin Gimme Manifests:** `MoralityLabAI/DataGoblin@af53fb3ff549e753a115a687f8c36dee51268d66`

Exact checkpoint SHA-256 hashes and confound tags live in [`pins/manifest.json`](pins/manifest.json).

## Structure

- `src/graph_metrics.py` — exact DAG depth, topological antichain width, branching, parallelism, legacy Faith & Fate metrics, and `{correct, type1, type2, type3}` error taxonomy + verified transition accuracy.
- `src/tasks/{multiplication,dynamic_programming,einstein,stagecraft_task,replay_retention}.py` — faithful ports with roundtrip-verified scratchpads, DAG builders, and rewrite pairs.
- `src/dataset.py` — fresh seed band `[2_100_000..2_909_999]`, root-disjoint stratified splits holding out entire complexity bands and graph motifs.
- `src/qubo_selector.py` — binary QUBO builder, exact brute-force enumeration qualifier, classical SA solver (+ 2-opt swap polish & batch-80 ablation), `A_uniform`, `B_greedy`, `C_qubo_sa`, `D_bcos_only_ablation`, and strict feasibility checker.
- `src/stats_and_frontier.py` — paired cluster bootstrap by `root_id`, exact McNemar, Holm-Bonferroni, 2×3 recurrence-vs-selection decomposition, EvalMath MAM-02 Pareto & floor-gate checker, and SVG curve renderer.
- `src/model_loader.py` — SHA-256 gated Qwen3.5 loader, collision-free `VisitIndexedCache` across repeated physical layers, pure-PyTorch shared LoRA, and `ThermalGuard`.
- `src/evaluate.py` — matched-prompt/decoding/quantization/block-budget evaluator with optional visit-indexed activation capture (`fp16`).
- `src/train_adapter.py` — VRAM-safe RTX 3050 chunked-CE gradient-accumulated LoRA trainer (pre == post base weight SHA-256 enforced).
- `src/run_tournament.py` — end-to-end orchestrator, analyzer, and GPU queue gate.

## Upstream Bugs Documented & Fixed

1. `faith-and-fate@1e90edb5` `multiplication/graph_error_analysis.py:91` (`exp_add` summed node value instead of parent values).
2. `faith-and-fate@1e90edb5` `dynamic_programming/graph_error_analysis.py:157` (`compute_depth_graph` iterated `range(len(str(x)))` instead of `range(len(x))`).
3. `faith-and-fate@1e90edb5` `compute_width` measures max BFS distance rather than topological antichain width (we report both).

## Quick Commands

```powershell
python -m pytest tests -v
python src\dataset.py
python src\qubo_selector.py
python src\run_tournament.py --run-gpu
python src\run_tournament.py --analyze-only
```
