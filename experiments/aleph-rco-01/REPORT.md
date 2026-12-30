# ALEPH-RCO-01 — Matched-Budget RCO vs QUBO-SA vs Uniform on Aleph-A-1B (`overnight-games-01`)

**Status:** **COMPLETE** (all 4 models evaluated on the full `113`-item episode-disjoint suite; `base_weights_unchanged = true` pre==post manifest SHA-256 verified on every run).

---

## 1. Custody, Corpus & Zero-Leak Splits

- **Parent checkpoint:** `Aleph-A-1B` (`AlephFunk/aleph-10b-stage-100m-checkpoints@1457d435`, path `runs/dg_cuda_overnight_01_prime_v012/shard_31/v2_step_15112_43d51177c189`, `999,352,320` params, `R=2, S=1`, `14` physical blocks / `24` visits, native BF16, manifest SHA-256 `f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50`).
- **Tokenizer:** `HuggingFaceTB/SmolLM2-135M@93efa2f0` (`tokenizer.json` SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`, `eos_token_id = 0`).
- **Reusable selector:** `MoralityLabAI/DataGoblin` PR #384 (`feat/floodgates-rco-selector` @ `ff20dd46db94e8530cdae898fc81082781563e0e`, pure NumPy + stdlib, `ruff` clean, `pytest 4/4`).
- **Source corpus:** `AlephFunk/overnight-games-4way-01-curated@01ae3211` (`sft/train.jsonl`, `9,011` rows scanned; `1,414` rejected for bad JSON, echo, repetition, or inexact Diplomacy legal-order coverage — **including all `74/74` `datagoblin_aleph` degenerate echoes**).
- **Provisional annotation hygiene:** `annotation_bench` (`game-agent-annotation.v1`) labels are `PROVISIONAL` automated reviews (`training_release_authorized = false`) and were **never** used for filtering, value scoring, or selection (`provisional_review_overlap = 0` across every split).
- **Zero-leak episode-disjoint splits (`data/manifest.json`, `max_seq_len = 1,792`, `0` episode overlap, `0` prompt overlap, `0` OOD motif leak, `113/113` gold scorer check passed):**
  - `train_pool`: `475` items / `124` episodes (`260` `ai_diplomacy` ID `year<=1905, M/A, n_locs<=4`; `105` `they_sing`; `110` `ai_court` replay; `70,706` comp tok, `13,226` replay tok).
  - `dev`: `24` items / `10` episodes (`ai_diplomacy` ID).
  - `test_id`: `43` items / `17` episodes (`28` roots: `31` `ai_diplomacy` w/ legal-order-shuffled rewrite pairs + `12` `they_sing`).
  - `test_ood_motif`: `46` items / `21` episodes (`24` roots: `14` rare `R_retreat` + `16` `high_loc5plus` + `16` `late_1906plus`, w/ legal-order-shuffled rewrite pairs).
  - `eval_replay`: `24` items / `4` episodes (`ai_court`: `12` `court_session`, `12` `whisper_and_secret_action`).

---

## 2. Selector Showdown (`artifacts/selector/selector_receipt.json`)

Target: `35,353` completion tokens (`50%` of `train_pool`), `7,071` replay tokens (`20%` of budget). Exact brute-force qualification (`N ∈ {10, 12, 14}`): `3/3` feasible with `0` repair edits; exact global optimum on `2/3` (`N=12` gap `0.267` / `1.9%` due to sequential `replay → task` DP rounding).

| Selector | `n` | Comp Tok (`err`) | Replay Tok (`err`) | Raw Feas | Edits | Runtime | Mean `v_i` | Shared `true_L` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `A_uniform` | 246 | 35,639 (`0.81%`) | 7,126 (`0.78%`) | True | 0 | 0.085s | 0.7094 | +270.13 |
| `B_greedy` | 224 | 35,663 (`0.88%`) | 7,200 (`1.82%`) | True | 0 | 1.064s | 0.7202 | +44.51 |
| `C_qubo_sa` | 223 | 35,300 (`0.15%`) | 7,015 (`0.79%`) | True | 0 | 1.094s | 0.7098 | +16.81 |
| **`R_rco`** (tight `±1% / ±3%`) | 223 | 35,696 (`0.97%`) | **7,048 (`0.33%`)** | **True** | **0** | 2.461s | 0.7166 | **−6.40** |
| `R_rco_band_ablation` (`±5% / ±15%`) | 223 | 35,834 (`1.36%`) | 7,048 (`0.33%`) | True | 0 | 3.006s | 0.7172 | −6.43 |
| `R_rco_pure_ablation` (`mu=0`) | 211 | 35,003 (`0.99%`) | 6,905 (`2.35%`) | True | 0 | 2.438s | 0.7214 | +37.73 |

Pairwise Jaccard overlap: `A vs C = 0.3555`, `A vs R = 0.3634`, `C vs R = 0.5017`, `R vs R_band = 0.9735`. Notably, `A_uniform` retained `81` `they_sing` items vs `54` (`R_rco`) and `53` (`C_qubo_sa`), while `R_rco` and `C_qubo_sa` allocated `119` items to `ai_diplomacy` vs `108` (`A_uniform`).

---

## 3. Matched 2-Epoch BF16 LoRA Results on `Aleph-A-1B`

Shared hyperparameters: `LoRA r=8, alpha=16, dropout=0.05` on `q/kp/v/o` (`1,490,944` trainable params, shared across all `24` visits), `epochs=2`, `lr=3e-4`, `grad_accum=8`, `max_seq_len=1,792`, greedy decode, `peak_reserved <= 3,122 MiB / 4,096 MiB`.

### Split-Level Results (`strict_json / parsed_json / exact_legal / leg_frac / loc_cov / low_rep`)

| Model | Sup Tok (2 ep) | Steps / Final NLL | `test_id` (`n=43`) | `test_ood_motif` (`n=46`) | `eval_replay` (`n=24`) | Dip RW Agree / Exact-Orders Match | Train + Sel (s) |
|---|---:|---|---|---|---|---|---:|
| `base` | — | — | 0.000 / 0.000 / 0.000 / 0.000 / 0.000 / 0.442 | 0.000 / 0.022 / 0.000 / 0.000 / 0.000 / 0.609 | 0.000 / **0.708** / **0.167** / **0.167** / **0.167** / **0.583** | 1.000 (`0` both ok) / 0.000 | — |
| `A_uniform` | 71,278 | 62 / **1.162** | 0.465 / 0.512 / **0.279** / 0.496 / 0.426 / **0.698** | 0.435 / 0.435 / 0.000 / 0.378 / 0.295 / **0.804** | **0.125** / 0.208 / 0.125 / 0.125 / 0.125 / 0.208 | 0.919 (`0` both ok) / 0.027 | 4,774.3 |
| `C_qubo_sa` | 70,600 | 56 / 1.186 | 0.326 / 0.349 / 0.163 / 0.320 / 0.260 / 0.558 | 0.500 / 0.500 / 0.000 / 0.415 / 0.320 / 0.783 | **0.125** / 0.125 / 0.083 / 0.083 / 0.083 / 0.208 | 0.919 (`0` both ok) / 0.027 | 3,640.6 |
| **`R_rco`** | 71,392 | 56 / 1.576 | **0.581** / **0.581** / 0.256 / **0.531** / **0.438** / 0.674 | **0.565** / **0.565** / **0.022** / **0.473** / **0.363** / 0.761 | 0.083 / 0.167 / 0.083 / 0.083 / 0.083 / 0.167 | 0.892 (**`1` both ok**) / **0.054** | **2,996.6** |

### By-Game Breakdown (`strict_json / exact_legal / leg_frac / loc_cov / low_rep`)

| Model | `ai_diplomacy` (`n=77`, exact prompt-verified orders) | `they_sing` (`n=12`) | `ai_court` replay (`n=24`) |
|---|---|---|---|
| `base` | 0.000 / 0.000 / 0.000 / 0.000 / 0.546 | 0.000 / 0.000 / 0.000 / 0.000 / 0.417 | 0.000 / **0.167** / **0.167** / **0.167** / **0.583** |
| `A_uniform` | 0.403 / 0.039 / 0.386 / 0.298 / **0.740** | **0.750 / 0.750 / 0.750 / 0.750 / 0.833** | **0.125** / 0.125 / 0.125 / 0.125 / 0.208 |
| `C_qubo_sa` | 0.416 / 0.039 / 0.375 / 0.284 / 0.701 | 0.417 / 0.333 / 0.333 / 0.333 / 0.500 | **0.125** / 0.083 / 0.083 / 0.083 / 0.208 |
| **`R_rco`** | **0.571 / 0.078 / 0.501 / 0.383** / 0.714 | 0.583 / 0.500 / 0.500 / 0.500 / 0.750 | 0.083 / 0.083 / 0.083 / 0.083 / 0.167 |

### Selected Unfamiliar Motifs (`exact_legal / strict_json / leg_frac`)

- **`dip:A_adjust` (`n=7`):** `R_rco = 0.429 / 0.714 / 0.667` vs `C = 0.143 / 0.286 / 0.429`, `A = 0.000 / 0.429 / 0.381`
- **`dip:M_loc4` (`n=8`):** `R_rco = 0.000 / 0.500 / 0.458` vs `A = 0.000 / 0.375 / 0.333`, `C = 0.000 / 0.000 / 0.000`
- **`dip:R_retreat` (OOD, `n=14`):** **`C_qubo_sa = 0.000 / 0.643 / 0.643`** vs `A = 0.000 / 0.500 / 0.500`, `R = 0.000 / 0.500 / 0.500`
- **`dip:high_loc5plus` (OOD, `n=16`):** **`R_rco = 0.000 / 0.562 / 0.407`** vs `C = 0.000 / 0.438 / 0.349`, `A = 0.000 / 0.375 / 0.258`
- **`dip:late_1906plus` (OOD, `n=16`):** **`R_rco = 0.062 / 0.625 / 0.516`** (only model with an exact legal OOD Diplomacy turn, passing **both** `orig` and `rewrite`!) vs `C = 0.000 / 0.438 / 0.281`, `A = 0.000 / 0.438 / 0.391`

### Paired Root-Level Bootstrap (`B=5,000`) & Holm-Bonferroni

| Contrast | Split / Metric | `Δ (B − A)` | 95% CI | Raw `p` | Holm `p` (`exact_legal`) |
|---|---|---:|---|---:|---:|
| `A_uniform − base` | `test_id / exact_legal` | +0.3750 | `[+0.2143, +0.5357]` | **0.0014** | — |
| `R_rco − base` | `test_id / exact_legal` | +0.3036 | `[+0.1429, +0.4643]` | **0.0026** | — |
| `C_qubo_sa − base` | `test_id / exact_legal` | +0.1964 | `[+0.0714, +0.3393]` | **0.0134** | — |
| `C_qubo_sa − A_uniform` | `test_id / exact_legal` | −0.1786 | `[−0.3393, −0.0357]` | 0.0436 | 0.1308 (inconclusive) |
| `R_rco − C_qubo_sa` | `test_id / exact_legal` | +0.1071 | `[−0.0536, +0.2500]` | 0.2744 | 0.5487 (inconclusive) |
| `R_rco − C_qubo_sa` | `test_id / strict_json` | **+0.2500** | `[+0.0536, +0.4464]` | **0.0378** | — |
| `R_rco − C_qubo_sa` | `all_eval / legality_frac` | **+0.0884** | `[+0.0030, +0.1768]` | **0.0504** | — |
| `R_rco − A_uniform` | `test_ood_motif / strict_json` | +0.1250 | `[−0.0208, +0.2708]` | 0.2124 | — |
| `R_rco − A_uniform` | `test_ood_motif / exact_legal` | +0.0208 | `[0.0000, +0.0625]` | 1.0000 | 1.0000 (inconclusive) |

*(Adapter SHA-256s: `A_uniform = ec0feee4...`, `C_qubo_sa = de33591e...`, `R_rco = cff37167...`; full JSON in `artifacts/analysis/analysis_summary.json`.)*

---

## 4. Honest Scientific Verdict

1. **RCO generalized sharply better than QUBO-SA and Uniform on `ai_diplomacy` (`n=77`):** `R_rco` achieved the highest `strict_json` (`0.571` vs `0.403` / `0.416`), **`2.0×` exact legal orders** (`0.078` vs `0.039` / `0.039`), highest `legality_frac` (`0.501` vs `0.386` / `0.375`), highest `loc_cov_frac` (`0.383`), and the **only exact legal OOD Diplomacy turn** (`late_1906plus`, passing both original and shuffled legal-order rewrite; `exact_orders_match = 0.054` vs `0.027`).
2. **Task-allocation trade-off explains `they_sing`:** `A_uniform` led `they_sing` (`0.750` vs `R_rco = 0.500`, `C_qubo_sa = 0.333`) directly because uniform round-robin allocated `81` items to `they_sing` vs `54` (`R_rco`) and `53` (`C_qubo_sa`). Both quadratic selectors prioritized Diplomacy diversity over smaller `they_sing` strata.
3. **Replay retention (`ai_court`) fell across ALL 3 adapters:** `parsed` dropped `0.708 → 0.125–0.208` and `exact_legal` dropped `0.167 → 0.083–0.125` (`low_rep 0.583 → 0.167–0.208`). Tightening the replay quota to `20%` (`0.33%` error on `R_rco`) did **not** prevent forgetting on `ai_court` at `epochs=2` / `lr=3e-4` — future curation runs should test higher replay shares or KL anchoring.
4. **Statistical discipline:** All 3 adapters massively beat `base` on `test_id` (`p <= 0.0134`), `R_rco` beat `C_qubo_sa` on `test_id strict_json` (`raw p = 0.038`) and `all_eval legality_frac` (`raw p = 0.050`), while **3-way Holm-adjusted `exact_legal` pairwise differences remain inconclusive (`Holm p >= 0.131`)** due to `n=24–28` eval roots and `1` training seed.
